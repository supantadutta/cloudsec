"""
graph_builder.py — IAM ParsedEnvironment -> heterogeneous NetworkX graph.

The canonical in-memory representation of an environment is a
``networkx.MultiDiGraph`` whose nodes carry a ``kind`` attribute (one of the
NODE_* constants) and whose edges carry an ``etype`` attribute (one of the
EDGE_* constants). This representation is deliberately framework-agnostic: the
simulator, the rule-based baseline, the risk scorer and the PyG ``HeteroData``
adapter all consume it, but only the GNN path needs torch.

Node id conventions
--------------------
  principal   : the principal ARN
  policy      : the policy key (ARN for managed, ``<owner>#inline#<name>``)
  permission  : ``perm::<action>``           (one shared node per action string)
  resource    : the resource ARN

Edge semantics
--------------
  HAS_POLICY   principal -> policy       (inline + attached managed)
  GRANTS       policy    -> permission   (one per allowed action)
  CAN_ACCESS   permission-> resource     (action allowed on that resource)
  ASSUMES_ROLE principal -> principal    (sts:AssumeRole, resource-matched)
  MEMBER_OF    principal -> principal    (user -> group)
  DELEGATES_TO resource  -> principal    (exec role / service-linked role)
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx

from . import constants as C
from .policy_parser import (
    ParsedEnvironment,
    ParsedPolicy,
    ParsedPrincipal,
    ParsedResource,
    parse_environment,
)


def _perm_node_id(action: str) -> str:
    return f"perm::{action}"


def _service_of_action(action: str) -> str:
    return action.split(":", 1)[0] if ":" in action else action


def _service_of_arn(arn: str) -> str:
    parts = arn.split(":")
    return parts[2] if len(parts) > 2 else ""


def _resource_matches(statement_resource: str, res: ParsedResource) -> bool:
    """Loose ARN match between a statement Resource and a concrete resource."""
    if statement_resource == "*":
        return True
    base = statement_resource.rstrip("*").rstrip("/")
    if not base:
        return True
    return res.arn == statement_resource or res.arn.startswith(base) or base.startswith(res.arn)


class IAMGraphBuilder:
    """Builds a heterogeneous NetworkX graph from a ``ParsedEnvironment``."""

    def __init__(self, env: ParsedEnvironment):
        self.env = env
        self.G = nx.MultiDiGraph(
            name=env.name, account_id=env.account_id, cloud=env.cloud
        )
        # service prefix -> [resource arns] index for wildcard CAN_ACCESS edges.
        self._res_by_service: Dict[str, List[ParsedResource]] = {}
        for r in env.resources:
            self._res_by_service.setdefault(_service_of_arn(r.arn), []).append(r)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def build(self) -> nx.MultiDiGraph:
        self._add_principals()
        self._add_resources()
        self._add_policies_and_permissions()
        self._add_membership_edges()
        self._add_assume_role_edges()
        self._add_delegation_edges()
        return self.G

    # ------------------------------------------------------------------ #
    # Node construction
    # ------------------------------------------------------------------ #
    def _add_principals(self) -> None:
        for p in self.env.principals:
            self.G.add_node(
                p.arn,
                kind=C.NODE_PRINCIPAL,
                principal_type=p.principal_type,
                name=p.name,
                is_human=(p.principal_type in (C.PRINCIPAL_USER,)),
                is_service=(p.principal_type == C.PRINCIPAL_SERVICE),
                mfa_enabled=bool(p.meta.get("mfa_enabled", False)),
                access_key_age_days=int(p.meta.get("access_key_age_days", 0)),
                last_used_days=int(p.meta.get("last_used_days", 0)),
                cross_account=bool(p.meta.get("cross_account", False)),
                privilege_level=float(p.meta.get("privilege_level", 0.0)),
                policy_count=len(p.inline_policies) + len(p.attached_policy_keys),
            )

    def _add_resources(self) -> None:
        for r in self.env.resources:
            self.G.add_node(
                r.arn,
                kind=C.NODE_RESOURCE,
                resource_type=r.resource_type,
                name=r.name,
                region=r.region,
                sensitivity_score=r.sensitivity_score,
                is_publicly_accessible=r.is_publicly_accessible,
                contains_secrets=r.contains_secrets,
            )

    def _ensure_permission_node(self, action: str) -> str:
        nid = _perm_node_id(action)
        if nid not in self.G:
            flags = C.classify_action(action)
            self.G.add_node(
                nid,
                kind=C.NODE_PERMISSION,
                action=action,
                resource_wildcard=False,       # set True if any granting stmt is "*"
                condition_constrained=False,   # set True if any granting stmt has cond
                **flags,
            )
        return nid

    # ------------------------------------------------------------------ #
    # Policy / permission / access edges
    # ------------------------------------------------------------------ #
    def _add_policy_node(self, pol: ParsedPolicy) -> None:
        if pol.key in self.G:
            return
        actions = pol.all_actions
        grants_priv = any(a in C.PRIVESC_PATTERN_ACTIONS for a in actions)
        grants_wild = any(s.wildcard_resource for s in pol.statements if s.effect == "Allow")
        self.G.add_node(
            pol.key,
            kind=C.NODE_POLICY,
            name=pol.name,
            is_aws_managed=pol.is_aws_managed,
            is_inline=pol.is_inline,
            statement_count=len(pol.statements),
            grants_wildcard_resource=grants_wild,
            grants_privesc_action=grants_priv,
        )

    def _wire_policy(self, pol: ParsedPolicy) -> None:
        """Create GRANTS (policy->permission) and CAN_ACCESS (permission->resource)."""
        self._add_policy_node(pol)
        for stmt in pol.statements:
            if stmt.effect != "Allow":
                continue
            for action in stmt.actions:
                perm_id = self._ensure_permission_node(action)
                if stmt.wildcard_resource:
                    self.G.nodes[perm_id]["resource_wildcard"] = True
                if stmt.has_condition:
                    self.G.nodes[perm_id]["condition_constrained"] = True
                if not self.G.has_edge(pol.key, perm_id, key=C.EDGE_GRANTS):
                    self.G.add_edge(pol.key, perm_id, key=C.EDGE_GRANTS,
                                    etype=C.EDGE_GRANTS, label=0)
                self._wire_access(perm_id, action, stmt)

    def _wire_access(self, perm_id: str, action: str, stmt) -> None:
        """Connect a permission node to the concrete resources it can act on."""
        service = _service_of_action(action)
        candidates: Iterable[ParsedResource]
        if any(r == "*" for r in stmt.resources):
            candidates = self._res_by_service.get(service, [])
        else:
            candidates = self.env.resources
        for res in candidates:
            if _service_of_arn(res.arn) != service and not any(
                r == "*" for r in stmt.resources
            ):
                continue
            if any(_resource_matches(r, res) for r in stmt.resources):
                if not self.G.has_edge(perm_id, res.arn, key=C.EDGE_CAN_ACCESS):
                    self.G.add_edge(
                        perm_id, res.arn, key=C.EDGE_CAN_ACCESS,
                        etype=C.EDGE_CAN_ACCESS, label=0,
                        condition_constrained=stmt.has_condition,
                    )

    def _add_policies_and_permissions(self) -> None:
        for p in self.env.principals:
            for pol in p.inline_policies:
                self._wire_policy(pol)
                self.G.add_edge(p.arn, pol.key, key=C.EDGE_HAS_POLICY,
                                etype=C.EDGE_HAS_POLICY, label=0, inline=True)
            for key in p.attached_policy_keys:
                pol = self.env.policies.get(key)
                if pol is None:
                    # Unknown managed policy (e.g. AWS managed not in dump). Stub it.
                    pol = ParsedPolicy(key=key, name=key.split("/")[-1],
                                       statements=[], is_aws_managed=True)
                    self.env.policies[key] = pol
                self._wire_policy(pol)
                self.G.add_edge(p.arn, pol.key, key=C.EDGE_HAS_POLICY,
                                etype=C.EDGE_HAS_POLICY, label=0, inline=False)

    # ------------------------------------------------------------------ #
    # Membership, assume-role and delegation edges
    # ------------------------------------------------------------------ #
    def _add_membership_edges(self) -> None:
        for p in self.env.principals:
            for grp_arn in p.group_names:
                if grp_arn in self.G:
                    self.G.add_edge(p.arn, grp_arn, key=C.EDGE_MEMBER_OF,
                                    etype=C.EDGE_MEMBER_OF, label=0)

    def _principal_can_assume(self, p: ParsedPrincipal,
                              target: ParsedPrincipal) -> Optional[bool]:
        """Return True/False if ``p`` holds sts:AssumeRole resource-matched to
        ``target``; None if no AssumeRole permission at all."""
        held = False
        for pol in p.inline_policies:
            for stmt in pol.statements:
                if stmt.effect != "Allow":
                    continue
                if "sts:AssumeRole" not in stmt.actions and "*" not in stmt.actions:
                    continue
                held = True
                if any(r == "*" or r == target.arn or target.arn.startswith(r.rstrip("*"))
                       for r in stmt.resources):
                    return True
        return False if held else None

    def _add_assume_role_edges(self) -> None:
        roles = [p for p in self.env.principals
                 if p.principal_type in (C.PRINCIPAL_ROLE, C.PRINCIPAL_SERVICE)]
        for p in self.env.principals:
            for target in roles:
                if target.arn == p.arn:
                    continue
                can = self._principal_can_assume(p, target)
                trusted = (p.arn in target.trusted_principals
                           or self.env.account_id in " ".join(target.trusted_principals)
                           or any(t == "*" for t in target.trusted_principals))
                if can:
                    self.G.add_edge(
                        p.arn, target.arn, key=C.EDGE_ASSUMES_ROLE,
                        etype=C.EDGE_ASSUMES_ROLE, label=0, trusted=bool(trusted),
                    )

    def _add_delegation_edges(self) -> None:
        for r in self.env.resources:
            for principal_arn in r.delegates_to:
                if principal_arn in self.G:
                    self.G.add_edge(r.arn, principal_arn, key=C.EDGE_DELEGATES_TO,
                                    etype=C.EDGE_DELEGATES_TO, label=0)


# --------------------------------------------------------------------------- #
# Convenience builders
# --------------------------------------------------------------------------- #
def build_graph(env: ParsedEnvironment) -> nx.MultiDiGraph:
    """Build a heterogeneous NetworkX graph from a parsed environment."""
    return IAMGraphBuilder(env).build()


def build_graph_from_dict(data: dict, name: str = "unnamed") -> nx.MultiDiGraph:
    """Parse an IAM JSON dict and build its graph in one call."""
    return build_graph(parse_environment(data, name=name))


# --------------------------------------------------------------------------- #
# Graph introspection helpers (used by EDA notebook, dashboard, tests)
# --------------------------------------------------------------------------- #
def nodes_of_kind(G: nx.MultiDiGraph, kind: str) -> List[str]:
    return [n for n, d in G.nodes(data=True) if d.get("kind") == kind]


def edges_of_type(G: nx.MultiDiGraph, etype: str) -> List[Tuple]:
    return [(u, v, k) for u, v, k, d in G.edges(keys=True, data=True)
            if d.get("etype") == etype]


def graph_stats(G: nx.MultiDiGraph) -> Dict[str, int]:
    """Return a dict of node/edge counts broken down by type."""
    stats: Dict[str, int] = {"num_nodes": G.number_of_nodes(),
                             "num_edges": G.number_of_edges()}
    for kind in C.NODE_TYPES:
        stats[f"nodes_{kind}"] = len(nodes_of_kind(G, kind))
    for etype in C.EDGE_TYPES:
        stats[f"edges_{etype}"] = len(edges_of_type(G, etype))
    return stats
