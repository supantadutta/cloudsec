"""
gnn/risk_scorer.py — Phase 3 risk prioritisation engine.

Turns per-edge GNN risk scores into ranked *attack paths* and a scan result
matching the thesis output schema.

An attack path is a sequence of edges from a source principal to a sensitive
resource (or to an escalated identity):

    source --[ASSUMES_ROLE / MEMBER_OF hops]--> holder
           --HAS_POLICY--> policy --GRANTS--> privesc-permission
           [--CAN_ACCESS--> sensitive resource]

Path risk score
---------------
    R = w1*GNN + w2*blast_radius + w3*exploitability + w4*(1 - detection)

  * GNN            : max edge risk score along the path
  * blast_radius   : fraction of resources reachable after escalation
  * exploitability : f(hop count, condition constraints, MFA on source)
  * detection      : likelihood the path is logged (CloudTrail/GuardDuty proxy)

Each path is mapped to a MITRE ATT&CK Cloud technique and a remediation hint.
GNN scoring imports torch lazily; if no model is supplied the rule label is used
as a fallback score so the engine still runs in a torch-free environment.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx

from ..core import constants as C
from ..core import edge_classifier as EC

GraphEdge = Tuple[str, str, str]


# --------------------------------------------------------------------------- #
# Risk weights
# --------------------------------------------------------------------------- #
@dataclass
class RiskWeights:
    gnn: float = 0.5
    blast_radius: float = 0.2
    exploitability: float = 0.2
    detection: float = 0.1


@dataclass
class AttackPath:
    path_id: str
    source: str
    target: str
    hops: int
    edges: List[GraphEdge]
    gnn_score: float
    blast_radius_score: float
    exploitability_score: float
    detection_likelihood: float
    risk_score: float
    attack_technique: str
    mitre_mapping: str
    remediation: str
    pattern_id: str = ""

    def to_dict(self) -> Dict:
        return {
            "path_id": self.path_id,
            "source": self.source,
            "target": self.target,
            "hops": self.hops,
            "risk_score": round(self.risk_score, 4),
            "gnn_score": round(self.gnn_score, 4),
            "blast_radius_score": round(self.blast_radius_score, 4),
            "exploitability_score": round(self.exploitability_score, 4),
            "detection_likelihood": round(self.detection_likelihood, 4),
            "attack_technique": self.attack_technique,
            "mitre_mapping": self.mitre_mapping,
            "mitre_description": C.MITRE_TECHNIQUES.get(self.mitre_mapping, ""),
            "remediation": self.remediation,
            "pattern_id": self.pattern_id,
            "edges": [list(e) for e in self.edges],
        }


# --------------------------------------------------------------------------- #
# Edge scoring (GNN or fallback)
# --------------------------------------------------------------------------- #
def score_edges_with_gnn(G: nx.MultiDiGraph, model=None,
                         device: str = "cpu") -> Dict[GraphEdge, float]:
    """Return {(u, v, etype): risk score in [0,1]} using the GNN model.

    Falls back to the rule label when ``model`` is None or torch is unavailable.
    """
    if model is None:
        EC.classify_graph(G)
        return {(u, v, d.get("etype", k)): float(d.get("rule_label", 0))
                for u, v, k, d in G.edges(keys=True, data=True)}

    from .data import build_hetero_data  # lazy torch import
    bundle = build_hetero_data(G)
    scores = model.predict_scores(bundle.data.to(device))
    out: Dict[GraphEdge, float] = {}
    for rel, edge_list in bundle.edge_registry.items():
        s = scores.get(rel)
        if s is None:
            continue
        s = s.cpu().numpy()
        for i, ek in enumerate(edge_list):
            out[ek] = float(s[i])
    return out


# --------------------------------------------------------------------------- #
# Reachability helpers
# --------------------------------------------------------------------------- #
def _identity_reachable(G: nx.MultiDiGraph, start: str) -> Dict[str, Tuple[int, List[GraphEdge]]]:
    """BFS over ASSUMES_ROLE / MEMBER_OF from a principal.

    Returns {principal: (hop_count, edge_path_from_start)}.
    """
    out: Dict[str, Tuple[int, List[GraphEdge]]] = {start: (0, [])}
    frontier = [start]
    while frontier:
        nxt = []
        for cur in frontier:
            for _, v, k, d in G.out_edges(cur, keys=True, data=True):
                et = d.get("etype", k)
                if et not in (C.EDGE_ASSUMES_ROLE, C.EDGE_MEMBER_OF):
                    continue
                if v in out:
                    continue
                hops, path = out[cur]
                out[v] = (hops + 1, path + [(cur, v, et)])
                nxt.append(v)
        frontier = nxt
    return out


def _holder_grants(G: nx.MultiDiGraph, principal: str) -> Dict[str, Tuple[str, str]]:
    """Map every action a principal is granted to (policy_node, perm_node)."""
    grants: Dict[str, Tuple[str, str]] = {}
    for _, pol, k, d in G.out_edges(principal, keys=True, data=True):
        if d.get("etype", k) != C.EDGE_HAS_POLICY:
            continue
        for _, perm, k2, d2 in G.out_edges(pol, keys=True, data=True):
            if d2.get("etype", k2) != C.EDGE_GRANTS:
                continue
            action = G.nodes[perm].get("action", "")
            grants.setdefault(action, (pol, perm))
    return grants


# Actions ranked by how directly they confer escalation (used to pick the
# primary action of a matched pattern for the remediation message).
def _action_weight(action: str) -> float:
    base = C.KNOWN_PRIVESC_ACTIONS.get(action)
    if base is not None:
        # iam:* / sts:* control-plane primitives are the sharpest fix points.
        return 2.0 if action.startswith(("iam:", "sts:")) else 1.5
    return 1.0


def _matched_primitive(holder_actions: Dict[str, Tuple[str, str]]
                       ) -> Optional[Tuple[Dict, str]]:
    """Return (pattern, primary_action) if the holder holds a *complete*
    escalation primitive, else None.

    A multi-action pattern counts only when the holder holds every action in it
    (so a lone benign ``lambda:InvokeFunction`` is not flagged). Single-action
    patterns match on that one action.
    """
    held = set(holder_actions)
    best: Optional[Tuple[Dict, str]] = None
    best_sev = -1.0
    for pat in C.PRIVESC_PATTERNS:
        if not set(pat["actions"]).issubset(held):
            continue
        primary = max(pat["actions"], key=_action_weight)
        if pat["severity"] > best_sev:
            best_sev = pat["severity"]
            best = (pat, primary)
    return best


def _reachable_resources(G: nx.MultiDiGraph, principals: List[str]) -> List[str]:
    """Resources accessible (CAN_ACCESS) via any policy of the given principals."""
    res = set()
    for p in principals:
        for _, pol, k, d in G.out_edges(p, keys=True, data=True):
            if d.get("etype", k) != C.EDGE_HAS_POLICY:
                continue
            for _, perm, k2, d2 in G.out_edges(pol, keys=True, data=True):
                if d2.get("etype", k2) != C.EDGE_GRANTS:
                    continue
                for _, r, k3, d3 in G.out_edges(perm, keys=True, data=True):
                    if d3.get("etype", k3) == C.EDGE_CAN_ACCESS:
                        res.add(r)
    return list(res)


def _best_target_resource(G: nx.MultiDiGraph, perm: str) -> Optional[str]:
    """Most sensitive resource the permission can access."""
    best, best_s = None, -1.0
    for _, r, k, d in G.out_edges(perm, keys=True, data=True):
        if d.get("etype", k) != C.EDGE_CAN_ACCESS:
            continue
        s = G.nodes[r].get("sensitivity_score", 0.0)
        if G.nodes[r].get("contains_secrets"):
            s += 0.5
        if s > best_s:
            best, best_s = r, s
    return best


# --------------------------------------------------------------------------- #
# Exploitability / detection sub-scores
# --------------------------------------------------------------------------- #
def _exploitability(G: nx.MultiDiGraph, source: str, hops: int,
                    edges: List[GraphEdge]) -> float:
    score = 1.0 / (1.0 + 0.4 * hops)                      # fewer hops = easier
    cond = any(G.get_edge_data(u, v, et) and
               G[u][v][et].get("condition_constrained") for (u, v, et) in edges)
    if cond:
        score *= 0.7                                       # condition raises the bar
    if not G.nodes.get(source, {}).get("mfa_enabled", False):
        score = min(1.0, score * 1.15)                     # no MFA = easier
    return float(min(max(score, 0.0), 1.0))


def _detection_likelihood(G: nx.MultiDiGraph, edges: List[GraphEdge]) -> float:
    """Proxy: control-plane actions are heavily logged (CloudTrail), data-plane
    less so. Mean over the permission edges on the path."""
    vals = []
    for (u, v, et) in edges:
        if et == C.EDGE_GRANTS:
            node = G.nodes.get(v, {})
            if node.get("is_control_plane"):
                vals.append(0.75)
            elif node.get("is_data_plane"):
                vals.append(0.4)
            else:
                vals.append(0.55)
    return float(sum(vals) / len(vals)) if vals else 0.5


# --------------------------------------------------------------------------- #
# Path extraction + risk scoring
# --------------------------------------------------------------------------- #
class RiskScorer:
    def __init__(self, weights: Optional[RiskWeights] = None,
                 max_paths: int = 500):
        self.w = weights or RiskWeights()
        self.max_paths = max_paths

    def _source_principals(self, G: nx.MultiDiGraph) -> List[str]:
        return [n for n, d in G.nodes(data=True)
                if d.get("kind") == C.NODE_PRINCIPAL
                and d.get("principal_type") in (C.PRINCIPAL_USER, C.PRINCIPAL_SERVICE,
                                                C.PRINCIPAL_ROLE)]

    def extract_paths(self, G: nx.MultiDiGraph,
                      edge_scores: Dict[GraphEdge, float]) -> List[AttackPath]:
        total_resources = max(1, sum(1 for _, d in G.nodes(data=True)
                                     if d.get("kind") == C.NODE_RESOURCE))
        paths: List[AttackPath] = []
        for source in self._source_principals(G):
            reach = _identity_reachable(G, source)
            for holder, (hops, id_path) in reach.items():
                holder_actions = _holder_grants(G, holder)
                matched = _matched_primitive(holder_actions)
                if matched is None:
                    continue
                pattern, primary_action = matched
                pol, perm = holder_actions[primary_action]
                action = primary_action
                edges = list(id_path)
                edges.append((holder, pol, C.EDGE_HAS_POLICY))
                edges.append((pol, perm, C.EDGE_GRANTS))
                target = _best_target_resource(G, perm)
                if target:
                    edges.append((perm, target, C.EDGE_CAN_ACCESS))
                else:
                    target = holder  # escalation to an identity

                gnn_score = max((edge_scores.get(e, 0.0) for e in edges), default=0.0)
                blast = len(_reachable_resources(G, [holder])) / total_resources
                expl = _exploitability(G, source, hops, edges)
                det = _detection_likelihood(G, edges)
                risk = (self.w.gnn * gnn_score
                        + self.w.blast_radius * min(blast, 1.0)
                        + self.w.exploitability * expl
                        + self.w.detection * (1.0 - det))

                remediation = self._remediation(G, holder, pol, action)
                paths.append(AttackPath(
                    path_id=str(uuid.uuid4())[:8],
                    source=source, target=target, hops=len(edges),
                    edges=edges, gnn_score=gnn_score,
                    blast_radius_score=min(blast, 1.0),
                    exploitability_score=expl, detection_likelihood=det,
                    risk_score=float(risk),
                    attack_technique=pattern["technique"],
                    mitre_mapping=pattern["mitre"],
                    remediation=remediation, pattern_id=pattern.get("id", "")))
        paths.sort(key=lambda p: p.risk_score, reverse=True)
        return paths[: self.max_paths]

    def _remediation(self, G: nx.MultiDiGraph, holder: str, policy: str,
                     action: str) -> str:
        pname = G.nodes.get(policy, {}).get("name", policy)
        hname = G.nodes.get(holder, {}).get("name", holder)
        return f"Remove {action} from policy '{pname}' attached to '{hname}'"


def run_scan(G: nx.MultiDiGraph, model=None, environment: str = "unknown",
             high_risk_threshold: float = 0.7, weights: Optional[RiskWeights] = None,
             device: str = "cpu") -> Dict:
    """End-to-end scan: score edges, extract paths, build the result schema."""
    edge_scores = score_edges_with_gnn(G, model=model, device=device)
    scorer = RiskScorer(weights=weights)
    paths = scorer.extract_paths(G, edge_scores)
    high = [p for p in paths if p.risk_score >= high_risk_threshold]
    return {
        "scan_id": str(uuid.uuid4()),
        "environment": environment,
        "model": "CloudGraphSec-GAT" if model is not None else "rule-fallback",
        "total_paths_discovered": len(paths),
        "high_risk_paths": len(high),
        "high_risk_threshold": high_risk_threshold,
        "top_10_paths": [p.to_dict() for p in paths[:10]],
        "all_paths": [p.to_dict() for p in paths],
    }
