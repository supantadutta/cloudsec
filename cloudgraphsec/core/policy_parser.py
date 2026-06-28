"""
policy_parser.py — AWS IAM / Azure ARM policy document parser.

Input: an IAM authorization dump in the shape produced by
``aws iam get-account-authorization-details`` (so that real third-party tools
such as PMapper or Steampipe can also ingest the same file), optionally
extended with a ``_CloudGraphSec`` block carrying simulator-only metadata
(MFA status, key age, resource inventory) that the standard dump omits.

Output: a set of normalised dataclasses (``ParsedEnvironment``) that the graph
builder turns into a heterogeneous NetworkX graph. The parser is deliberately
tolerant: missing optional fields fall back to safe defaults so that both
hand-written fixtures and fully-generated scenarios load.

Pure-Python, no heavy dependencies.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

from . import constants as C


# --------------------------------------------------------------------------- #
# Normalised intermediate representation
# --------------------------------------------------------------------------- #
@dataclass
class ParsedStatement:
    """A single IAM policy statement, normalised to lists."""
    effect: str                       # "Allow" | "Deny"
    actions: List[str]                # expanded list of action strings
    resources: List[str]              # resource ARNs or "*"
    has_condition: bool = False
    sid: Optional[str] = None

    @property
    def wildcard_resource(self) -> bool:
        return any(r == "*" or r.endswith(":*") for r in self.resources)


@dataclass
class ParsedPolicy:
    """A managed or inline policy document."""
    key: str                          # ARN for managed, synthetic id for inline
    name: str
    statements: List[ParsedStatement]
    is_aws_managed: bool = False
    is_inline: bool = False

    @property
    def all_actions(self) -> List[str]:
        out: List[str] = []
        for s in self.statements:
            if s.effect == "Allow":
                out.extend(s.actions)
        return out


@dataclass
class ParsedPrincipal:
    """An IAM user, role, group or service account."""
    arn: str
    name: str
    principal_type: str               # one of PRINCIPAL_* in constants
    inline_policies: List[ParsedPolicy] = field(default_factory=list)
    attached_policy_keys: List[str] = field(default_factory=list)
    group_names: List[str] = field(default_factory=list)
    assume_targets: List[str] = field(default_factory=list)  # role ARNs assumable
    trusted_principals: List[str] = field(default_factory=list)  # who can assume me
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedResource:
    """A cloud resource (S3 bucket, EC2, Lambda, secret, ...)."""
    arn: str
    name: str
    resource_type: str
    region: str = "global"
    sensitivity_score: float = 0.0
    is_publicly_accessible: bool = False
    contains_secrets: bool = False
    delegates_to: List[str] = field(default_factory=list)  # exec-role ARNs
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedEnvironment:
    """Fully parsed environment ready for graph construction."""
    account_id: str
    cloud: str = "aws"
    principals: List[ParsedPrincipal] = field(default_factory=list)
    policies: Dict[str, ParsedPolicy] = field(default_factory=dict)  # key -> policy
    resources: List[ParsedResource] = field(default_factory=list)
    name: str = "unnamed"

    def principal_by_arn(self, arn: str) -> Optional[ParsedPrincipal]:
        for p in self.principals:
            if p.arn == arn:
                return p
        return None


# --------------------------------------------------------------------------- #
# Statement normalisation helpers
# --------------------------------------------------------------------------- #
def _as_list(value: Union[str, Sequence[str], None]) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def parse_statement(raw: Dict[str, Any]) -> ParsedStatement:
    """Normalise a single statement dict (Action/Resource may be str or list)."""
    return ParsedStatement(
        effect=raw.get("Effect", "Allow"),
        actions=_as_list(raw.get("Action") or raw.get("NotAction")),
        resources=_as_list(raw.get("Resource") or raw.get("NotResource") or "*"),
        has_condition=bool(raw.get("Condition")),
        sid=raw.get("Sid"),
    )


def parse_policy_document(doc: Dict[str, Any]) -> List[ParsedStatement]:
    """Parse a policy document's ``Statement`` block (single or list)."""
    statements = doc.get("Statement", [])
    if isinstance(statements, dict):
        statements = [statements]
    return [parse_statement(s) for s in statements]


def _extract_trust_principals(assume_doc: Dict[str, Any]) -> List[str]:
    """Pull principal ARNs out of a role's AssumeRolePolicyDocument."""
    out: List[str] = []
    statements = assume_doc.get("Statement", [])
    if isinstance(statements, dict):
        statements = [statements]
    for s in statements:
        if s.get("Effect") != "Allow":
            continue
        principal = s.get("Principal", {})
        if isinstance(principal, str):
            out.append(principal)
            continue
        for _, val in principal.items():           # AWS / Service / Federated
            out.extend(_as_list(val))
    return out


# --------------------------------------------------------------------------- #
# Top-level parsing
# --------------------------------------------------------------------------- #
def _principal_type_from_arn(arn: str, declared: Optional[str] = None) -> str:
    if declared:
        return declared
    if ":user/" in arn:
        return C.PRINCIPAL_USER
    if ":role/" in arn:
        return C.PRINCIPAL_ROLE
    if ":group/" in arn:
        return C.PRINCIPAL_GROUP
    return C.PRINCIPAL_SERVICE


def _parse_managed_policies(raw_policies: List[Dict[str, Any]],
                            out: Dict[str, ParsedPolicy]) -> None:
    for pol in raw_policies:
        arn = pol.get("Arn") or pol.get("PolicyArn") or pol.get("PolicyName")
        versions = pol.get("PolicyVersionList", [])
        default_version = pol.get("DefaultVersionId")
        document = None
        for v in versions:
            if v.get("IsDefaultVersion") or v.get("VersionId") == default_version:
                document = v.get("Document")
                break
        if document is None and versions:
            document = versions[0].get("Document")
        statements = parse_policy_document(document) if document else []
        out[arn] = ParsedPolicy(
            key=arn,
            name=pol.get("PolicyName", arn),
            statements=statements,
            is_aws_managed=str(arn).startswith("arn:aws:iam::aws:policy/"),
        )


def _parse_inline(policy_list: List[Dict[str, Any]], owner_arn: str,
                  doc_key: str = "PolicyDocument") -> List[ParsedPolicy]:
    out: List[ParsedPolicy] = []
    for p in policy_list:
        name = p.get("PolicyName", "inline")
        statements = parse_policy_document(p.get(doc_key, {}))
        out.append(ParsedPolicy(
            key=f"{owner_arn}#inline#{name}",
            name=name,
            statements=statements,
            is_inline=True,
        ))
    return out


def parse_environment(data: Dict[str, Any], name: str = "unnamed") -> ParsedEnvironment:
    """Parse a full IAM authorization-details dict into a ``ParsedEnvironment``."""
    meta_block = data.get("_CloudGraphSec", {})
    account_id = meta_block.get("AccountId", "000000000000")
    cloud = meta_block.get("Cloud", "aws")

    env = ParsedEnvironment(account_id=account_id, cloud=cloud, name=name)

    # 1. Managed policies (global registry keyed by ARN).
    _parse_managed_policies(data.get("Policies", []), env.policies)

    # Per-principal metadata supplied by the simulator (credential-report data).
    principal_meta: Dict[str, Dict[str, Any]] = meta_block.get("PrincipalMeta", {})

    # 2. Users.
    for u in data.get("UserDetailList", []):
        arn = u["Arn"]
        inline = _parse_inline(u.get("UserPolicyList", []), arn)
        for p in inline:
            env.policies[p.key] = p
        env.principals.append(ParsedPrincipal(
            arn=arn,
            name=u.get("UserName", arn),
            principal_type=C.PRINCIPAL_USER,
            inline_policies=inline,
            attached_policy_keys=[m["PolicyArn"] for m in u.get("AttachedManagedPolicies", [])],
            group_names=u.get("GroupList", []),
            meta=principal_meta.get(arn, {}),
        ))

    # 3. Groups (modelled as principals of kind "group").
    group_arn_by_name: Dict[str, str] = {}
    for g in data.get("GroupDetailList", []):
        arn = g["Arn"]
        group_arn_by_name[g.get("GroupName", arn)] = arn
        inline = _parse_inline(g.get("GroupPolicyList", []), arn)
        for p in inline:
            env.policies[p.key] = p
        env.principals.append(ParsedPrincipal(
            arn=arn,
            name=g.get("GroupName", arn),
            principal_type=C.PRINCIPAL_GROUP,
            inline_policies=inline,
            attached_policy_keys=[m["PolicyArn"] for m in g.get("AttachedManagedPolicies", [])],
            meta=principal_meta.get(arn, {}),
        ))

    # Resolve user GroupList (names) into group ARNs for MEMBER_OF edges.
    for p in env.principals:
        if p.principal_type == C.PRINCIPAL_USER and p.group_names:
            p.group_names = [group_arn_by_name.get(n, n) for n in p.group_names]

    # 4. Roles.
    for r in data.get("RoleDetailList", []):
        arn = r["Arn"]
        inline = _parse_inline(r.get("RolePolicyList", []), arn)
        for p in inline:
            env.policies[p.key] = p
        trust = _extract_trust_principals(r.get("AssumeRolePolicyDocument", {}))
        meta = principal_meta.get(arn, {})
        ptype = C.PRINCIPAL_SERVICE if meta.get("is_service") else C.PRINCIPAL_ROLE
        env.principals.append(ParsedPrincipal(
            arn=arn,
            name=r.get("RoleName", arn),
            principal_type=ptype,
            inline_policies=inline,
            attached_policy_keys=[m["PolicyArn"] for m in r.get("AttachedManagedPolicies", [])],
            trusted_principals=trust,
            meta=meta,
        ))

    # 5. Resources (CloudGraphSec extension — not part of the AWS dump).
    for res in meta_block.get("Resources", []):
        env.resources.append(ParsedResource(
            arn=res["Arn"],
            name=res.get("Name", res["Arn"]),
            resource_type=res.get("ResourceType", "s3"),
            region=res.get("Region", "global"),
            sensitivity_score=float(res.get("SensitivityScore", 0.0)),
            is_publicly_accessible=bool(res.get("IsPubliclyAccessible", False)),
            contains_secrets=bool(res.get("ContainsSecrets", False)),
            delegates_to=res.get("DelegatesTo", []),
            meta=res.get("Meta", {}),
        ))

    return env


def load_environment(path: str, name: Optional[str] = None) -> ParsedEnvironment:
    """Load and parse an IAM JSON file from disk."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return parse_environment(data, name=name or path)


# --------------------------------------------------------------------------- #
# Live-environment guard (research-ethics constraint)
# --------------------------------------------------------------------------- #
def looks_like_live_environment(data: Dict[str, Any]) -> bool:
    """Heuristic: warn if a dump appears to come from a *real* AWS account.

    The simulator always stamps ``_CloudGraphSec.Synthetic = true``. A dump that
    has real-looking auth details but no synthetic marker is treated as
    potentially live so callers can refuse / warn (research-ethics constraint).
    """
    meta = data.get("_CloudGraphSec", {})
    if meta.get("Synthetic") is True:
        return False
    # Real dumps have these top-level keys and no synthetic marker.
    has_real_shape = any(
        k in data for k in ("UserDetailList", "RoleDetailList", "Policies")
    )
    return bool(has_real_shape)
