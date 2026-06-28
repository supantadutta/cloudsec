"""
Core taxonomy and constants for CloudGraphSec.

This module is the single source of truth for:
  * Heterogeneous node / edge type names used across the graph builder,
    feature engineering and the GNN HeteroData adapter.
  * The seeded library of known IAM privilege-escalation actions and
    multi-action attack patterns used as ground truth by the simulator.
  * MITRE ATT&CK (Cloud) technique mappings.
  * Feature-vector schemas per node type (so feature engineering and the
    model input dimension stay in lock-step).

Everything here is plain Python data so it can be imported without any heavy
ML dependency (torch / torch_geometric). Keep it dependency-free.
"""
from __future__ import annotations

from typing import Dict, List

# --------------------------------------------------------------------------- #
# Node and edge type taxonomy (heterogeneous graph)
# --------------------------------------------------------------------------- #

# Canonical node "kinds". Stored on every NetworkX node as attribute ``kind``.
NODE_PRINCIPAL = "principal"
NODE_RESOURCE = "resource"
NODE_POLICY = "policy"
NODE_PERMISSION = "permission"

NODE_TYPES: List[str] = [
    NODE_PRINCIPAL,
    NODE_RESOURCE,
    NODE_POLICY,
    NODE_PERMISSION,
]

# Principal sub-kinds (stored as attribute ``principal_type``).
PRINCIPAL_USER = "user"
PRINCIPAL_ROLE = "role"
PRINCIPAL_GROUP = "group"
PRINCIPAL_SERVICE = "service"  # service account / service-linked role

# Canonical edge relation names. Stored on every edge as attribute ``etype``.
EDGE_ASSUMES_ROLE = "ASSUMES_ROLE"      # Principal -> Principal
EDGE_HAS_POLICY = "HAS_POLICY"          # Principal -> Policy
EDGE_GRANTS = "GRANTS"                  # Policy -> Permission
EDGE_CAN_ACCESS = "CAN_ACCESS"          # Permission -> Resource
EDGE_MEMBER_OF = "MEMBER_OF"            # Principal -> Group
EDGE_DELEGATES_TO = "DELEGATES_TO"      # Resource -> Principal (exec role)

EDGE_TYPES: List[str] = [
    EDGE_ASSUMES_ROLE,
    EDGE_HAS_POLICY,
    EDGE_GRANTS,
    EDGE_CAN_ACCESS,
    EDGE_MEMBER_OF,
    EDGE_DELEGATES_TO,
]

# (src_kind, etype, dst_kind) canonical relation triples for the PyG HeteroData
# adapter. Message passing in HeteroConv is defined over exactly these triples.
RELATION_TRIPLES = [
    (NODE_PRINCIPAL, EDGE_ASSUMES_ROLE, NODE_PRINCIPAL),
    (NODE_PRINCIPAL, EDGE_HAS_POLICY, NODE_POLICY),
    (NODE_POLICY, EDGE_GRANTS, NODE_PERMISSION),
    (NODE_PERMISSION, EDGE_CAN_ACCESS, NODE_RESOURCE),
    (NODE_PRINCIPAL, EDGE_MEMBER_OF, NODE_PRINCIPAL),  # group is a principal kind
    (NODE_RESOURCE, EDGE_DELEGATES_TO, NODE_PRINCIPAL),
]

# --------------------------------------------------------------------------- #
# Known privilege-escalation action library
# --------------------------------------------------------------------------- #
# Single IAM actions that are independently dangerous (a principal holding the
# action on a permissive resource can escalate). Mapped to the canonical
# escalation technique name. Derived from well-documented AWS IAM privesc
# research (Rhino Security Labs, PMapper, AWS IAM best-practice guidance).

KNOWN_PRIVESC_ACTIONS: Dict[str, str] = {
    "iam:CreatePolicyVersion": "policy_overwrite",
    "iam:SetDefaultPolicyVersion": "policy_version_rollback",
    "iam:CreateLoginProfile": "console_hijack",
    "iam:UpdateLoginProfile": "console_password_reset",
    "iam:CreateAccessKey": "access_key_creation",
    "iam:AttachUserPolicy": "attach_admin_policy",
    "iam:AttachRolePolicy": "attach_admin_policy",
    "iam:AttachGroupPolicy": "attach_admin_policy",
    "iam:PutUserPolicy": "inline_policy_injection",
    "iam:PutRolePolicy": "inline_policy_injection",
    "iam:PutGroupPolicy": "inline_policy_injection",
    "iam:AddUserToGroup": "group_privilege_inheritance",
    "iam:UpdateAssumeRolePolicy": "trust_policy_tampering",
    "iam:PassRole": "pass_role",
    "sts:AssumeRole": "role_assumption",
}

# Multi-action attack patterns. Each pattern is a *set* of actions that, held in
# combination by a single principal (or reachable through a role chain), forms a
# privilege-escalation primitive. ``technique`` is the human-readable label and
# ``mitre`` maps to MITRE ATT&CK Cloud.

PRIVESC_PATTERNS: List[Dict] = [
    {
        "id": "passrole_ec2",
        "actions": ["iam:PassRole", "ec2:RunInstances"],
        "technique": "iam:PassRole -> EC2 RunInstances with privileged role",
        "mitre": "T1078.004",
        "severity": 0.9,
    },
    {
        "id": "passrole_lambda",
        "actions": ["iam:PassRole", "lambda:CreateFunction"],
        "technique": "iam:PassRole -> Lambda CreateFunction",
        "mitre": "T1078.004",
        "severity": 0.9,
    },
    {
        "id": "passrole_lambda_invoke",
        "actions": ["iam:PassRole", "lambda:CreateFunction", "lambda:InvokeFunction"],
        "technique": "iam:PassRole -> Lambda CreateFunction -> Invoke",
        "mitre": "T1078.004",
        "severity": 0.92,
    },
    {
        "id": "passrole_glue",
        "actions": ["iam:PassRole", "glue:CreateDevEndpoint"],
        "technique": "iam:PassRole -> Glue CreateDevEndpoint",
        "mitre": "T1078.004",
        "severity": 0.85,
    },
    {
        "id": "passrole_cloudformation",
        "actions": ["iam:PassRole", "cloudformation:CreateStack"],
        "technique": "iam:PassRole -> CloudFormation CreateStack",
        "mitre": "T1078.004",
        "severity": 0.85,
    },
    {
        "id": "policy_version_overwrite",
        "actions": ["iam:CreatePolicyVersion"],
        "technique": "iam:CreatePolicyVersion -> overwrite managed policy",
        "mitre": "T1098",
        "severity": 0.88,
    },
    {
        "id": "attach_admin",
        "actions": ["iam:AttachUserPolicy"],
        "technique": "iam:AttachUserPolicy -> attach AdministratorAccess",
        "mitre": "T1098",
        "severity": 0.95,
    },
    {
        "id": "attach_role_admin",
        "actions": ["iam:AttachRolePolicy"],
        "technique": "iam:AttachRolePolicy -> attach AdministratorAccess to role",
        "mitre": "T1098",
        "severity": 0.93,
    },
    {
        "id": "login_profile_hijack",
        "actions": ["iam:CreateLoginProfile"],
        "technique": "iam:CreateLoginProfile -> hijack console access",
        "mitre": "T1098",
        "severity": 0.8,
    },
    {
        "id": "assume_role_chain",
        "actions": ["sts:AssumeRole"],
        "technique": "sts:AssumeRole chain (multi-hop lateral movement)",
        "mitre": "T1550.001",
        "severity": 0.7,
    },
    {
        "id": "secrets_theft",
        "actions": ["secretsmanager:GetSecretValue"],
        "technique": "secretsmanager:GetSecretValue -> credential theft",
        "mitre": "T1552.004",
        "severity": 0.82,
    },
    {
        "id": "ssm_command",
        "actions": ["ssm:SendCommand"],
        "technique": "ssm:SendCommand -> remote code execution on EC2",
        "mitre": "T1651",
        "severity": 0.8,
    },
]

# Flat set of all actions that participate in any privesc pattern, for fast
# membership tests during feature engineering.
PRIVESC_PATTERN_ACTIONS = sorted(
    {a for p in PRIVESC_PATTERNS for a in p["actions"]} | set(KNOWN_PRIVESC_ACTIONS)
)

# --------------------------------------------------------------------------- #
# MITRE ATT&CK Cloud mapping (technique id -> description)
# --------------------------------------------------------------------------- #
MITRE_TECHNIQUES: Dict[str, str] = {
    "T1078.004": "Valid Accounts: Cloud Accounts",
    "T1098": "Account Manipulation",
    "T1548.005": "Abuse Elevation Control Mechanism: Temporary Elevated Cloud Access",
    "T1550.001": "Use Alternate Authentication Material: Application Access Token",
    "T1552.004": "Unsecured Credentials: Private Keys",
    "T1651": "Cloud Administration Command",
}

# --------------------------------------------------------------------------- #
# Action classification helpers (control-plane vs data-plane, admin actions)
# --------------------------------------------------------------------------- #
# Service prefixes whose actions mutate identity / access (control plane).
CONTROL_PLANE_PREFIXES = ("iam:", "sts:", "organizations:", "sso:", "kms:")

# Service prefixes that touch data (data plane).
DATA_PLANE_PREFIXES = (
    "s3:", "dynamodb:", "rds:", "secretsmanager:", "ssm:", "kms:Decrypt",
)

# Actions considered "admin" (write/modify on identity or broad management).
ADMIN_ACTION_KEYWORDS = (
    "Create", "Delete", "Put", "Attach", "Detach", "Update", "Add", "Remove",
    "Set", "PassRole", "AssumeRole", "RunInstances",
)

# --------------------------------------------------------------------------- #
# Resource taxonomy
# --------------------------------------------------------------------------- #
RESOURCE_TYPES: List[str] = [
    "s3", "ec2", "lambda", "rds", "secret", "dynamodb", "iam_role", "kms_key",
]

AWS_REGIONS: List[str] = [
    "us-east-1", "us-west-2", "eu-west-1", "ap-south-1", "global",
]

# --------------------------------------------------------------------------- #
# Feature-vector schemas. Order matters: index == feature column. The GNN input
# dimension per node type is len(<KIND>_FEATURES).
# --------------------------------------------------------------------------- #
PRINCIPAL_FEATURES: List[str] = [
    "is_human",
    "is_service",
    "mfa_enabled",
    "access_key_age_days_norm",
    "last_used_days_norm",
    "policy_count_norm",
    "cross_account",
    "privilege_level",
]

PERMISSION_FEATURES: List[str] = [
    "is_admin_action",
    "is_data_plane",
    "is_control_plane",
    "resource_wildcard",
    "condition_constrained",
    "known_privesc_action",
]

# Resource features: scalar/bool block + one-hot(region) + one-hot(resource_type)
RESOURCE_SCALAR_FEATURES: List[str] = [
    "sensitivity_score",
    "is_publicly_accessible",
    "contains_secrets",
]
RESOURCE_FEATURES: List[str] = (
    RESOURCE_SCALAR_FEATURES
    + [f"region_{r}" for r in AWS_REGIONS]
    + [f"rtype_{t}" for t in RESOURCE_TYPES]
)

# Policy nodes carry light structural features (they are mostly relays).
POLICY_FEATURES: List[str] = [
    "is_aws_managed",
    "statement_count_norm",
    "grants_wildcard_resource",
    "grants_privesc_action",
]

NODE_FEATURE_SCHEMA: Dict[str, List[str]] = {
    NODE_PRINCIPAL: PRINCIPAL_FEATURES,
    NODE_PERMISSION: PERMISSION_FEATURES,
    NODE_RESOURCE: RESOURCE_FEATURES,
    NODE_POLICY: POLICY_FEATURES,
}

NODE_FEATURE_DIM: Dict[str, int] = {k: len(v) for k, v in NODE_FEATURE_SCHEMA.items()}

# Normalisation caps (days). Values above the cap saturate to 1.0.
ACCESS_KEY_AGE_CAP = 365.0
LAST_USED_CAP = 365.0
POLICY_COUNT_CAP = 20.0
STATEMENT_COUNT_CAP = 30.0


def classify_action(action: str) -> Dict[str, bool]:
    """Return a dict of boolean classification flags for a single IAM action.

    Used by both feature engineering (permission nodes) and the rule-based
    baseline. Pure function, no side effects.
    """
    is_control = action.startswith(CONTROL_PLANE_PREFIXES)
    is_data = action.startswith(DATA_PLANE_PREFIXES)
    is_admin = any(k in action for k in ADMIN_ACTION_KEYWORDS)
    is_privesc = action in PRIVESC_PATTERN_ACTIONS
    return {
        "is_control_plane": bool(is_control),
        "is_data_plane": bool(is_data),
        "is_admin_action": bool(is_admin),
        "known_privesc_action": bool(is_privesc),
    }
