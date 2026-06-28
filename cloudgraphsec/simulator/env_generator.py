"""
env_generator.py — synthetic but structurally-realistic cloud IAM generator.

Produces an IAM authorization dump in the same shape as
``aws iam get-account-authorization-details`` (so real third-party tools can
parse it) extended with a ``_CloudGraphSec`` metadata block carrying the
resource inventory and per-principal credential metadata that the standard dump
does not contain.

Design choices
--------------
* **Power-law policy attachment.** A handful of "power" principals accrue many
  policies while the long tail has one or two — matching real organisations.
* **Realistic-but-benign baseline.** The clean environment contains *no*
  injected privilege-escalation primitives. ``attack_injector`` adds those on
  top so ground truth is precise.
* **Deterministic.** Everything is driven by a seeded ``random.Random`` so
  scenarios are reproducible (thesis requirement).
* **Synthetic marker.** Every dump is stamped ``Synthetic: true`` so the live
  environment guard never mistakes it for a real account.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..core import constants as C


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class EnvConfig:
    name: str = "aws_custom"
    account_id: str = "123456789012"
    num_users: int = 50
    num_roles: int = 20
    num_groups: int = 6
    num_services: int = 8           # service-linked / execution roles
    num_resources: int = 40
    num_managed_policies: int = 30
    difficulty: str = "MEDIUM"      # EASY | MEDIUM | HARD (affects injector)
    seed: int = 1337
    cross_account_fraction: float = 0.08

    @classmethod
    def small(cls) -> "EnvConfig":
        return cls(name="aws_small", num_users=40, num_roles=12, num_groups=5,
                   num_services=6, num_resources=25, num_managed_policies=20,
                   difficulty="EASY", seed=11)

    @classmethod
    def medium(cls) -> "EnvConfig":
        return cls(name="aws_medium", num_users=140, num_roles=45, num_groups=12,
                   num_services=15, num_resources=90, num_managed_policies=60,
                   difficulty="MEDIUM", seed=22)

    @classmethod
    def enterprise(cls) -> "EnvConfig":
        return cls(name="aws_enterprise", num_users=380, num_roles=110,
                   num_groups=28, num_services=40, num_resources=240,
                   num_managed_policies=180, difficulty="HARD", seed=33)


# Benign action pools per service (read/list heavy — no privesc primitives).
_BENIGN_ACTIONS: Dict[str, List[str]] = {
    "s3": ["s3:GetObject", "s3:ListBucket", "s3:PutObject", "s3:GetBucketLocation"],
    "ec2": ["ec2:DescribeInstances", "ec2:DescribeVolumes", "ec2:DescribeTags"],
    "lambda": ["lambda:GetFunction", "lambda:ListFunctions", "lambda:InvokeFunction"],
    "rds": ["rds:DescribeDBInstances", "rds:ListTagsForResource"],
    "dynamodb": ["dynamodb:GetItem", "dynamodb:Query", "dynamodb:Scan"],
    "cloudwatch": ["cloudwatch:GetMetricData", "logs:GetLogEvents"],
    "secretsmanager": ["secretsmanager:DescribeSecret", "secretsmanager:ListSecrets"],
}
_SERVICES = list(_BENIGN_ACTIONS.keys())


@dataclass
class _Builder:
    cfg: EnvConfig
    rng: random.Random
    users: List[Dict[str, Any]] = field(default_factory=list)
    groups: List[Dict[str, Any]] = field(default_factory=list)
    roles: List[Dict[str, Any]] = field(default_factory=list)
    policies: List[Dict[str, Any]] = field(default_factory=list)
    resources: List[Dict[str, Any]] = field(default_factory=list)
    principal_meta: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # -- arn helpers ----------------------------------------------------- #
    def user_arn(self, name: str) -> str:
        return f"arn:aws:iam::{self.cfg.account_id}:user/{name}"

    def role_arn(self, name: str) -> str:
        return f"arn:aws:iam::{self.cfg.account_id}:role/{name}"

    def group_arn(self, name: str) -> str:
        return f"arn:aws:iam::{self.cfg.account_id}:group/{name}"

    def policy_arn(self, name: str) -> str:
        return f"arn:aws:iam::{self.cfg.account_id}:policy/{name}"

    # -- policy documents ----------------------------------------------- #
    def _benign_statement(self, n_services: int) -> Dict[str, Any]:
        services = self.rng.sample(_SERVICES, k=min(n_services, len(_SERVICES)))
        actions: List[str] = []
        for s in services:
            actions.extend(self.rng.sample(
                _BENIGN_ACTIONS[s], k=self.rng.randint(1, len(_BENIGN_ACTIONS[s]))))
        # Resource scoping: occasionally wildcard (a near-miss, still benign).
        resource = "*" if self.rng.random() < 0.25 else [
            f"arn:aws:{services[0]}:::*"
        ]
        stmt = {"Effect": "Allow", "Action": actions, "Resource": resource}
        if self.rng.random() < 0.3:
            stmt["Condition"] = {"Bool": {"aws:MultiFactorAuthPresent": "true"}}
        return stmt

    def _make_managed_policies(self) -> None:
        # A couple of AWS-managed look-alikes for realism.
        self.policies.append({
            "PolicyName": "ReadOnlyAccess",
            "Arn": "arn:aws:iam::aws:policy/ReadOnlyAccess",
            "DefaultVersionId": "v1",
            "AttachmentCount": 0,
            "PolicyVersionList": [{
                "VersionId": "v1", "IsDefaultVersion": True,
                "Document": {"Version": "2012-10-17", "Statement": [
                    {"Effect": "Allow",
                     "Action": ["s3:Get*", "s3:List*", "ec2:Describe*", "rds:Describe*"],
                     "Resource": "*"}]},
            }],
        })
        for i in range(self.cfg.num_managed_policies):
            name = f"app-policy-{i:03d}"
            doc = {"Version": "2012-10-17",
                   "Statement": [self._benign_statement(self.rng.randint(1, 3))
                                 for _ in range(self.rng.randint(1, 3))]}
            self.policies.append({
                "PolicyName": name,
                "Arn": self.policy_arn(name),
                "DefaultVersionId": "v1",
                "AttachmentCount": 0,
                "PolicyVersionList": [{"VersionId": "v1", "IsDefaultVersion": True,
                                       "Document": doc}],
            })

    def _managed_arns(self) -> List[str]:
        return [p["Arn"] for p in self.policies]

    # -- power-law attachment count ------------------------------------- #
    def _powerlaw_count(self, available: int, max_attach: int = 6) -> int:
        # Zipf-ish: most principals get 1, few get many.
        r = self.rng.random()
        if r < 0.6:
            k = 1
        elif r < 0.85:
            k = 2
        elif r < 0.96:
            k = self.rng.randint(3, 4)
        else:
            k = self.rng.randint(5, max_attach)
        return min(k, available)

    def _cred_meta(self, is_service: bool, privilege_level: float) -> Dict[str, Any]:
        return {
            "mfa_enabled": (not is_service) and self.rng.random() < 0.6,
            "access_key_age_days": self.rng.randint(0, 400),
            "last_used_days": self.rng.randint(0, 300),
            "cross_account": self.rng.random() < self.cfg.cross_account_fraction,
            "privilege_level": round(privilege_level, 3),
            "is_service": is_service,
        }

    # -- entity construction -------------------------------------------- #
    def _make_groups(self) -> None:
        managed = self._managed_arns()
        for i in range(self.cfg.num_groups):
            name = f"group-{['dev','ops','data','sec','qa','platform','finance','admin'][i % 8]}-{i}"
            arn = self.group_arn(name)
            attached = self.rng.sample(managed, k=min(self._powerlaw_count(len(managed)),
                                                       len(managed)))
            self.groups.append({
                "GroupName": name, "Arn": arn, "GroupId": f"AGPA{i:08d}",
                "Path": "/",
                "GroupPolicyList": [],
                "AttachedManagedPolicies": [
                    {"PolicyName": a.split("/")[-1], "PolicyArn": a} for a in attached],
            })
            self.principal_meta[arn] = self._cred_meta(False, 0.2)

    def _make_users(self) -> None:
        managed = self._managed_arns()
        for i in range(self.cfg.num_users):
            name = f"user-{i:04d}"
            arn = self.user_arn(name)
            n_groups = 1 if self.rng.random() < 0.7 else self.rng.randint(1, 3)
            user_groups = [g["GroupName"]
                           for g in self.rng.sample(self.groups,
                                                    k=min(n_groups, len(self.groups)))]
            attached = self.rng.sample(managed,
                                       k=min(self._powerlaw_count(len(managed)),
                                             len(managed)))
            inline = []
            if self.rng.random() < 0.2:
                inline.append({
                    "PolicyName": f"{name}-inline",
                    "PolicyDocument": {"Version": "2012-10-17",
                                       "Statement": [self._benign_statement(1)]},
                })
            self.users.append({
                "UserName": name, "Arn": arn, "UserId": f"AIDA{i:08d}", "Path": "/",
                "GroupList": user_groups,
                "AttachedManagedPolicies": [
                    {"PolicyName": a.split("/")[-1], "PolicyArn": a} for a in attached],
                "UserPolicyList": inline,
            })
            self.principal_meta[arn] = self._cred_meta(False, self.rng.uniform(0.05, 0.4))

    def _trust_doc(self, principals: List[str]) -> Dict[str, Any]:
        return {"Version": "2012-10-17", "Statement": [{
            "Effect": "Allow",
            "Principal": {"AWS": principals},
            "Action": "sts:AssumeRole",
        }]}

    def _make_roles(self) -> None:
        managed = self._managed_arns()
        all_user_arns = [u["Arn"] for u in self.users]
        # Application / human-assumable roles.
        for i in range(self.cfg.num_roles):
            name = f"role-app-{i:03d}"
            arn = self.role_arn(name)
            trustees = self.rng.sample(all_user_arns,
                                       k=min(self.rng.randint(1, 3), len(all_user_arns)))
            attached = self.rng.sample(managed,
                                       k=min(self._powerlaw_count(len(managed)),
                                             len(managed)))
            self.roles.append({
                "RoleName": name, "Arn": arn, "RoleId": f"AROA{i:08d}", "Path": "/",
                "AssumeRolePolicyDocument": self._trust_doc(trustees),
                "AttachedManagedPolicies": [
                    {"PolicyName": a.split("/")[-1], "PolicyArn": a} for a in attached],
                "RolePolicyList": [],
            })
            self.principal_meta[arn] = self._cred_meta(False, self.rng.uniform(0.1, 0.5))
        # Service-linked / execution roles (Lambda, EC2, Glue, ...).
        for i in range(self.cfg.num_services):
            svc = self.rng.choice(["lambda", "ec2", "glue", "ecs"])
            name = f"role-svc-{svc}-{i:03d}"
            arn = self.role_arn(name)
            attached = self.rng.sample(managed, k=min(2, len(managed)))
            self.roles.append({
                "RoleName": name, "Arn": arn, "RoleId": f"AROS{i:08d}", "Path": "/service-role/",
                "AssumeRolePolicyDocument": {"Version": "2012-10-17", "Statement": [{
                    "Effect": "Allow",
                    "Principal": {"Service": f"{svc}.amazonaws.com"},
                    "Action": "sts:AssumeRole"}]},
                "AttachedManagedPolicies": [
                    {"PolicyName": a.split("/")[-1], "PolicyArn": a} for a in attached],
                "RolePolicyList": [],
            })
            meta = self._cred_meta(True, self.rng.uniform(0.2, 0.6))
            self.principal_meta[arn] = meta

    def _make_resources(self) -> None:
        rtypes = C.RESOURCE_TYPES
        for i in range(self.cfg.num_resources):
            rtype = self.rng.choice(rtypes)
            region = self.rng.choice(C.AWS_REGIONS)
            name = f"{rtype}-res-{i:04d}"
            if rtype == "s3":
                arn = f"arn:aws:s3:::{name}"
            elif rtype == "secret":
                arn = f"arn:aws:secretsmanager:{region}:{self.cfg.account_id}:secret:{name}"
            else:
                arn = f"arn:aws:{rtype}:{region}:{self.cfg.account_id}:{name}"
            sensitivity = self.rng.random()
            contains_secrets = rtype in ("secret", "rds") or sensitivity > 0.85
            self.resources.append({
                "Arn": arn, "Name": name, "ResourceType": rtype, "Region": region,
                "SensitivityScore": round(sensitivity, 3),
                "IsPubliclyAccessible": self.rng.random() < 0.1,
                "ContainsSecrets": bool(contains_secrets),
                "DelegatesTo": [],
            })
        # Wire some execution-role delegations (resource -> service role).
        svc_roles = [r["Arn"] for r in self.roles if "/service-role/" in r["Path"]]
        for res in self.resources:
            if res["ResourceType"] in ("lambda", "ec2") and svc_roles and self.rng.random() < 0.5:
                res["DelegatesTo"] = [self.rng.choice(svc_roles)]

    def _wire_benign_assume(self) -> None:
        """Grant some trustees a (benign, scoped) sts:AssumeRole on roles that
        trust them, so the clean graph contains label-0 ASSUMES_ROLE edges for
        the classifier to contrast against malicious chains."""
        user_by_arn = {u["Arn"]: u for u in self.users}
        for role in self.roles:
            if "/service-role/" in role["Path"]:
                continue
            stmts = role["AssumeRolePolicyDocument"]["Statement"]
            trustees: List[str] = []
            for s in stmts:
                aws = s.get("Principal", {}).get("AWS", [])
                trustees.extend(aws if isinstance(aws, list) else [aws])
            for tarn in trustees:
                u = user_by_arn.get(tarn)
                if u is None or self.rng.random() > 0.5:
                    continue
                u.setdefault("UserPolicyList", []).append({
                    "PolicyName": f"assume-{role['RoleName']}",
                    "PolicyDocument": {"Version": "2012-10-17", "Statement": [{
                        "Effect": "Allow", "Action": "sts:AssumeRole",
                        "Resource": role["Arn"]}]},
                })

    # -- assemble -------------------------------------------------------- #
    def build(self) -> Dict[str, Any]:
        self._make_managed_policies()
        self._make_groups()
        self._make_users()
        self._make_roles()
        self._make_resources()
        self._wire_benign_assume()
        return {
            "UserDetailList": self.users,
            "GroupDetailList": self.groups,
            "RoleDetailList": self.roles,
            "Policies": self.policies,
            "_CloudGraphSec": {
                "Synthetic": True,
                "AccountId": self.cfg.account_id,
                "Cloud": "aws",
                "ScenarioName": self.cfg.name,
                "Difficulty": self.cfg.difficulty,
                "Seed": self.cfg.seed,
                "Resources": self.resources,
                "PrincipalMeta": self.principal_meta,
            },
        }


def generate_environment(cfg: Optional[EnvConfig] = None) -> Dict[str, Any]:
    """Generate a clean (attack-free) synthetic IAM environment dict."""
    cfg = cfg or EnvConfig()
    rng = random.Random(cfg.seed)
    return _Builder(cfg=cfg, rng=rng).build()
