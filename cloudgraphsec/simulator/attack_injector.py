"""
attack_injector.py — inject known privilege-escalation patterns as ground truth.

Takes a *clean* environment dict (from ``env_generator``) and injects N attack
paths drawn from the seeded privesc-pattern library in
:mod:`cloudgraphsec.core.constants`. Returns the modified dict plus a list of
structured ``Attack`` descriptors. ``ground_truth_labeler`` later resolves those
descriptors to concrete graph edges and writes the labels CSV.

Difficulty controls path shape:
  EASY    single-hop  (source user holds the primitive directly)
  MEDIUM  2-3 hop sts:AssumeRole chain then the primitive
  HARD    5+ hop chain, condition-constrained near-misses, cross-service

Injection is additive and idempotent per call (new entities get unique ids), so
the same clean environment can be re-used across difficulty levels.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..core import constants as C


@dataclass
class Attack:
    """Ground-truth descriptor for one injected attack path."""
    attack_id: str
    pattern_id: str
    technique: str
    mitre: str
    severity: float
    source_principal: str
    policy_key: str                       # policy holding the privesc primitive
    actions: List[str]
    target_resource: Optional[str] = None
    role_chain: List[str] = field(default_factory=list)  # [source, r1, ..., holder]
    hops: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_DIFFICULTY_HOPS = {"EASY": (0, 0), "MEDIUM": (1, 2), "HARD": (3, 5)}


class AttackInjector:
    def __init__(self, env: Dict[str, Any], seed: int = 7):
        self.env = env
        self.rng = random.Random(seed)
        self.meta = env["_CloudGraphSec"]
        self.account_id = self.meta["AccountId"]
        self.difficulty = self.meta.get("Difficulty", "MEDIUM")
        self.attacks: List[Attack] = []
        self._counter = 0
        # Index principals/resources for selection.
        self._users = env["UserDetailList"]
        self._roles = env["RoleDetailList"]
        self._resources = self.meta["Resources"]
        # App roles present *before* injection — valid sts:AssumeRole targets.
        self._app_role_arns = [r["Arn"] for r in self._roles
                               if "/service-role/" not in r.get("Path", "/")]

    # ------------------------------------------------------------------ #
    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}-{self._counter:03d}"

    def role_arn(self, name: str) -> str:
        return f"arn:aws:iam::{self.account_id}:role/{name}"

    def _low_priv_users(self) -> List[Dict[str, Any]]:
        out = []
        for u in self._users:
            pl = self.meta["PrincipalMeta"].get(u["Arn"], {}).get("privilege_level", 0.5)
            if pl < 0.35:
                out.append(u)
        return out or self._users

    def _pick_target_resource(self, prefer_secrets: bool = False) -> Optional[Dict[str, Any]]:
        pool = self._resources
        if prefer_secrets:
            secret_pool = [r for r in pool if r.get("ContainsSecrets")]
            pool = secret_pool or pool
        if not pool:
            return None
        # Prefer high-sensitivity targets.
        pool = sorted(pool, key=lambda r: r.get("SensitivityScore", 0), reverse=True)
        topk = pool[: max(1, len(pool) // 3)]
        return self.rng.choice(topk)

    # ------------------------------------------------------------------ #
    def _make_primitive_policy(self, owner_arn: str, actions: List[str],
                               target_arn: Optional[str],
                               condition_constrained: bool = False) -> Tuple[str, Dict[str, Any]]:
        """Build an inline policy document granting ``actions`` and return
        (policy_name, policy_entry)."""
        name = self._next_id("privesc")
        resource = target_arn if target_arn else "*"
        stmt: Dict[str, Any] = {"Effect": "Allow", "Action": actions, "Resource": resource}
        if condition_constrained:
            stmt["Condition"] = {"StringEquals": {"aws:RequestedRegion": "us-east-1"}}
        doc = {"Version": "2012-10-17", "Statement": [stmt]}
        return name, {"PolicyName": name, "PolicyDocument": doc}

    def _attach_inline_to(self, entity: Dict[str, Any], key: str,
                          policy_entry: Dict[str, Any]) -> None:
        entity.setdefault(key, []).append(policy_entry)

    def _new_role(self, suffix: str, trustees: List[str]) -> Dict[str, Any]:
        name = f"role-priv-{self._next_id(suffix)}"
        arn = self.role_arn(name)
        role = {
            "RoleName": name, "Arn": arn, "RoleId": f"AROZ{self._counter:07d}",
            "Path": "/",
            "AssumeRolePolicyDocument": {"Version": "2012-10-17", "Statement": [{
                "Effect": "Allow", "Principal": {"AWS": trustees},
                "Action": "sts:AssumeRole"}]},
            "AttachedManagedPolicies": [],
            "RolePolicyList": [],
        }
        self._roles.append(role)
        self.meta["PrincipalMeta"][arn] = {
            "mfa_enabled": False, "access_key_age_days": 0, "last_used_days": 0,
            "cross_account": False, "privilege_level": 0.6, "is_service": False,
        }
        return role

    # ------------------------------------------------------------------ #
    def _inject_one(self, pattern: Dict[str, Any]) -> Optional[Attack]:
        source = self.rng.choice(self._low_priv_users())
        source_arn = source["Arn"]
        lo, hi = _DIFFICULTY_HOPS.get(self.difficulty, (1, 2))
        n_hops = self.rng.randint(lo, hi)

        actions = list(pattern["actions"])
        is_secret_pattern = any("secretsmanager" in a for a in actions)
        is_assume_pattern = actions == ["sts:AssumeRole"]
        target_res = self._pick_target_resource(prefer_secrets=is_secret_pattern)
        target_arn = target_res["Arn"] if (target_res and is_secret_pattern) else None

        # A pure sts:AssumeRole primitive is scoped to one concrete role (never
        # "*", which would explode into an assume edge to every role).
        assume_target = None
        if is_assume_pattern and self._app_role_arns:
            assume_target = self.rng.choice(self._app_role_arns)
        primitive_resource = assume_target or target_arn

        condition = self.difficulty == "HARD" and self.rng.random() < 0.4

        if n_hops == 0:
            # Direct: source user holds the primitive.
            pname, entry = self._make_primitive_policy(
                source_arn, actions, primitive_resource, condition)
            self._attach_inline_to(source, "UserPolicyList", entry)
            policy_key = f"{source_arn}#inline#{pname}"
            chain = [source_arn]
        else:
            # Build an sts:AssumeRole chain ending in the holder role.
            chain = [source_arn]
            prev_arn = source_arn
            prev_entity = source
            prev_key = "UserPolicyList"
            for h in range(n_hops):
                role = self._new_role(f"h{h}", trustees=[prev_arn])
                # prev grants sts:AssumeRole on this role.
                ap_name, ap_entry = self._make_primitive_policy(
                    prev_arn, ["sts:AssumeRole"], role["Arn"])
                self._attach_inline_to(prev_entity, prev_key, ap_entry)
                chain.append(role["Arn"])
                prev_arn, prev_entity, prev_key = role["Arn"], role, "RolePolicyList"
            holder = prev_entity
            holder_arn = prev_arn
            pname, entry = self._make_primitive_policy(
                holder_arn, actions, primitive_resource, condition)
            self._attach_inline_to(holder, "RolePolicyList", entry)
            policy_key = f"{holder_arn}#inline#{pname}"

        # Append the scoped assume target so its ASSUMES_ROLE edge is labelled.
        if assume_target and assume_target not in chain:
            chain.append(assume_target)

        attack = Attack(
            attack_id=self._next_id("attack"),
            pattern_id=pattern["id"],
            technique=pattern["technique"],
            mitre=pattern["mitre"],
            severity=float(pattern["severity"]),
            source_principal=source_arn,
            policy_key=policy_key,
            actions=actions,
            target_resource=target_arn,
            role_chain=chain,
            hops=len(chain),
        )
        self.attacks.append(attack)
        return attack

    # ------------------------------------------------------------------ #
    def inject(self, num_attacks: Optional[int] = None) -> Tuple[Dict[str, Any], List[Attack]]:
        """Inject ``num_attacks`` privesc paths (defaults to ~6% of principals)."""
        if num_attacks is None:
            n_principals = len(self._users) + len(self._roles)
            num_attacks = max(3, int(round(0.06 * n_principals)))
        patterns = C.PRIVESC_PATTERNS
        for _ in range(num_attacks):
            self._inject_one(self.rng.choice(patterns))
        self.meta["InjectedAttacks"] = [a.to_dict() for a in self.attacks]
        return self.env, self.attacks


def inject_attacks(env: Dict[str, Any], num_attacks: Optional[int] = None,
                   seed: int = 7) -> Tuple[Dict[str, Any], List[Attack]]:
    """Convenience wrapper: inject privesc patterns into a clean environment."""
    return AttackInjector(env, seed=seed).inject(num_attacks)
