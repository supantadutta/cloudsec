"""
gnn/dataset.py — multi-environment dataset assembly for the edge classifier.

A single IAM environment is one graph. To train/evaluate without leakage the
thesis protocol splits **by environment** (70/15/15), so we synthesise a
population of environments with varied size, seed and difficulty, then build a
PyG ``HeteroData`` graph per environment together with the ground-truth attack
paths needed for path-level metrics (MRR / false-negative analysis).

Each dataset record is an :class:`EnvRecord` bundling the NetworkX graph, the
``HeteroBundle`` (tensors + registry), and the resolved attack paths.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import networkx as nx

from ..core.graph_builder import build_graph
from ..core.policy_parser import parse_environment
from ..simulator.attack_injector import Attack, inject_attacks
from ..simulator.env_generator import EnvConfig, generate_environment
from ..simulator.ground_truth_labeler import label_graph
from .data import HeteroBundle, build_hetero_data

GraphEdge = Tuple[str, str, str]


@dataclass
class EnvRecord:
    name: str
    graph: nx.MultiDiGraph
    bundle: HeteroBundle
    attacks: List[Attack]
    attack_paths: Dict[str, List[GraphEdge]]
    difficulty: str

    @property
    def num_positive_edges(self) -> int:
        return sum(1 for _, _, _, d in self.graph.edges(keys=True, data=True)
                   if d.get("label", 0) == 1)


_DIFFICULTY_USERS = {"EASY": (25, 55), "MEDIUM": (60, 160), "HARD": (120, 260)}


def _sample_config(rng: random.Random, idx: int) -> EnvConfig:
    difficulty = rng.choice(["EASY", "MEDIUM", "MEDIUM", "HARD"])
    lo, hi = _DIFFICULTY_USERS[difficulty]
    num_users = rng.randint(lo, hi)
    seed = rng.randint(1, 10_000_000)
    return EnvConfig(
        name=f"env_{idx:03d}_{difficulty.lower()}",
        account_id=f"{rng.randint(10**11, 10**12 - 1)}",
        num_users=num_users,
        num_roles=max(6, num_users // 4),
        num_groups=max(3, num_users // 12),
        num_services=max(4, num_users // 12),
        num_resources=max(15, num_users // 2),
        num_managed_policies=max(15, num_users // 2),
        difficulty=difficulty,
        seed=seed,
    )


def make_env_record(cfg: EnvConfig, inj_seed: int) -> EnvRecord:
    """Generate one fully-built, labelled environment record."""
    env = generate_environment(cfg)
    env, attacks = inject_attacks(env, seed=inj_seed)
    parsed = parse_environment(env, name=cfg.name)
    G = build_graph(parsed)
    _, attack_paths = label_graph(G, attacks)
    bundle = build_hetero_data(G, name=cfg.name)
    return EnvRecord(name=cfg.name, graph=G, bundle=bundle, attacks=attacks,
                     attack_paths=attack_paths, difficulty=cfg.difficulty)


def generate_dataset(num_envs: int = 40, seed: int = 2024) -> List[EnvRecord]:
    """Synthesise a population of ``num_envs`` labelled environments."""
    rng = random.Random(seed)
    records: List[EnvRecord] = []
    for i in range(num_envs):
        cfg = _sample_config(rng, i)
        records.append(make_env_record(cfg, inj_seed=cfg.seed + 7))
    return records


def split_by_environment(records: List[EnvRecord],
                         ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
                         seed: int = 0) -> Dict[str, List[EnvRecord]]:
    """Split a list of environment records into train/val/test by environment."""
    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }
