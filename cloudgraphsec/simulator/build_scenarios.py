"""
build_scenarios.py — generate the three reference scenarios end-to-end.

For each scenario size it:
  1. generates a clean environment,
  2. injects ground-truth privesc attacks,
  3. writes the IAM dump to ``simulator/scenarios/<name>.json`` and a raw copy
     to ``data/raw/``,
  4. builds the graph, applies ground-truth labels and writes the edge-label
     CSV to ``data/labels/<name>_edge_labels.csv``.

Run as a module::

    python -m cloudgraphsec.simulator.build_scenarios
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

from ..core.graph_builder import build_graph_from_dict, graph_stats
from ..core import constants as C
from .attack_injector import inject_attacks
from .env_generator import EnvConfig, generate_environment
from .ground_truth_labeler import attacks_from_env, label_graph, label_summary

# Resolve repository-relative paths from this file's location.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)                     # cloudgraphsec/
SCENARIO_DIR = os.path.join(_HERE, "scenarios")
RAW_DIR = os.path.join(_PKG, "data", "raw")
LABEL_DIR = os.path.join(_PKG, "data", "labels")

SCENARIOS = {
    "aws_small": EnvConfig.small,
    "aws_medium": EnvConfig.medium,
    "aws_enterprise": EnvConfig.enterprise,
}


def build_one(name: str, cfg: EnvConfig) -> Dict:
    env = generate_environment(cfg)
    env, attacks = inject_attacks(env, seed=cfg.seed + 1)

    os.makedirs(SCENARIO_DIR, exist_ok=True)
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(LABEL_DIR, exist_ok=True)

    scenario_path = os.path.join(SCENARIO_DIR, f"{name}.json")
    raw_path = os.path.join(RAW_DIR, f"{name}.json")
    with open(scenario_path, "w", encoding="utf-8") as fh:
        json.dump(env, fh, indent=2)
    with open(raw_path, "w", encoding="utf-8") as fh:
        json.dump(env, fh, indent=2)

    G = build_graph_from_dict(env, name=name)
    edges_df, _ = label_graph(G, attacks)
    label_path = os.path.join(LABEL_DIR, f"{name}_edge_labels.csv")
    edges_df.to_csv(label_path, index=False)

    stats = graph_stats(G)
    summary = label_summary(edges_df)
    return {"name": name, "stats": stats, "labels": summary,
            "num_attacks": len(attacks), "scenario_path": scenario_path}


def build_all() -> List[Dict]:
    results = []
    for name, cfg_factory in SCENARIOS.items():
        results.append(build_one(name, cfg_factory()))
    return results


if __name__ == "__main__":
    for r in build_all():
        print(f"\n=== {r['name']} ===")
        print(f"  attacks injected : {r['num_attacks']}")
        s = r["stats"]
        print(f"  nodes={s['num_nodes']} edges={s['num_edges']}  "
              f"(principals={s['nodes_principal']}, policies={s['nodes_policy']}, "
              f"perms={s['nodes_permission']}, resources={s['nodes_resource']})")
        for et in C.EDGE_TYPES:
            print(f"    {et:14s}: {s['edges_' + et]}")
        lb = r["labels"]
        print(f"  positive edges   : {lb['positive_edges']}/{lb['total_edges']} "
              f"({lb['positive_ratio']*100:.2f}%)")
