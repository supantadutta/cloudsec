"""
evaluation/comparison_report.py — GNN vs baselines comparison harness.

Trains/evaluates the three approaches on the *same* environment split and
produces the artefacts the thesis evaluation chapter needs:

  * a metrics table (Precision / Recall / F1 / AUROC / AUPRC / MRR / FNR) for
    BFS+Rules, RandomForest and the CloudGraphSec GNN
  * per-model ROC data (y_true, y_score) for plotting ROC curves
  * a feature-ablation study (zero each node-feature group, measure AUROC drop)
  * a scalability table (graph size vs GNN inference time)

Returns plain dicts / arrays so notebooks own the matplotlib rendering.

Run as a module::

    python -m cloudgraphsec.evaluation.comparison_report --num-envs 30
"""
from __future__ import annotations

import argparse
import time
from typing import Dict, List, Tuple

import numpy as np
import networkx as nx

from ..core import constants as C
from .baseline_traversal import RandomForestBaseline, RuleBaseline
from .metrics import (
    binary_classification_metrics,
    find_best_threshold,
    mean_reciprocal_rank,
    path_mrr,
)

GraphEdge = Tuple[str, str, str]


# --------------------------------------------------------------------------- #
# Prediction collection
# --------------------------------------------------------------------------- #
def _collect_baseline(baseline, records) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Gather (y_true, y_score) and path-MRR inputs for a predict_edges model."""
    ys, ss, keys_all, paths_all = [], [], [], {}
    offset = 0
    for rec in records:
        G = rec.graph
        preds = baseline.predict_edges(G)
        keys = [(u, v, d.get("etype", k)) for u, v, k, d in G.edges(keys=True, data=True)]
        labels = [int(d.get("label", 0)) for _, _, _, d in G.edges(keys=True, data=True)]
        scores = [preds.get(kk, 0.0) for kk in keys]
        ys.extend(labels)
        ss.extend(scores)
        # Re-key attack paths into the global edge index space for path_mrr.
        for aid, edges in rec.attack_paths.items():
            paths_all[f"{rec.name}:{aid}"] = [(e[0], e[1], e[2]) for e in edges]
        keys_all.extend([(rec.name, kk) for kk in keys])
        offset += len(keys)
    return np.array(ys), np.array(ss), {"keys": keys_all, "paths": paths_all}


def _path_mrr_global(keys_meta, scores, paths) -> float:
    """Path MRR computed per environment then averaged (keys are namespaced)."""
    by_env: Dict[str, Dict] = {}
    for i, (env, ek) in enumerate(keys_meta):
        by_env.setdefault(env, {"keys": [], "scores": []})
        by_env[env]["keys"].append(ek)
        by_env[env]["scores"].append(scores[i])
    rrs = []
    for env, blob in by_env.items():
        env_paths = {aid: edges for aid, edges in paths.items() if aid.startswith(env + ":")}
        if env_paths:
            rrs.append(path_mrr(blob["keys"], blob["scores"], env_paths))
    return float(np.mean(rrs)) if rrs else 0.0


def _gnn_predictions(model, records, device="cpu"):
    from ..gnn.train import predict_env
    ys, ss, keys_meta, paths = [], [], [], {}
    for rec in records:
        y, s, keys = predict_env(model, rec, device)
        ys.append(y)
        ss.append(s)
        keys_meta.extend([(rec.name, kk) for kk in keys])
        for aid, edges in rec.attack_paths.items():
            paths[f"{rec.name}:{aid}"] = [(e[0], e[1], e[2]) for e in edges]
    return (np.concatenate(ys), np.concatenate(ss),
            {"keys": keys_meta, "paths": paths})


def _summarise(y, s, meta, best_threshold: bool = True) -> Dict[str, float]:
    thr, _ = find_best_threshold(y, s, "f1") if best_threshold else (0.5, 0)
    m = binary_classification_metrics(y, s, threshold=thr)
    m["threshold"] = thr
    m["mrr_edge"] = mean_reciprocal_rank(y, s)
    m["mrr_path"] = _path_mrr_global(meta["keys"], s, meta["paths"])
    return m


# --------------------------------------------------------------------------- #
# Ablation (feature-group occlusion on the trained GNN)
# --------------------------------------------------------------------------- #
def _ablation(model, records, base_auroc: float, device="cpu") -> List[Dict]:
    import torch
    from ..gnn.train import predict_env
    out = []
    for kind in C.NODE_TYPES:
        ys, ss = [], []
        for rec in records:
            data = rec.bundle.data
            saved = data[kind].x.clone()
            data[kind].x = torch.zeros_like(saved)   # occlude this feature group
            y, s, _ = predict_env(model, rec, device)
            data[kind].x = saved
            ys.append(y)
            ss.append(s)
        y = np.concatenate(ys)
        s = np.concatenate(ss)
        m = binary_classification_metrics(y, s)
        out.append({"ablated_feature": kind,
                    "auroc": m["auroc"],
                    "auroc_drop": round(base_auroc - m["auroc"], 4)})
    out.sort(key=lambda r: r["auroc_drop"], reverse=True)
    return out


# --------------------------------------------------------------------------- #
# Scalability
# --------------------------------------------------------------------------- #
def _scalability(model, records, device="cpu", repeats: int = 3) -> List[Dict]:
    import torch
    rows = []
    for rec in records:
        data = rec.bundle.data.to(device)
        with torch.no_grad():
            for _ in range(2):                       # warm-up
                model(data)
            t0 = time.perf_counter()
            for _ in range(repeats):
                model(data)
            elapsed = (time.perf_counter() - t0) / repeats
        rows.append({"name": rec.name,
                     "num_nodes": rec.graph.number_of_nodes(),
                     "num_edges": rec.graph.number_of_edges(),
                     "inference_ms": round(elapsed * 1000, 2)})
    rows.sort(key=lambda r: r["num_nodes"])
    return rows


# --------------------------------------------------------------------------- #
# Top-level
# --------------------------------------------------------------------------- #
def run_comparison(num_envs: int = 30, seed: int = 2024, epochs: int = 60,
                   device: str = "cpu", verbose: bool = True) -> Dict:
    from ..gnn.dataset import generate_dataset, split_by_environment
    from ..gnn.train import TrainConfig, train_on_split

    records = generate_dataset(num_envs=num_envs, seed=seed)
    splits = split_by_environment(records, seed=seed)
    test = splits["test"]
    if verbose:
        print(f"train={len(splits['train'])} val={len(splits['val'])} test={len(test)} envs")

    # 1. GNN
    cfg = TrainConfig(num_envs=num_envs, epochs=epochs, seed=seed, device=device)
    model, history, _ = train_on_split(splits, cfg, verbose=verbose)
    gy, gs, gmeta = _gnn_predictions(model, test, device)
    gnn_metrics = _summarise(gy, gs, gmeta)

    # 2. Rule baseline
    rule = RuleBaseline()
    ry, rs, rmeta = _collect_baseline(rule, test)
    rule_metrics = _summarise(ry, rs, rmeta, best_threshold=False)

    # 3. Random Forest
    rf = RandomForestBaseline(seed=seed).fit([r.graph for r in splits["train"]])
    fy, fs, fmeta = _collect_baseline(rf, test)
    rf_metrics = _summarise(fy, fs, fmeta)

    results = {
        "metrics": {
            "BFS+Rules": rule_metrics,
            "RandomForest": rf_metrics,
            "CloudGraphSec-GNN": gnn_metrics,
        },
        "roc_data": {
            "BFS+Rules": {"y_true": ry.tolist(), "y_score": rs.tolist()},
            "RandomForest": {"y_true": fy.tolist(), "y_score": fs.tolist()},
            "CloudGraphSec-GNN": {"y_true": gy.tolist(), "y_score": gs.tolist()},
        },
        "ablation": _ablation(model, test, gnn_metrics["auroc"], device),
        "scalability": _scalability(model, test, device),
        "history": history.__dict__,
    }
    if verbose:
        print(format_table(results["metrics"]))
    return results


def format_table(metrics: Dict[str, Dict]) -> str:
    cols = ["precision", "recall", "f1", "auroc", "auprc", "mrr_path", "fnr"]
    header = f"\n{'Model':<20} " + " ".join(f"{c:>8}" for c in cols)
    lines = [header, "-" * len(header)]
    for name, m in metrics.items():
        vals = " ".join(f"{m.get(c, float('nan')):>8.3f}" for c in cols)
        lines.append(f"{name:<20} {vals}")
    return "\n".join(lines)


def _parse_args():
    ap = argparse.ArgumentParser(description="GNN vs baselines comparison")
    ap.add_argument("--num-envs", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2024)
    return ap.parse_args()


if __name__ == "__main__":
    a = _parse_args()
    run_comparison(num_envs=a.num_envs, epochs=a.epochs, seed=a.seed)
