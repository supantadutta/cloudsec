"""
evaluation/metrics.py — classification and ranking metrics.

Pure numpy / scikit-learn so it is importable without torch. Covers the metric
suite required by the thesis:

  * Precision / Recall / F1 at a threshold
  * AUROC (primary metric for the imbalanced positive class)
  * Average Precision (AUPRC) — informative under heavy imbalance
  * False Negative Rate (a missed real attack path is a critical failure)
  * Mean Reciprocal Rank at the edge level
  * Path-level MRR (are real attack *paths* ranked first?)
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

GraphEdge = Tuple[str, str, str]


def binary_classification_metrics(y_true: Sequence[int], y_score: Sequence[float],
                                  threshold: float = 0.5) -> Dict[str, float]:
    """Precision/Recall/F1/AUROC/AUPRC/FNR at a decision threshold."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)

    out: Dict[str, float] = {}
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    out["precision"] = float(p)
    out["recall"] = float(r)
    out["f1"] = float(f1)

    # AUROC / AUPRC need both classes present.
    if len(np.unique(y_true)) > 1:
        out["auroc"] = float(roc_auc_score(y_true, y_score))
        out["auprc"] = float(average_precision_score(y_true, y_score))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out["tp"], out["fp"], out["fn"], out["tn"] = int(tp), int(fp), int(fn), int(tn)
    out["fnr"] = float(fn / (fn + tp)) if (fn + tp) else 0.0
    out["fpr"] = float(fp / (fp + tn)) if (fp + tn) else 0.0
    out["support_pos"] = int(tp + fn)
    return out


def mean_reciprocal_rank(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Edge-level MRR: mean of 1/rank over positive edges (rank by score desc)."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.sum() == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(order) + 1)
    pos_ranks = ranks[y_true == 1]
    return float(np.mean(1.0 / pos_ranks))


def path_mrr(edge_keys: List[GraphEdge], scores: Sequence[float],
             attack_paths: Dict[str, List[GraphEdge]]) -> float:
    """Path-level MRR: per attack, reciprocal of the best rank among its edges."""
    if not attack_paths:
        return 0.0
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    rank_of = {edge_keys[idx]: i + 1 for i, idx in enumerate(order)}
    rrs: List[float] = []
    for _, edges in attack_paths.items():
        edge_ranks = [rank_of[e] for e in edges if e in rank_of]
        if edge_ranks:
            rrs.append(1.0 / min(edge_ranks))
    return float(np.mean(rrs)) if rrs else 0.0


def find_best_threshold(y_true: Sequence[int], y_score: Sequence[float],
                        metric: str = "f1") -> Tuple[float, float]:
    """Sweep thresholds and return (best_threshold, best_metric_value)."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    best_t, best_v = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        m = binary_classification_metrics(y_true, y_score, threshold=float(t))
        if m[metric] > best_v:
            best_v, best_t = m[metric], float(t)
    return best_t, best_v


def confusion_at(y_true: Sequence[int], y_score: Sequence[float],
                 threshold: float = 0.5) -> np.ndarray:
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    return confusion_matrix(np.asarray(y_true, dtype=int), y_pred, labels=[0, 1])
