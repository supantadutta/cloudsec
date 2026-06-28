"""
evaluation/baseline_traversal.py — non-GNN baselines for comparison.

Two baselines that the GNN is measured against:

  * :class:`RuleBaseline` — a BFS/DFS rule engine in the spirit of PMapper /
    Steampipe graph rules. It scores an edge 1.0 if it matches a hardcoded
    privilege-escalation rule (the :mod:`core.edge_classifier` logic) and
    enumerates privesc paths by breadth-first identity reachability. High
    recall, low precision (it cannot tell a real chain from a near-miss).

  * :class:`RandomForestBaseline` — a Random Forest trained on hand-crafted
    per-edge features (endpoint node features + structural signals). It learns,
    but without message passing / graph context, so it is the "ML-but-not-GNN"
    control that isolates the contribution of the GNN architecture.

Both expose ``predict_edges(G) -> {(u,v,etype): score}`` so the comparison
harness can treat them uniformly alongside the GNN.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import networkx as nx
from sklearn.ensemble import RandomForestClassifier

from ..core import constants as C
from ..core import edge_classifier as EC
from ..core.node_features import extract_node_features

GraphEdge = Tuple[str, str, str]
_MAX_NODE_DIM = max(C.NODE_FEATURE_DIM.values())


# --------------------------------------------------------------------------- #
# Rule baseline (BFS + hardcoded privesc rules)
# --------------------------------------------------------------------------- #
class RuleBaseline:
    """Hardcoded-rule edge scorer + BFS privesc path enumerator."""

    name = "BFS+Rules"

    def predict_edges(self, G: nx.MultiDiGraph) -> Dict[GraphEdge, float]:
        preds = EC.rule_predictions(G)   # {(u,v,etype): 0/1}
        return preds

    def enumerate_paths(self, G: nx.MultiDiGraph) -> List[List[GraphEdge]]:
        """BFS from each principal over assume/member edges to a privesc grant."""
        paths: List[List[GraphEdge]] = []
        principals = [n for n, d in G.nodes(data=True)
                      if d.get("kind") == C.NODE_PRINCIPAL]
        for src in principals:
            visited = {src}
            frontier: List[Tuple[str, List[GraphEdge]]] = [(src, [])]
            while frontier:
                cur, path = frontier.pop(0)
                # Does ``cur`` hold a privesc grant? (rule hit on a GRANTS edge)
                for _, pol, k, d in G.out_edges(cur, keys=True, data=True):
                    if d.get("etype", k) != C.EDGE_HAS_POLICY:
                        continue
                    for _, perm, k2, d2 in G.out_edges(pol, keys=True, data=True):
                        if d2.get("etype", k2) != C.EDGE_GRANTS:
                            continue
                        if G.nodes[perm].get("action") in C.PRIVESC_PATTERN_ACTIONS:
                            paths.append(path + [(cur, pol, C.EDGE_HAS_POLICY),
                                                 (pol, perm, C.EDGE_GRANTS)])
                # Expand identity edges.
                for _, v, k, d in G.out_edges(cur, keys=True, data=True):
                    et = d.get("etype", k)
                    if et in (C.EDGE_ASSUMES_ROLE, C.EDGE_MEMBER_OF) and v not in visited:
                        visited.add(v)
                        frontier.append((v, path + [(cur, v, et)]))
        return paths


# --------------------------------------------------------------------------- #
# Hand-crafted edge featurisation (shared by the RF baseline)
# --------------------------------------------------------------------------- #
def _pad(vec: np.ndarray, dim: int = _MAX_NODE_DIM) -> np.ndarray:
    out = np.zeros(dim, dtype=np.float32)
    out[: len(vec)] = vec
    return out


def edge_feature_vector(G: nx.MultiDiGraph, fb, u: str, v: str, etype: str,
                        data: Dict) -> np.ndarray:
    """[etype 1-hot | src-kind 1-hot | dst-kind 1-hot | src feats | dst feats |
    condition | src out-deg | dst in-deg]."""
    et_oh = [1.0 if etype == e else 0.0 for e in C.EDGE_TYPES]
    su = fb.node_index.get(u)
    sv = fb.node_index.get(v)
    src_kind = su[0] if su else "principal"
    dst_kind = sv[0] if sv else "resource"
    sk_oh = [1.0 if src_kind == k else 0.0 for k in C.NODE_TYPES]
    dk_oh = [1.0 if dst_kind == k else 0.0 for k in C.NODE_TYPES]
    src_feat = _pad(fb.features[src_kind][su[1]]) if su else np.zeros(_MAX_NODE_DIM)
    dst_feat = _pad(fb.features[dst_kind][sv[1]]) if sv else np.zeros(_MAX_NODE_DIM)
    structural = [
        float(data.get("condition_constrained", False)),
        float(G.out_degree(u)) / 50.0,
        float(G.in_degree(v)) / 50.0,
    ]
    return np.concatenate([et_oh, sk_oh, dk_oh, src_feat, dst_feat, structural])


def graph_edge_matrix(G: nx.MultiDiGraph) -> Tuple[np.ndarray, np.ndarray, List[GraphEdge]]:
    """Return (X, y, edge_keys) of hand-crafted features for every edge."""
    fb = extract_node_features(G)
    X, y, keys = [], [], []
    for u, v, k, d in G.edges(keys=True, data=True):
        et = d.get("etype", k)
        X.append(edge_feature_vector(G, fb, u, v, et, d))
        y.append(int(d.get("label", 0)))
        keys.append((u, v, et))
    return (np.array(X, dtype=np.float32) if X else np.zeros((0, 1)),
            np.array(y, dtype=int), keys)


# --------------------------------------------------------------------------- #
# Random Forest baseline
# --------------------------------------------------------------------------- #
class RandomForestBaseline:
    """Random Forest on hand-crafted per-edge features (no message passing)."""

    name = "RandomForest"

    def __init__(self, n_estimators: int = 200, max_depth: int = 12,
                 seed: int = 0):
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            class_weight="balanced", random_state=seed, n_jobs=-1)
        self.fitted = False

    def fit(self, graphs: List[nx.MultiDiGraph]) -> "RandomForestBaseline":
        Xs, ys = [], []
        for G in graphs:
            X, y, _ = graph_edge_matrix(G)
            if len(X):
                Xs.append(X)
                ys.append(y)
        X = np.concatenate(Xs)
        y = np.concatenate(ys)
        self.clf.fit(X, y)
        self.fitted = True
        return self

    def predict_edges(self, G: nx.MultiDiGraph) -> Dict[GraphEdge, float]:
        X, _, keys = graph_edge_matrix(G)
        if not self.fitted or len(X) == 0:
            return {k: 0.0 for k in keys}
        proba = self.clf.predict_proba(X)
        # Probability of the positive class (handle single-class edge cases).
        pos_idx = list(self.clf.classes_).index(1) if 1 in self.clf.classes_ else None
        scores = proba[:, pos_idx] if pos_idx is not None else np.zeros(len(X))
        return {k: float(s) for k, s in zip(keys, scores)}
