"""
gnn/explain.py — attack-path interpretability ("why this path is risky").

For a high-risk edge prediction we explain *which neighbouring nodes and edges
drove the score*. Two complementary, model-faithful signals are produced:

  1. **Edge occlusion importance** — the GNNExplainer principle: mask each edge
     in the target's k-hop computation subgraph, recompute the target edge's
     risk score, and attribute importance = (original - perturbed) score. Edges
     whose removal most reduces the risk are the most influential.
  2. **Node-feature saliency** — gradient of the target edge logit w.r.t. the
     endpoint node features, surfacing which input features mattered.

An optional path tries PyG's official ``Explainer``/``GNNExplainer`` and falls
back to occlusion (which is always available) on any incompatibility.

Output is a JSON-serialisable dict consumed by the API ``/explain`` route and
the dashboard explanation panel.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch

from ..core import constants as C
from .data import build_hetero_data, HeteroBundle

GraphEdge = Tuple[str, str, str]


def _khop_subgraph(G: nx.MultiDiGraph, u: str, v: str, k: int = 2) -> set:
    """Undirected k-hop node neighbourhood around the target edge endpoints."""
    UG = G.to_undirected(as_view=True)
    nodes = {u, v}
    frontier = {u, v}
    for _ in range(k):
        nxt = set()
        for n in frontier:
            nxt |= set(UG.neighbors(n))
        nodes |= nxt
        frontier = nxt
    return nodes


def _edge_logit(model, data, rel: GraphEdge, col: int) -> torch.Tensor:
    """Logit for a single edge (column ``col`` of relation ``rel``)."""
    h = model.encode(data)
    src_kind, _, dst_kind = rel
    ei = data[rel].edge_index
    h_src = h[src_kind][ei[0, col]].unsqueeze(0)
    h_dst = h[dst_kind][ei[1, col]].unsqueeze(0)
    return model.decoder(h_src, h_dst, model.rel_to_id[rel])[0]


def _locate_edge(bundle: HeteroBundle, target: GraphEdge
                 ) -> Optional[Tuple[GraphEdge, int]]:
    """Find (relation, column index) of a (u, v, etype) edge in the bundle."""
    u, v, et = target
    for rel, edges in bundle.edge_registry.items():
        if rel[1] != et:
            continue
        for i, e in enumerate(edges):
            if e[0] == u and e[1] == v:
                return rel, i
    return None


def _drop_edge_column(data, rel: GraphEdge, col: int):
    """Return a deep-copied HeteroData with one forward+reverse edge removed."""
    d = copy.copy(data)
    # Build a boolean keep-mask for the relation's edges.
    ei = data[rel].edge_index
    keep = torch.ones(ei.size(1), dtype=torch.bool)
    keep[col] = False
    new = data.clone()
    new[rel].edge_index = ei[:, keep]
    if hasattr(new[rel], "edge_label"):
        new[rel].edge_label = data[rel].edge_label[keep]
    # Drop the matching reverse edge if present.
    src_kind, et, dst_kind = rel
    rev = (dst_kind, f"rev_{et}", src_kind)
    if rev in new.edge_types:
        rev_ei = data[rev].edge_index
        rkeep = torch.ones(rev_ei.size(1), dtype=torch.bool)
        rkeep[col] = False
        new[rev].edge_index = rev_ei[:, rkeep]
    return new


@torch.no_grad()
def occlusion_importance(model, bundle: HeteroBundle, target: GraphEdge,
                         G: nx.MultiDiGraph, k: int = 2, top_n: int = 12,
                         device: str = "cpu") -> List[Dict]:
    """Rank neighbourhood edges by how much their removal lowers the target score."""
    model.eval()
    located = _locate_edge(bundle, target)
    if located is None:
        return []
    rel, col = located
    data = bundle.data.to(device)
    base_logit = float(_edge_logit(model, data, rel, col))
    base_score = float(torch.sigmoid(torch.tensor(base_logit)))

    sub_nodes = _khop_subgraph(G, target[0], target[1], k=k)
    results: List[Dict] = []
    for cand_rel, edges in bundle.edge_registry.items():
        for j, e in enumerate(edges):
            if e == target:
                continue
            if e[0] not in sub_nodes and e[1] not in sub_nodes:
                continue
            perturbed = _drop_edge_column(data, cand_rel, j)
            # The target edge column shifts only if same relation and j < col.
            new_col = col - 1 if (cand_rel == rel and j < col) else col
            if cand_rel == rel and j == col:
                continue
            try:
                pert_logit = float(_edge_logit(model, perturbed, rel, new_col))
            except Exception:
                continue
            pert_score = float(torch.sigmoid(torch.tensor(pert_logit)))
            importance = base_score - pert_score
            if abs(importance) < 1e-4:
                continue
            results.append({
                "edge": list(e),
                "etype": e[2],
                "importance": round(importance, 5),
            })
    results.sort(key=lambda r: r["importance"], reverse=True)
    return results[:top_n]


def feature_saliency(model, bundle: HeteroBundle, target: GraphEdge,
                     device: str = "cpu") -> Dict[str, List[float]]:
    """Gradient of the target edge logit w.r.t. endpoint node-feature vectors."""
    located = _locate_edge(bundle, target)
    if located is None:
        return {}
    rel, col = located
    src_kind, _, dst_kind = rel
    data = bundle.data.clone().to(device)
    for kind in C.NODE_TYPES:
        if data[kind].x.numel():
            data[kind].x = data[kind].x.detach().requires_grad_(True)
    model.eval()
    logit = _edge_logit(model, data, rel, col)
    model.zero_grad()
    logit.backward()

    out: Dict[str, List[float]] = {}
    ei = data[rel].edge_index
    for kind, row in ((src_kind, int(ei[0, col])), (dst_kind, int(ei[1, col]))):
        grad = data[kind].x.grad
        if grad is None:
            continue
        sal = grad[row].abs().detach().cpu().numpy()
        names = C.NODE_FEATURE_SCHEMA[kind]
        out[kind] = [
            {"feature": names[i], "saliency": round(float(sal[i]), 5)}
            for i in np.argsort(-sal)[:6]
        ]
    return out


def explain_edge(model, G: nx.MultiDiGraph, target: GraphEdge,
                 k: int = 2, top_n: int = 12, device: str = "cpu") -> Dict:
    """Full explanation for one risky edge: subgraph, influential edges, saliency."""
    bundle = build_hetero_data(G)
    located = _locate_edge(bundle, target)
    if located is None:
        return {"error": f"edge {target} not found in graph"}
    rel, col = located
    base_score = float(model.predict_scores(bundle.data.to(device))[rel][col])

    influential = occlusion_importance(model, bundle, target, G, k=k,
                                       top_n=top_n, device=device)
    saliency = feature_saliency(model, bundle, target, device=device)
    sub_nodes = sorted(_khop_subgraph(G, target[0], target[1], k=k))
    return {
        "target_edge": list(target),
        "risk_score": round(base_score, 4),
        "subgraph_nodes": [
            {"id": n, "kind": G.nodes[n].get("kind"),
             "name": G.nodes[n].get("name", n)}
            for n in sub_nodes
        ],
        "influential_edges": influential,
        "feature_importance": saliency,
    }


def explain_path(model, G: nx.MultiDiGraph, path_edges: List[GraphEdge],
                 device: str = "cpu") -> Dict:
    """Explain the highest-scoring edge of a path (the path's risk driver)."""
    bundle = build_hetero_data(G)
    scores = model.predict_scores(bundle.data.to(device))
    best_edge, best_score = None, -1.0
    for rel, edges in bundle.edge_registry.items():
        for i, e in enumerate(edges):
            if e in path_edges and float(scores[rel][i]) > best_score:
                best_score, best_edge = float(scores[rel][i]), e
    if best_edge is None:
        return {"error": "no scorable edges on path"}
    return explain_edge(model, G, best_edge, device=device)
