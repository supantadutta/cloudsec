"""
gnn/data.py — adapter from the NetworkX graph to a PyG ``HeteroData`` object.

Builds, for one environment:
  * ``data[kind].x``                     node feature matrices
  * ``data[(src, etype, dst)].edge_index``  forward relation edges
  * ``data[(src, etype, dst)].edge_label``  binary risk labels per edge
  * reverse relations (``rev_<etype>``)  so message passing is bidirectional

and an ``edge_registry`` mapping each relation to the ordered list of original
``(u, v, key)`` graph edges, so model predictions can be mapped back to concrete
graph edges for risk scoring and GNNExplainer.

torch / torch_geometric are imported lazily inside the functions so the rest of
the package imports without them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import networkx as nx

from ..core import constants as C
from ..core.node_features import FeatureBundle, extract_node_features

Relation = Tuple[str, str, str]
GraphEdge = Tuple[str, str, str]  # (u, v, key/etype)


@dataclass
class HeteroBundle:
    """A built HeteroData graph plus the bookkeeping to map predictions back."""
    data: "object"                              # torch_geometric.data.HeteroData
    edge_registry: Dict[Relation, List[GraphEdge]]
    feature_bundle: FeatureBundle
    name: str = "env"


def relations_with_reverse() -> List[Relation]:
    """Forward relations plus synthetic reverse relations for message passing."""
    rels: List[Relation] = list(C.RELATION_TRIPLES)
    for (s, e, d) in C.RELATION_TRIPLES:
        if s != d:
            rels.append((d, f"rev_{e}", s))
    return rels


def build_hetero_data(G: nx.MultiDiGraph, name: str = "env") -> HeteroBundle:
    """Convert a labelled NetworkX graph into a PyG ``HeteroBundle``."""
    import torch
    from torch_geometric.data import HeteroData

    fb = extract_node_features(G)
    data = HeteroData()

    # Node feature matrices (ensure every kind exists, even if empty).
    for kind in C.NODE_TYPES:
        mat = fb.features[kind]
        if mat.shape[0] == 0:
            data[kind].x = torch.zeros((0, C.NODE_FEATURE_DIM[kind]), dtype=torch.float)
        else:
            data[kind].x = torch.from_numpy(mat).float()
        data[kind].num_nodes = mat.shape[0]

    # Forward edges per relation triple.
    registry: Dict[Relation, List[GraphEdge]] = {}
    for (src_kind, etype, dst_kind) in C.RELATION_TRIPLES:
        src_idx: List[int] = []
        dst_idx: List[int] = []
        labels: List[int] = []
        edges: List[GraphEdge] = []
        for u, v, k, d in G.edges(keys=True, data=True):
            if d.get("etype", k) != etype:
                continue
            su = fb.node_index.get(u)
            sv = fb.node_index.get(v)
            if su is None or sv is None:
                continue
            if su[0] != src_kind or sv[0] != dst_kind:
                continue
            src_idx.append(su[1])
            dst_idx.append(sv[1])
            labels.append(int(d.get("label", 0)))
            edges.append((u, v, etype))

        rel = (src_kind, etype, dst_kind)
        ei = torch.tensor([src_idx, dst_idx], dtype=torch.long) if src_idx \
            else torch.zeros((2, 0), dtype=torch.long)
        data[rel].edge_index = ei
        data[rel].edge_label = torch.tensor(labels, dtype=torch.float)
        registry[rel] = edges

        # Reverse relation (unlabelled) for bidirectional message passing.
        if src_kind != dst_kind:
            rev = (dst_kind, f"rev_{etype}", src_kind)
            data[rev].edge_index = torch.stack([ei[1], ei[0]]) if src_idx \
                else torch.zeros((2, 0), dtype=torch.long)

    return HeteroBundle(data=data, edge_registry=registry, feature_bundle=fb, name=name)


def supervised_relations() -> List[Relation]:
    """The forward relations on which the edge classifier is trained/scored."""
    return list(C.RELATION_TRIPLES)
