"""
dashboard/graph_viz.py — interactive attack-graph visualisation.

Builds a PyVis network (nodes coloured by kind, edges coloured by GNN risk
score) returned as standalone HTML for embedding in Streamlit, plus a Plotly
fallback. Large graphs are subsampled around the risky edges so the browser
stays responsive.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import networkx as nx

from ..core import constants as C

GraphEdge = Tuple[str, str, str]

_KIND_COLOR = {
    C.NODE_PRINCIPAL: "#3498db",
    C.NODE_POLICY: "#9b59b6",
    C.NODE_PERMISSION: "#e67e22",
    C.NODE_RESOURCE: "#2ecc71",
}
_KIND_SHAPE = {
    C.NODE_PRINCIPAL: "dot",
    C.NODE_POLICY: "square",
    C.NODE_PERMISSION: "triangle",
    C.NODE_RESOURCE: "database",
}


def _risk_edge_color(score: float) -> str:
    if score >= 0.7:
        return "#c0392b"
    if score >= 0.4:
        return "#e67e22"
    if score >= 0.15:
        return "#f1c40f"
    return "#95a5a6"


def _short(node_id: str, G: nx.MultiDiGraph) -> str:
    name = G.nodes[node_id].get("name", node_id)
    return str(name)[:28]


def select_subgraph(G: nx.MultiDiGraph, edge_scores: Dict[GraphEdge, float],
                    highlight_edges: Optional[List[GraphEdge]] = None,
                    max_nodes: int = 220, risk_threshold: float = 0.15
                    ) -> nx.MultiDiGraph:
    """Pick risky edges (+ highlighted path edges) and their nodes."""
    keep_nodes = set()
    keep_edges: List[Tuple] = []
    highlight = set(highlight_edges or [])

    ranked = sorted(edge_scores.items(), key=lambda kv: kv[1], reverse=True)
    for (u, v, et), score in ranked:
        if (u, v, et) in highlight or score >= risk_threshold:
            keep_nodes.add(u)
            keep_nodes.add(v)
            keep_edges.append((u, v, et, score))
        if len(keep_nodes) >= max_nodes:
            break
    for (u, v, et) in highlight:
        keep_nodes.add(u)
        keep_nodes.add(v)

    H = nx.MultiDiGraph()
    for n in keep_nodes:
        H.add_node(n, **G.nodes[n])
    seen = set()
    for (u, v, et, score) in keep_edges:
        if u in keep_nodes and v in keep_nodes and (u, v, et) not in seen:
            H.add_edge(u, v, key=et, etype=et, score=score)
            seen.add((u, v, et))
    return H


def build_pyvis_html(G: nx.MultiDiGraph, edge_scores: Dict[GraphEdge, float],
                     highlight_edges: Optional[List[GraphEdge]] = None,
                     height: str = "650px") -> str:
    """Return standalone HTML for an interactive PyVis attack graph."""
    from pyvis.network import Network

    H = select_subgraph(G, edge_scores, highlight_edges)
    highlight = set(highlight_edges or [])
    net = Network(height=height, width="100%", directed=True,
                  bgcolor="#1e1e1e", font_color="#eaeaea", notebook=False)
    net.barnes_hut(gravity=-8000, spring_length=120)

    for n, d in H.nodes(data=True):
        kind = d.get("kind", C.NODE_PRINCIPAL)
        title = f"{kind}: {d.get('name', n)}"
        if kind == C.NODE_PRINCIPAL:
            title += f"\\ntype={d.get('principal_type')} priv={d.get('privilege_level')}"
        elif kind == C.NODE_RESOURCE:
            title += f"\\nsensitivity={d.get('sensitivity_score')} secrets={d.get('contains_secrets')}"
        net.add_node(n, label=_short(n, H), color=_KIND_COLOR.get(kind, "#bdc3c7"),
                     shape=_KIND_SHAPE.get(kind, "dot"), title=title)

    for u, v, k, d in H.edges(keys=True, data=True):
        et = d.get("etype", k)
        score = d.get("score", 0.0)
        is_hi = (u, v, et) in highlight
        net.add_edge(u, v, color="#ffffff" if is_hi else _risk_edge_color(score),
                     width=4 if is_hi else 1 + 3 * score,
                     title=f"{et} risk={score:.2f}", arrows="to")

    return net.generate_html(notebook=False)


def plotly_degree_distribution(G: nx.MultiDiGraph):
    """Plotly histogram of node degree (EDA fallback that needs no browser JS)."""
    import plotly.graph_objects as go
    degrees = [d for _, d in G.degree()]
    fig = go.Figure(go.Histogram(x=degrees, nbinsx=30,
                                 marker_color="#3498db"))
    fig.update_layout(title="Node degree distribution",
                      xaxis_title="degree", yaxis_title="count",
                      template="plotly_dark", height=300)
    return fig


def kind_legend() -> Dict[str, str]:
    return dict(_KIND_COLOR)
