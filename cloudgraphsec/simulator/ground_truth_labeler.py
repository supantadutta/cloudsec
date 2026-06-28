"""
ground_truth_labeler.py — resolve injected attacks to concrete graph edges.

Given a built heterogeneous graph and the list of :class:`Attack` descriptors
produced by ``attack_injector``, this module:

  1. Sets ``label = 1`` on every edge that lies on an injected attack path
     (the risk-bearing edges: ASSUMES_ROLE hops, the HAS_POLICY edge granting
     the privesc capability, the GRANTS edges to privesc permissions, and the
     CAN_ACCESS edge to a sensitive target). All other edges keep ``label = 0``.
  2. Returns a per-edge labels ``DataFrame`` (positives + negatives) used for
     training and a per-attack path-edge mapping used for path-level metrics
     (MRR / false-negative analysis).

Keeping the positive set to the *risk-bearing* edges (rather than every plumbing
edge) gives the edge classifier a crisp, defensible learning signal.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import pandas as pd

from ..core import constants as C
from .attack_injector import Attack


EdgeKey = Tuple[str, str, str]  # (u, v, etype)


def _perm_id(action: str) -> str:
    return f"perm::{action}"


def _attack_edges(G: nx.MultiDiGraph, attack: Attack) -> List[EdgeKey]:
    """Resolve one attack descriptor to the list of graph edges on its path."""
    edges: List[EdgeKey] = []
    chain = attack.role_chain or [attack.source_principal]

    # 1. ASSUMES_ROLE hops along the chain.
    for a, b in zip(chain, chain[1:]):
        if G.has_edge(a, b, key=C.EDGE_ASSUMES_ROLE):
            edges.append((a, b, C.EDGE_ASSUMES_ROLE))

    holder = chain[-1]
    pkey = attack.policy_key

    # 2. HAS_POLICY edge that grants the privesc capability.
    if G.has_edge(holder, pkey, key=C.EDGE_HAS_POLICY):
        edges.append((holder, pkey, C.EDGE_HAS_POLICY))

    # 3. GRANTS edges from the privesc policy to each privesc permission.
    for action in attack.actions:
        pid = _perm_id(action)
        if G.has_edge(pkey, pid, key=C.EDGE_GRANTS):
            edges.append((pkey, pid, C.EDGE_GRANTS))
        # 4. CAN_ACCESS edge to the sensitive target (if any).
        if attack.target_resource and G.has_edge(pid, attack.target_resource,
                                                  key=C.EDGE_CAN_ACCESS):
            edges.append((pid, attack.target_resource, C.EDGE_CAN_ACCESS))
    return edges


def label_graph(G: nx.MultiDiGraph,
                attacks: List[Attack]) -> Tuple[pd.DataFrame, Dict[str, List[EdgeKey]]]:
    """Apply ground-truth labels to ``G`` in place.

    Returns
    -------
    edges_df : DataFrame with columns [u, v, etype, label, attack_id]
    attack_paths : mapping attack_id -> list of (u, v, etype) edges
    """
    # Initialise all labels to 0.
    for u, v, k in G.edges(keys=True):
        G[u][v][k]["label"] = 0

    attack_paths: Dict[str, List[EdgeKey]] = {}
    edge_to_attack: Dict[EdgeKey, str] = {}
    for attack in attacks:
        path_edges = _attack_edges(G, attack)
        attack_paths[attack.attack_id] = path_edges
        for (u, v, et) in path_edges:
            G[u][v][et]["label"] = 1
            edge_to_attack.setdefault((u, v, et), attack.attack_id)

    rows: List[Dict[str, Any]] = []
    for u, v, k, d in G.edges(keys=True, data=True):
        rows.append({
            "u": u, "v": v, "etype": d.get("etype", k),
            "label": int(d.get("label", 0)),
            "attack_id": edge_to_attack.get((u, v, d.get("etype", k))),
        })
    edges_df = pd.DataFrame(rows)
    return edges_df, attack_paths


def attacks_from_env(env: Dict[str, Any]) -> List[Attack]:
    """Reconstruct ``Attack`` objects from a dump's ``InjectedAttacks`` block."""
    raw = env.get("_CloudGraphSec", {}).get("InjectedAttacks", [])
    return [Attack(**a) for a in raw]


def label_summary(edges_df: pd.DataFrame) -> Dict[str, Any]:
    """Quick class-balance summary for logging / sanity checks."""
    n_pos = int(edges_df["label"].sum())
    n_total = len(edges_df)
    return {
        "total_edges": n_total,
        "positive_edges": n_pos,
        "negative_edges": n_total - n_pos,
        "positive_ratio": round(n_pos / n_total, 4) if n_total else 0.0,
    }
