"""
edge_classifier.py — rule-based edge categorisation.

Assigns every edge one of three categories:

    benign | lateral_move | privilege_escalation

This is the *heuristic* classifier. It serves three purposes:
  1. It annotates the graph with human-readable edge categories used by the
     dashboard and explanation views.
  2. It maps to the binary risk label (benign -> 0, otherwise -> 1) that is the
     rule-based equivalent of the GNN's edge score.
  3. It is the per-edge component of the BFS rule baseline in
     :mod:`cloudgraphsec.evaluation.baseline_traversal`.

The rules encode well-known IAM privilege-escalation signals (PassRole, policy
attachment, login-profile creation, secret access, cross-account assume-role)
and are deliberately transparent so they can be defended in a viva as the
"traditional rule-based tool" comparison point.
"""
from __future__ import annotations

from typing import Dict, Tuple

import networkx as nx

from . import constants as C

# Edge categories.
CLASS_BENIGN = "benign"
CLASS_LATERAL = "lateral_move"
CLASS_PRIVESC = "privilege_escalation"

EDGE_CLASSES = [CLASS_BENIGN, CLASS_LATERAL, CLASS_PRIVESC]


def _permission_action(G: nx.MultiDiGraph, node: str) -> str:
    return G.nodes[node].get("action", "")


def classify_edge(G: nx.MultiDiGraph, u: str, v: str, etype: str,
                  data: Dict) -> str:
    """Return the rule-based category for a single edge."""
    if etype == C.EDGE_ASSUMES_ROLE:
        # Assuming a role is lateral movement; untrusted / cross-account is worse.
        trusted = data.get("trusted", True)
        return CLASS_LATERAL if trusted else CLASS_PRIVESC

    if etype == C.EDGE_GRANTS:
        action = _permission_action(G, v)
        if action in C.PRIVESC_PATTERN_ACTIONS:
            return CLASS_PRIVESC
        return CLASS_BENIGN

    if etype == C.EDGE_HAS_POLICY:
        if G.nodes[v].get("grants_privesc_action"):
            return CLASS_PRIVESC
        return CLASS_BENIGN

    if etype == C.EDGE_CAN_ACCESS:
        # Access to a sensitive / secret resource through a privesc-capable
        # permission is escalation; otherwise benign data access.
        action = _permission_action(G, u)
        res = G.nodes[v]
        sensitive = res.get("contains_secrets") or res.get("sensitivity_score", 0) > 0.8
        if action in C.PRIVESC_PATTERN_ACTIONS and sensitive:
            return CLASS_PRIVESC
        if sensitive and G.nodes[u].get("is_admin_action"):
            return CLASS_LATERAL
        return CLASS_BENIGN

    if etype == C.EDGE_DELEGATES_TO:
        return CLASS_LATERAL

    return CLASS_BENIGN


def to_binary(edge_class: str) -> int:
    """Map a category to the binary risk label (benign=0, risk=1)."""
    return 0 if edge_class == CLASS_BENIGN else 1


def classify_graph(G: nx.MultiDiGraph) -> Dict[str, int]:
    """Annotate every edge with ``rule_class`` and ``rule_label`` in place.

    Returns a small distribution summary over the three categories.
    """
    counts = {c: 0 for c in EDGE_CLASSES}
    for u, v, k, d in G.edges(keys=True, data=True):
        etype = d.get("etype", k)
        cls = classify_edge(G, u, v, etype, d)
        d["rule_class"] = cls
        d["rule_label"] = to_binary(cls)
        counts[cls] += 1
    return counts


def rule_predictions(G: nx.MultiDiGraph) -> Dict[Tuple[str, str, str], float]:
    """Return {(u, v, etype): score in {0.0, 1.0}} for the rule baseline."""
    classify_graph(G)
    preds: Dict[Tuple[str, str, str], float] = {}
    for u, v, k, d in G.edges(keys=True, data=True):
        etype = d.get("etype", k)
        preds[(u, v, etype)] = float(d.get("rule_label", 0))
    return preds
