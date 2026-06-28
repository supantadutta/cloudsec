"""
node_features.py — feature engineering for GNN input.

Turns the attribute dictionaries on the heterogeneous NetworkX graph into dense
numeric feature matrices, one per node kind, following the fixed schemas in
:mod:`cloudgraphsec.core.constants`. Output is plain ``numpy`` so this module
has no torch dependency; the PyG adapter (``gnn/data.py``) wraps these matrices
into a ``HeteroData`` object.

The function also returns the node-id ordering per kind and a global
``node_index`` mapping (node_id -> (kind, local_row)) so edges can be remapped
into per-relation ``edge_index`` tensors without ambiguity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import networkx as nx

from . import constants as C


def _norm(value: float, cap: float) -> float:
    return float(min(max(value, 0.0) / cap, 1.0)) if cap else 0.0


def _principal_vector(d: Dict) -> List[float]:
    return [
        float(bool(d.get("is_human"))),
        float(bool(d.get("is_service"))),
        float(bool(d.get("mfa_enabled"))),
        _norm(d.get("access_key_age_days", 0), C.ACCESS_KEY_AGE_CAP),
        _norm(d.get("last_used_days", 0), C.LAST_USED_CAP),
        _norm(d.get("policy_count", 0), C.POLICY_COUNT_CAP),
        float(bool(d.get("cross_account"))),
        float(d.get("privilege_level", 0.0)),
    ]


def _permission_vector(d: Dict) -> List[float]:
    return [
        float(bool(d.get("is_admin_action"))),
        float(bool(d.get("is_data_plane"))),
        float(bool(d.get("is_control_plane"))),
        float(bool(d.get("resource_wildcard"))),
        float(bool(d.get("condition_constrained"))),
        float(bool(d.get("known_privesc_action"))),
    ]


def _resource_vector(d: Dict) -> List[float]:
    vec = [
        float(d.get("sensitivity_score", 0.0)),
        float(bool(d.get("is_publicly_accessible"))),
        float(bool(d.get("contains_secrets"))),
    ]
    region = d.get("region", "global")
    vec.extend(1.0 if region == r else 0.0 for r in C.AWS_REGIONS)
    rtype = d.get("resource_type", "s3")
    vec.extend(1.0 if rtype == t else 0.0 for t in C.RESOURCE_TYPES)
    return vec


def _policy_vector(d: Dict) -> List[float]:
    return [
        float(bool(d.get("is_aws_managed"))),
        _norm(d.get("statement_count", 0), C.STATEMENT_COUNT_CAP),
        float(bool(d.get("grants_wildcard_resource"))),
        float(bool(d.get("grants_privesc_action"))),
    ]


_VECTORISERS = {
    C.NODE_PRINCIPAL: _principal_vector,
    C.NODE_PERMISSION: _permission_vector,
    C.NODE_RESOURCE: _resource_vector,
    C.NODE_POLICY: _policy_vector,
}


@dataclass
class FeatureBundle:
    """Container for extracted per-kind features and id bookkeeping."""
    features: Dict[str, np.ndarray]                 # kind -> [N_kind, F_kind]
    node_ids: Dict[str, List[str]]                  # kind -> ordered node ids
    node_index: Dict[str, Tuple[str, int]] = field(default_factory=dict)

    def dim(self, kind: str) -> int:
        return self.features[kind].shape[1] if kind in self.features else 0


def extract_node_features(G: nx.MultiDiGraph) -> FeatureBundle:
    """Extract dense feature matrices for every node kind in ``G``."""
    by_kind: Dict[str, List[str]] = {k: [] for k in C.NODE_TYPES}
    for n, d in G.nodes(data=True):
        kind = d.get("kind")
        if kind in by_kind:
            by_kind[kind].append(n)

    features: Dict[str, np.ndarray] = {}
    node_index: Dict[str, Tuple[str, int]] = {}
    for kind, ids in by_kind.items():
        vectoriser = _VECTORISERS[kind]
        dim = C.NODE_FEATURE_DIM[kind]
        mat = np.zeros((len(ids), dim), dtype=np.float32)
        for i, nid in enumerate(ids):
            mat[i] = vectoriser(G.nodes[nid])
            node_index[nid] = (kind, i)
        features[kind] = mat

    return FeatureBundle(features=features, node_ids=by_kind, node_index=node_index)
