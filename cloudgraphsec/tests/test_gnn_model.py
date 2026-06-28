"""Tests for the GNN data adapter, model, a training step, and the risk engine.

torch / torch_geometric are optional; these tests skip cleanly if unavailable.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from cloudgraphsec.core import constants as C
from cloudgraphsec.gnn.data import build_hetero_data
from cloudgraphsec.gnn.model import build_model
from cloudgraphsec.gnn.risk_scorer import run_scan, score_edges_with_gnn


def test_hetero_data_build(labelled_graph):
    G = labelled_graph[0]
    bundle = build_hetero_data(G)
    data = bundle.data
    for kind in C.NODE_TYPES:
        assert data[kind].x.shape[1] == C.NODE_FEATURE_DIM[kind]
    for rel in C.RELATION_TRIPLES:
        assert rel in data.edge_types
        # registry length matches edge_index columns
        assert len(bundle.edge_registry[rel]) == data[rel].edge_index.shape[1]


def test_model_forward_shapes(labelled_graph):
    G = labelled_graph[0]
    bundle = build_hetero_data(G)
    model = build_model(hidden_dim=32, heads=2, num_layers=2)
    out = model(bundle.data)
    for rel, logits in out.items():
        assert logits.shape[0] == bundle.data[rel].edge_index.shape[1]


def test_training_step_reduces_loss(labelled_graph):
    import torch.nn.functional as F
    G = labelled_graph[0]
    bundle = build_hetero_data(G)
    model = build_model(hidden_dim=32, heads=2, num_layers=2)
    with torch.no_grad():
        model(bundle.data)  # materialise lazy params
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    def loss_fn():
        out = model(bundle.data)
        logits = torch.cat([v for v in out.values() if v.numel()])
        labels = torch.cat([bundle.data[r].edge_label for r in out if out[r].numel()])
        return F.binary_cross_entropy_with_logits(logits, labels)

    first = float(loss_fn())
    for _ in range(15):
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()
    assert float(loss_fn()) < first


def test_predict_scores_in_range(labelled_graph):
    G = labelled_graph[0]
    bundle = build_hetero_data(G)
    model = build_model(hidden_dim=32, heads=2, num_layers=2)
    scores = model.predict_scores(bundle.data)
    for rel, s in scores.items():
        if s.numel():
            assert float(s.min()) >= 0.0 and float(s.max()) <= 1.0


def test_score_edges_fallback_without_model(labelled_graph):
    """No model -> rule-label fallback scores every edge."""
    G = labelled_graph[0]
    scores = score_edges_with_gnn(G, model=None)
    assert len(scores) == G.number_of_edges()
    assert all(0.0 <= v <= 1.0 for v in scores.values())


def test_run_scan_schema(labelled_graph):
    G = labelled_graph[0]
    result = run_scan(G, model=None, environment="t")
    for key in ("scan_id", "environment", "total_paths_discovered",
                "high_risk_paths", "top_10_paths", "all_paths"):
        assert key in result
    for p in result["top_10_paths"]:
        assert p["mitre_mapping"].startswith("T")
        assert 0.0 <= p["risk_score"] <= 1.0
        assert p["remediation"]


@pytest.mark.slow
def test_checkpoint_loads_if_present():
    import os
    from cloudgraphsec.gnn.train import DEFAULT_CKPT, load_model
    if not os.path.exists(DEFAULT_CKPT):
        pytest.skip("no checkpoint committed")
    model = load_model(DEFAULT_CKPT)
    assert model is not None
