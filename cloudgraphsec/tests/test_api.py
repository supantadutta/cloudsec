"""Tests for the FastAPI service (TestClient drives the full lifespan)."""
from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from cloudgraphsec.api.server import app
from cloudgraphsec.simulator.env_generator import EnvConfig, generate_environment
from cloudgraphsec.simulator.attack_injector import inject_attacks


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def small_iam():
    env = generate_environment(EnvConfig(name="api", num_users=25, num_roles=8,
                                         num_resources=15, difficulty="MEDIUM",
                                         seed=5))
    env, _ = inject_attacks(env, seed=5)
    return env


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "model_name" in body


def test_scenarios_listed(client):
    r = client.get("/scenarios")
    assert r.status_code == 200
    assert isinstance(r.json()["scenarios"], list)


def test_scan_explain_report_flow(client, small_iam):
    r = client.post("/scan", json={"iam_json": small_iam, "environment": "api",
                                    "high_risk_threshold": 0.7})
    assert r.status_code == 200
    sc = r.json()
    assert sc["total_paths_discovered"] >= 1
    assert len(sc["top_10_paths"]) >= 1

    scan_id = sc["scan_id"]
    path_id = sc["top_10_paths"][0]["path_id"]

    # Full scan retrieval.
    full = client.get(f"/scan/{scan_id}")
    assert full.status_code == 200
    assert "graph_stats" in full.json()

    # Explanation (only meaningful if GNN loaded; tolerate 503/200).
    exp = client.get(f"/explain/{path_id}")
    assert exp.status_code in (200, 503)
    if exp.status_code == 200:
        assert "influential_edges" in exp.json()

    # PDF + JSON report.
    pdf = client.get(f"/report/{scan_id}")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert len(pdf.content) > 500
    rj = client.get(f"/report/{scan_id}?format=json")
    assert rj.status_code == 200
    assert rj.json()["scan_id"] == scan_id


def test_scan_missing_returns_404(client):
    assert client.get("/scan/does-not-exist").status_code == 404
    assert client.get("/report/does-not-exist").status_code == 404


def test_live_environment_warning(client, small_iam):
    """A dump without the synthetic marker triggers a research-ethics warning."""
    live = json.loads(json.dumps(small_iam))
    live["_CloudGraphSec"]["Synthetic"] = False
    r = client.post("/scan", json={"iam_json": live, "environment": "live"})
    assert r.status_code == 200
    assert any("authorised" in w.lower() or "research" in w.lower()
               for w in r.json()["warnings"])


def test_empty_graph_rejected(client):
    r = client.post("/scan", json={"iam_json": {"_CloudGraphSec": {"Synthetic": True}},
                                   "environment": "empty"})
    assert r.status_code == 422
