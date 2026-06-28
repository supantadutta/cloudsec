"""
api/schemas.py — Pydantic v2 request/response models for the REST API.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ScanRequest(BaseModel):
    """POST /scan body: an IAM authorization dump plus options."""
    iam_json: Dict[str, Any] = Field(
        ..., description="AWS get-account-authorization-details style dump "
                         "(optionally with a _CloudGraphSec block).")
    environment: str = Field("uploaded", description="Label for this scan.")
    high_risk_threshold: float = Field(0.7, ge=0.0, le=1.0)
    use_gnn: bool = Field(True, description="Use the GNN; false = rule fallback.")


class FeatureSaliency(BaseModel):
    feature: str
    saliency: float


class InfluentialEdge(BaseModel):
    edge: List[str]
    etype: str
    importance: float


class AttackPathOut(BaseModel):
    path_id: str
    source: str
    target: str
    hops: int
    risk_score: float
    gnn_score: float
    blast_radius_score: float
    exploitability_score: float
    detection_likelihood: float
    attack_technique: str
    mitre_mapping: str
    mitre_description: str
    remediation: str
    pattern_id: str
    edges: List[List[str]]


class ScanResponse(BaseModel):
    scan_id: str
    environment: str
    model: str
    total_paths_discovered: int
    high_risk_paths: int
    high_risk_threshold: float
    top_10_paths: List[AttackPathOut]
    warnings: List[str] = []


class GraphStats(BaseModel):
    num_nodes: int
    num_edges: int
    counts: Dict[str, int]


class ExplainResponse(BaseModel):
    target_edge: List[str]
    risk_score: float
    subgraph_nodes: List[Dict[str, Any]]
    influential_edges: List[InfluentialEdge]
    feature_importance: Dict[str, List[FeatureSaliency]]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    torch_available: bool
    version: str = "1.0.0"
