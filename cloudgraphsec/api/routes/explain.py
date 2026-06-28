"""
api/routes/explain.py — GET /explain/{path_id}.

Runs the GNNExplainer-style occlusion + saliency analysis on the risk-driving
edge of a previously-discovered attack path and returns the influential
subgraph and feature importances.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ...gnn.explain import explain_path
from ..schemas import ExplainResponse
from ..state import STATE

router = APIRouter(tags=["explain"])


@router.get("/explain/{path_id}", response_model=ExplainResponse)
def explain(path_id: str) -> ExplainResponse:
    found = STATE.find_path(path_id)
    if found is None:
        raise HTTPException(status_code=404, detail="path_id not found (scan may have expired)")
    if STATE.model is None:
        raise HTTPException(status_code=503,
                            detail="GNN model not loaded; explanation unavailable.")

    path = found["path"]
    G = found["graph"]
    edges = [tuple(e) for e in path["edges"]]
    result = explain_path(STATE.model, G, edges)
    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])
    return ExplainResponse(**result)
