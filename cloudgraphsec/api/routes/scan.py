"""
api/routes/scan.py — POST /scan and GET /scan/{scan_id}.

Submit an IAM JSON dump, get back risk-prioritised attack paths. Refuses (with
a warning) to silently treat a dump that looks like a *real* live AWS account as
synthetic — a research-ethics safeguard.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ...core.graph_builder import build_graph_from_dict, graph_stats
from ...core.policy_parser import looks_like_live_environment
from ...gnn.risk_scorer import run_scan
from ..schemas import ScanRequest, ScanResponse
from ..state import STATE

router = APIRouter(tags=["scan"])


@router.post("/scan", response_model=ScanResponse)
def submit_scan(req: ScanRequest) -> ScanResponse:
    warnings = []
    if looks_like_live_environment(req.iam_json):
        warnings.append(
            "Input does not carry the synthetic marker and resembles a real AWS "
            "account dump. CloudGraphSec is for research / authorised assessment "
            "only — confirm you are authorised to analyse this environment.")

    try:
        G = build_graph_from_dict(req.iam_json, name=req.environment)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to build graph: {exc}")

    if G.number_of_nodes() == 0:
        raise HTTPException(status_code=422, detail="Empty graph — no IAM entities parsed.")

    model = STATE.model if req.use_gnn else None
    result = run_scan(G, model=model, environment=req.environment,
                      high_risk_threshold=req.high_risk_threshold)
    STATE.add_scan(result["scan_id"], result, G)

    return ScanResponse(
        scan_id=result["scan_id"],
        environment=result["environment"],
        model=result["model"],
        total_paths_discovered=result["total_paths_discovered"],
        high_risk_paths=result["high_risk_paths"],
        high_risk_threshold=result["high_risk_threshold"],
        top_10_paths=result["top_10_paths"],
        warnings=warnings,
    )


@router.get("/scan/{scan_id}")
def get_scan(scan_id: str):
    scan = STATE.get_scan(scan_id)
    if scan is None:
        raise HTTPException(status_code=404, detail="scan_id not found")
    result = scan["result"]
    stats = graph_stats(scan["graph"])
    return {"result": {k: v for k, v in result.items() if k != "all_paths"},
            "graph_stats": stats,
            "all_paths": result["all_paths"]}
