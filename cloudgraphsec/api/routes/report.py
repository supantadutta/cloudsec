"""
api/routes/report.py — GET /report/{scan_id}.

Returns the scan as a PDF report (default) or JSON (``?format=json``).
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, Response

from ..report_builder import build_pdf
from ..state import STATE

router = APIRouter(tags=["report"])


@router.get("/report/{scan_id}")
def get_report(scan_id: str, format: str = "pdf"):
    scan = STATE.get_scan(scan_id)
    if scan is None:
        raise HTTPException(status_code=404, detail="scan_id not found")
    result = scan["result"]
    if format == "json":
        return JSONResponse(content=result)
    pdf = build_pdf(result)
    return Response(content=pdf, media_type="application/pdf",
                    headers={"Content-Disposition":
                             f'attachment; filename="cloudgraphsec_{scan_id[:8]}.pdf"'})
