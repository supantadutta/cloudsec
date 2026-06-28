"""
api/server.py — CloudGraphSec FastAPI application.

Endpoints
---------
  POST /scan               submit an IAM JSON dump -> risk-prioritised paths
  GET  /scan/{scan_id}     full scan result (all paths + graph stats)
  GET  /explain/{path_id}  GNNExplainer subgraph + feature importance
  GET  /report/{scan_id}   PDF (or ?format=json) report
  GET  /scenarios          list bundled demo scenarios
  GET  /health             liveness + model status

Run::

    uvicorn cloudgraphsec.api.server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .routes import explain, report, scan
from .schemas import HealthResponse
from .state import STATE

_SCENARIO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "simulator", "scenarios")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load (or train) the model once at startup.
    STATE.load_model()
    print(f"[CloudGraphSec] model ready: {STATE.model_name} "
          f"(torch={'yes' if STATE.torch_available else 'no'})")
    yield


app = FastAPI(
    title="CloudGraphSec API",
    description="GNN-based discovery & prioritisation of cloud IAM privilege-"
                "escalation attack paths. Research / authorised-assessment use only.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

app.include_router(scan.router)
app.include_router(explain.router)
app.include_router(report.router)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=STATE.model is not None,
                          model_name=STATE.model_name,
                          torch_available=STATE.torch_available)


@app.get("/scenarios")
def list_scenarios():
    out = []
    if os.path.isdir(_SCENARIO_DIR):
        for fn in sorted(os.listdir(_SCENARIO_DIR)):
            if fn.endswith(".json"):
                out.append(fn[:-5])
    return {"scenarios": out}


@app.get("/scenarios/{name}")
def get_scenario(name: str):
    path = os.path.join(_SCENARIO_DIR, f"{name}.json")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="scenario not found")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@app.get("/")
def root():
    return {"name": "CloudGraphSec", "docs": "/docs", "health": "/health",
            "disclaimer": "For research and authorised security assessment only."}
