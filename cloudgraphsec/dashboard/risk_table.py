"""
dashboard/risk_table.py — risk-prioritised attack-path table helpers.

Turns a scan result's path list into a pandas DataFrame for ``st.dataframe`` and
provides filtering by source / target / technique / minimum risk.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd


def _short_arn(arn: str) -> str:
    return arn.split("/")[-1].split(":")[-1]


def paths_to_dataframe(paths: List[Dict]) -> pd.DataFrame:
    rows = []
    for p in paths:
        rows.append({
            "path_id": p["path_id"],
            "risk": round(p["risk_score"], 3),
            "gnn": round(p["gnn_score"], 3),
            "blast": round(p["blast_radius_score"], 3),
            "exploit": round(p["exploitability_score"], 3),
            "hops": p["hops"],
            "source": _short_arn(p["source"]),
            "target": _short_arn(p["target"]),
            "technique": p["attack_technique"],
            "mitre": p["mitre_mapping"],
            "remediation": p["remediation"],
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("risk", ascending=False).reset_index(drop=True)
    return df


def filter_dataframe(df: pd.DataFrame, source: Optional[str] = None,
                     target: Optional[str] = None, technique: Optional[str] = None,
                     min_risk: float = 0.0) -> pd.DataFrame:
    out = df
    if df.empty:
        return out
    if source:
        out = out[out["source"].str.contains(source, case=False, na=False)]
    if target:
        out = out[out["target"].str.contains(target, case=False, na=False)]
    if technique and technique != "All":
        out = out[out["technique"] == technique]
    out = out[out["risk"] >= min_risk]
    return out.reset_index(drop=True)


def technique_options(df: pd.DataFrame) -> List[str]:
    if df.empty:
        return ["All"]
    return ["All"] + sorted(df["technique"].unique().tolist())
