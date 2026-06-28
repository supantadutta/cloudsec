"""
api/report_builder.py — PDF report generation (ReportLab).

Renders a scan result into a one-file PDF: header, scan summary, the top-10
risk-prioritised attack-path table with MITRE mapping and remediation, and the
research-use disclaimer. Reused by the API /report route and the dashboard
export button.
"""
from __future__ import annotations

import io
from typing import Dict

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

DISCLAIMER = ("CloudGraphSec is a research artifact for authorised security "
              "assessment and education only. All analysed environments are "
              "expected to be synthetic or owned by the operator.")


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle(name="Small", fontSize=7, leading=8))
    ss.add(ParagraphStyle(name="CellHdr", fontSize=8, leading=9,
                          textColor=colors.white, fontName="Helvetica-Bold"))
    return ss


def _risk_colour(score: float):
    if score >= 0.8:
        return colors.HexColor("#c0392b")
    if score >= 0.6:
        return colors.HexColor("#e67e22")
    if score >= 0.4:
        return colors.HexColor("#f1c40f")
    return colors.HexColor("#27ae60")


def build_pdf(result: Dict) -> bytes:
    """Render a scan-result dict to PDF bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4),
                            leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=12 * mm, bottomMargin=12 * mm)
    ss = _styles()
    story = []

    story.append(Paragraph("CloudGraphSec — Privilege Escalation Scan Report",
                           ss["Title"]))
    story.append(Spacer(1, 4 * mm))
    summary = (f"<b>Scan ID:</b> {result.get('scan_id','')}<br/>"
               f"<b>Environment:</b> {result.get('environment','')}<br/>"
               f"<b>Model:</b> {result.get('model','')}<br/>"
               f"<b>Paths discovered:</b> {result.get('total_paths_discovered',0)} "
               f"&nbsp;&nbsp;<b>High-risk:</b> {result.get('high_risk_paths',0)} "
               f"(threshold {result.get('high_risk_threshold',0.7)})")
    story.append(Paragraph(summary, ss["Normal"]))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("Top Attack Paths (risk-prioritised)", ss["Heading2"]))

    header = ["#", "Risk", "GNN", "Hops", "Source", "Target", "Technique",
              "MITRE", "Remediation"]
    rows = [[Paragraph(f"<font color='white'><b>{h}</b></font>", ss["Small"])
             for h in header]]
    for i, p in enumerate(result.get("top_10_paths", []), 1):
        src = p["source"].split("/")[-1].split(":")[-1]
        tgt = p["target"].split("/")[-1].split(":")[-1]
        rows.append([
            Paragraph(str(i), ss["Small"]),
            Paragraph(f"{p['risk_score']:.2f}", ss["Small"]),
            Paragraph(f"{p['gnn_score']:.2f}", ss["Small"]),
            Paragraph(str(p["hops"]), ss["Small"]),
            Paragraph(src, ss["Small"]),
            Paragraph(tgt, ss["Small"]),
            Paragraph(p["attack_technique"], ss["Small"]),
            Paragraph(p["mitre_mapping"], ss["Small"]),
            Paragraph(p["remediation"], ss["Small"]),
        ])

    table = Table(rows, repeatRows=1,
                  colWidths=[8 * mm, 12 * mm, 12 * mm, 12 * mm, 40 * mm,
                             40 * mm, 60 * mm, 18 * mm, 60 * mm])
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f4f6f7")]),
    ]
    for i, p in enumerate(result.get("top_10_paths", []), 1):
        style.append(("TEXTCOLOR", (1, i), (1, i), _risk_colour(p["risk_score"])))
    table.setStyle(TableStyle(style))
    story.append(table)

    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph(f"<i>{DISCLAIMER}</i>", ss["Small"]))

    doc.build(story)
    return buf.getvalue()
