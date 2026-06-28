"""
dashboard/app.py — CloudGraphSec Streamlit dashboard.

Upload an IAM JSON dump (or pick a bundled scenario), build the heterogeneous
graph, run the GNN scan, and explore:

  * graph statistics + policy summary
  * an interactive PyVis attack graph (nodes by kind, edges by GNN risk)
  * a sortable / filterable risk-prioritised path table
  * per-path GNNExplainer view ("why this path is risky") + MITRE mapping
  * a one-click PDF report export

Runs the pipeline inline (loads/trains the model directly) so it works without
the API process. Launch::

    streamlit run cloudgraphsec/dashboard/app.py
"""
from __future__ import annotations

import json
import os
import sys

import streamlit as st
import streamlit.components.v1 as components

# Allow ``streamlit run path/to/app.py`` to find the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from cloudgraphsec.core import constants as C                      # noqa: E402
from cloudgraphsec.core.graph_builder import build_graph_from_dict, graph_stats  # noqa: E402
from cloudgraphsec.core.policy_parser import looks_like_live_environment          # noqa: E402
from cloudgraphsec.dashboard.graph_viz import (                    # noqa: E402
    build_pyvis_html, kind_legend, plotly_degree_distribution)
from cloudgraphsec.dashboard.risk_table import (                   # noqa: E402
    filter_dataframe, paths_to_dataframe, technique_options)
from cloudgraphsec.gnn.risk_scorer import run_scan, score_edges_with_gnn  # noqa: E402

_SCENARIO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "simulator", "scenarios")

st.set_page_config(page_title="CloudGraphSec", layout="wide",
                   page_icon="\U0001F6E1")


@st.cache_resource(show_spinner="Loading GNN model (first run may train)...")
def get_model():
    try:
        from cloudgraphsec.gnn.train import ensure_model
        return ensure_model()
    except Exception as exc:  # pragma: no cover
        st.warning(f"GNN unavailable ({exc}); falling back to rule scoring.")
        return None


@st.cache_data(show_spinner="Building graph and scoring...")
def run_pipeline(iam_json: dict, env_name: str, threshold: float, use_gnn: bool):
    G = build_graph_from_dict(iam_json, name=env_name)
    model = get_model() if use_gnn else None
    edge_scores = score_edges_with_gnn(G, model=model)
    result = run_scan(G, model=model, environment=env_name,
                      high_risk_threshold=threshold)
    return G, edge_scores, result


def _list_scenarios():
    if not os.path.isdir(_SCENARIO_DIR):
        return []
    return sorted(f[:-5] for f in os.listdir(_SCENARIO_DIR) if f.endswith(".json"))


# --------------------------------------------------------------------------- #
# Sidebar — input
# --------------------------------------------------------------------------- #
st.sidebar.title("\U0001F6E1 CloudGraphSec")
st.sidebar.caption("GNN privilege-escalation path discovery — research use only")

source = st.sidebar.radio("IAM input", ["Bundled scenario", "Upload JSON"])
iam_json = None
env_name = "uploaded"

if source == "Bundled scenario":
    scenarios = _list_scenarios()
    if scenarios:
        env_name = st.sidebar.selectbox("Scenario", scenarios, index=0)
        with open(os.path.join(_SCENARIO_DIR, f"{env_name}.json"), encoding="utf-8") as fh:
            iam_json = json.load(fh)
    else:
        st.sidebar.error("No scenarios found. Run the scenario builder first.")
else:
    up = st.sidebar.file_uploader("IAM authorization-details JSON", type=["json"])
    if up is not None:
        iam_json = json.load(up)
        env_name = up.name.replace(".json", "")

threshold = st.sidebar.slider("High-risk threshold", 0.0, 1.0, 0.7, 0.05)
use_gnn = st.sidebar.toggle("Use GNN (off = rule baseline)", value=True)
run_btn = st.sidebar.button("Run scan", type="primary", use_container_width=True)

legend = kind_legend()
st.sidebar.markdown("**Node legend**")
for kind, col in legend.items():
    st.sidebar.markdown(
        f"<span style='color:{col}'>●</span> {kind}", unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
st.title("Cloud IAM Privilege-Escalation Attack Paths")

if iam_json is None:
    st.info("Select a bundled scenario or upload an IAM JSON dump, then **Run scan**.")
    st.stop()

if looks_like_live_environment(iam_json):
    st.error("⚠️ This dump lacks the synthetic marker and resembles a **real** "
             "AWS account. CloudGraphSec is for research / authorised assessment only.")

if run_btn or "last_env" not in st.session_state or st.session_state.get("last_env") != (env_name, threshold, use_gnn):
    G, edge_scores, result = run_pipeline(iam_json, env_name, threshold, use_gnn)
    st.session_state["G"] = G
    st.session_state["edge_scores"] = edge_scores
    st.session_state["result"] = result
    st.session_state["last_env"] = (env_name, threshold, use_gnn)

G = st.session_state["G"]
edge_scores = st.session_state["edge_scores"]
result = st.session_state["result"]

# -- summary metrics -------------------------------------------------------- #
stats = graph_stats(G)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Nodes", stats["num_nodes"])
c2.metric("Edges", stats["num_edges"])
c3.metric("Paths discovered", result["total_paths_discovered"])
c4.metric("High-risk paths", result["high_risk_paths"])
c5.metric("Model", result["model"].replace("CloudGraphSec-", ""))

tab_graph, tab_table, tab_explain, tab_stats = st.tabs(
    ["\U0001F578 Attack graph", "\U0001F4CB Risk table", "\U0001F50D Explain", "\U0001F4CA Stats"])

# -- graph tab -------------------------------------------------------------- #
with tab_graph:
    st.caption("Edges coloured by GNN risk (red=high). Top path highlighted in white.")
    highlight = [tuple(e) for e in result["top_10_paths"][0]["edges"]] if result["top_10_paths"] else []
    try:
        html = build_pyvis_html(G, edge_scores, highlight_edges=highlight)
        components.html(html, height=680, scrolling=True)
    except Exception as exc:
        st.warning(f"Interactive graph unavailable ({exc}); showing degree distribution.")
        st.plotly_chart(plotly_degree_distribution(G), use_container_width=True)

# -- table tab -------------------------------------------------------------- #
with tab_table:
    df = paths_to_dataframe(result["all_paths"])
    if df.empty:
        st.success("No attack paths discovered for this environment.")
    else:
        fc1, fc2, fc3, fc4 = st.columns(4)
        f_src = fc1.text_input("Filter source")
        f_tgt = fc2.text_input("Filter target")
        f_tech = fc3.selectbox("Technique", technique_options(df))
        f_min = fc4.slider("Min risk", 0.0, 1.0, 0.0, 0.05)
        fdf = filter_dataframe(df, f_src, f_tgt, f_tech, f_min)
        st.dataframe(fdf, use_container_width=True, height=420)
        st.download_button("Download paths CSV", fdf.to_csv(index=False),
                           file_name=f"{env_name}_paths.csv")

    st.divider()
    if st.button("\U0001F4C4 Export PDF report"):
        from cloudgraphsec.api.report_builder import build_pdf
        pdf = build_pdf(result)
        st.download_button("Download PDF", pdf, file_name=f"cloudgraphsec_{env_name}.pdf",
                           mime="application/pdf")

# -- explain tab ------------------------------------------------------------ #
with tab_explain:
    paths = result["all_paths"]
    if not paths:
        st.info("No paths to explain.")
    else:
        options = {f"{p['risk_score']:.2f} | {p['attack_technique']} "
                   f"({p['source'].split('/')[-1][:18]})": p for p in paths[:50]}
        choice = st.selectbox("Select an attack path", list(options.keys()))
        p = options[choice]
        st.markdown(f"**Technique:** {p['attack_technique']}  \n"
                    f"**MITRE:** {p['mitre_mapping']} — {p['mitre_description']}  \n"
                    f"**Risk:** {p['risk_score']:.3f} "
                    f"(GNN {p['gnn_score']:.2f}, blast {p['blast_radius_score']:.2f}, "
                    f"exploit {p['exploitability_score']:.2f})  \n"
                    f"**Remediation:** {p['remediation']}")
        if use_gnn and get_model() is not None:
            if st.button("Run GNNExplainer for this path"):
                from cloudgraphsec.gnn.explain import explain_path
                with st.spinner("Explaining..."):
                    exp = explain_path(get_model(), G, [tuple(e) for e in p["edges"]])
                if "error" in exp:
                    st.warning(exp["error"])
                else:
                    st.markdown(f"**Risk-driving edge:** `{exp['target_edge'][2]}` "
                                f"(score {exp['risk_score']:.3f})")
                    ec1, ec2 = st.columns(2)
                    with ec1:
                        st.markdown("**Most influential neighbouring edges**")
                        if exp["influential_edges"]:
                            st.dataframe(
                                [{"etype": e["etype"], "importance": e["importance"],
                                  "edge": f"{e['edge'][0].split('/')[-1][:16]} -> "
                                          f"{e['edge'][1].split('/')[-1][:16]}"}
                                 for e in exp["influential_edges"]],
                                use_container_width=True)
                        else:
                            st.caption("Score driven by node features (see saliency).")
                    with ec2:
                        st.markdown("**Feature saliency (endpoint nodes)**")
                        for kind, feats in exp["feature_importance"].items():
                            st.markdown(f"*{kind}*")
                            st.dataframe(feats, use_container_width=True)
        else:
            st.caption("Enable the GNN to run GNNExplainer.")

# -- stats tab -------------------------------------------------------------- #
with tab_stats:
    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown("**Node / edge composition**")
        st.json({k: v for k, v in stats.items() if k.startswith(("nodes_", "edges_"))})
    with sc2:
        st.plotly_chart(plotly_degree_distribution(G), use_container_width=True)
    if result.get("top_10_paths"):
        techs = {}
        for p in result["all_paths"]:
            techs[p["mitre_mapping"]] = techs.get(p["mitre_mapping"], 0) + 1
        st.markdown("**Discovered paths by MITRE technique**")
        st.bar_chart(techs)

st.caption("CloudGraphSec — for research and authorised security assessment only.")
