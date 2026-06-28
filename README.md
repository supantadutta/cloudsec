# CloudGraphSec

**A Graph Neural Network framework for discovering and prioritising privilege-
escalation attack paths in cloud-native IAM.**

> ⚠️ **Disclaimer — for research and authorised security assessment only.**
> All environments analysed by CloudGraphSec are expected to be *synthetic* or
> owned by the operator. The tool performs **no** live cloud API calls and ships
> a guard that warns when an input dump resembles a real AWS account. Do not use
> it against systems you are not authorised to assess.

This repository is a thesis-grade research artifact (Professional Masters in
Information & Cyber Security).

---

## Research question

> Can a Graph Neural Network trained on cloud IAM permission graphs discover
> non-obvious privilege-escalation attack paths more accurately and with better
> risk prioritisation than traditional graph traversal or rule-based tools?

**Answer (this artifact).** On a population of synthetic-but-realistic IAM
environments, a heterogeneous Graph Attention Network beats both a PMapper-style
BFS+rules baseline and a Random Forest on hand-crafted features:

| Model | Precision | Recall | F1 | AUROC | AUPRC | Path-MRR | FNR |
|-------|:---------:|:------:|:--:|:-----:|:-----:|:--------:|:---:|
| BFS + Rules        | 0.17 | 1.00 | 0.29 | 0.89 | 0.17 | 0.05 | 0.00 |
| Random Forest      | 0.98 | 0.95 | 0.97 | 0.99 | 0.97 | 0.31 | 0.05 |
| **CloudGraphSec-GNN** | **1.00** | **0.98** | **0.99** | **0.999** | **0.99** | **0.35** | **0.02** |

The rule baseline has perfect recall but drowns in false positives (precision
0.17). The GNN recovers precision **and** has the lowest false-negative rate of
the learned models — it misses the fewest real attack paths while ranking true
paths highest. (Reproduce with `python -m cloudgraphsec.evaluation.comparison_report`.)

---

## Architecture

```mermaid
flowchart TD
    subgraph Sim["Simulation engine (synthetic ground truth)"]
        EG[env_generator] --> AI[attack_injector]
        AI --> GTL[ground_truth_labeler]
    end

    subgraph Core["Graph construction (Phase 1)"]
        PP[policy_parser] --> GB[graph_builder<br/>heterogeneous NetworkX]
        GB --> NF[node_features]
        GB --> EC[edge_classifier<br/>rule baseline]
    end

    subgraph GNN["GNN (Phase 2)"]
        DA[HeteroData adapter] --> M[HeteroConv-GAT<br/>3 layers · 128d · 4 heads]
        M --> TR[train · weighted BCE<br/>split by environment]
        M --> EX[GNNExplainer<br/>occlusion + saliency]
    end

    subgraph Risk["Risk engine (Phase 3)"]
        RS[risk_scorer<br/>R = w1·GNN + w2·blast<br/>+ w3·exploit + w4·1-detect]
        MITRE[MITRE ATT&CK map]
    end

    subgraph Serve["Serving (Phase 6)"]
        API[FastAPI<br/>/scan /explain /report]
        DASH[Streamlit dashboard<br/>PyVis graph · risk table]
    end

    AI --> PP
    GTL --> TR
    NF --> DA
    EC -. compare .-> EVAL[evaluation<br/>metrics · baselines]
    TR --> RS
    M --> RS
    RS --> MITRE
    RS --> API
    EX --> API
    API --> DASH
    TR -. AUROC .-> EVAL
```

### Heterogeneous graph schema

| Node kind | Examples | Edge relations |
|-----------|----------|----------------|
| **Principal** | user, role, group, service account | `ASSUMES_ROLE`, `MEMBER_OF` |
| **Policy** | managed / inline policy | `HAS_POLICY` (Principal→Policy) |
| **Permission** | one node per IAM action | `GRANTS` (Policy→Permission) |
| **Resource** | S3, EC2, Lambda, RDS, secret | `CAN_ACCESS` (Permission→Resource), `DELEGATES_TO` |

The GNN performs **edge-level binary classification**
(`privilege-escalation / lateral-movement risk` vs `benign`).

---

## Repository layout

```
cloudgraphsec/
├── core/          graph construction: parser, builder, features, rule classifier
├── gnn/           HeteroData adapter, GAT model, training, explainer, risk engine
├── simulator/     env generator, attack injector, labeler, scenario builder
├── api/           FastAPI service + ReportLab PDF reports
├── dashboard/     Streamlit UI (PyVis graph, risk table, explanations)
├── evaluation/    metrics, BFS/RF baselines, comparison harness
├── data/          raw dumps, processed graphs, ground-truth labels
├── notebooks/     01_eda · 02_gnn_training · 03_evaluation · 04_case_study
└── tests/         pytest suite (28 tests)
```

See [`DECISIONS.md`](DECISIONS.md) for the engineering-decision log.

---

## Quick start

### Docker (API + dashboard)

```bash
docker-compose up --build
#  API        -> http://localhost:8000   (interactive docs at /docs)
#  Dashboard  -> http://localhost:8501
```

### Local

```bash
pip install -r requirements.txt
# CPU-only torch (smaller): pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

# 1. generate the three reference scenarios + ground-truth labels
python -m cloudgraphsec.simulator.build_scenarios

# 2. (optional) train the canonical model — a checkpoint is already committed
python -m cloudgraphsec.gnn.train --num-envs 40 --epochs 80

# 3a. run the API
uvicorn cloudgraphsec.api.server:app --reload

# 3b. run the dashboard
streamlit run cloudgraphsec/dashboard/app.py
```

---

## Dataset

CloudGraphSec is trained on **synthetic** environments produced by the
simulator, not on real cloud data. Each environment is emitted in the shape of
`aws iam get-account-authorization-details` (so third-party tools such as
PMapper / Steampipe can parse the same file), extended with a namespaced
`_CloudGraphSec` block carrying the resource inventory, credential metadata and
ground-truth `InjectedAttacks`.

Three reference scenarios are vendored under `cloudgraphsec/simulator/scenarios/`:

| Scenario | Principals | Resources | Difficulty |
|----------|:----------:|:---------:|------------|
| `aws_small`      | ~60  | 25  | EASY (single-hop) |
| `aws_medium`     | ~230 | 90  | MEDIUM (2–3 hop chains) |
| `aws_enterprise` | ~690 | 240 | HARD (5+ hop, condition-constrained) |

Regenerate / customise:

```bash
python -m cloudgraphsec.simulator.build_scenarios
python - <<'PY'
from cloudgraphsec.simulator.env_generator import EnvConfig, generate_environment
from cloudgraphsec.simulator.attack_injector import inject_attacks
env = generate_environment(EnvConfig(num_users=300, difficulty="HARD", seed=1))
env, attacks = inject_attacks(env)        # adds ~6% privesc edges as ground truth
PY
```

Injected privilege-escalation primitives include `iam:PassRole`+`ec2:RunInstances`,
`iam:PassRole`+`lambda:CreateFunction`, `iam:CreatePolicyVersion`,
`iam:AttachUserPolicy`, `sts:AssumeRole` chains, `secretsmanager:GetSecretValue`
and more — each mapped to a MITRE ATT&CK Cloud technique.

---

## Model & training

* **Architecture** — `HeteroConv` wrapping `GATConv` per edge type, 3
  message-passing layers, hidden dim 128, 4 attention heads, dropout 0.3, plus a
  relation-aware edge-scoring decoder (sigmoid → risk in [0, 1]).
* **Loss** — weighted BCE (`pos_weight` from train-set imbalance).
* **Optimiser** — Adam (lr 1e-3, weight_decay 1e-4) + ReduceLROnPlateau.
* **Protocol** — 70/15/15 split **by environment** (no edge leakage), early
  stopping (patience 10), best checkpoint by val AUROC.

```bash
python -m cloudgraphsec.gnn.train --num-envs 40 --epochs 80
# expected: test AUROC > 0.99, F1 ~0.85-0.99, FNR < 0.05
```

The deliverable target is **AUROC > 0.85**; the committed model reaches ~0.999.

---

## API usage

```bash
# health
curl -s http://localhost:8000/health | jq

# scan a bundled scenario
SC=$(curl -s http://localhost:8000/scenarios/aws_medium)
curl -s -X POST http://localhost:8000/scan \
     -H 'Content-Type: application/json' \
     -d "{\"iam_json\": $SC, \"environment\": \"aws_medium\", \"high_risk_threshold\": 0.7}" \
     | jq '{model, total_paths_discovered, high_risk_paths, top: .top_10_paths[0]}'

# explain the top path (use a path_id from the scan response)
curl -s http://localhost:8000/explain/<path_id> | jq

# PDF report
curl -s http://localhost:8000/report/<scan_id> -o report.pdf
```

Sample `/scan` response (abridged):

```json
{
  "scan_id": "…",
  "environment": "aws_medium",
  "model": "CloudGraphSec-GAT",
  "total_paths_discovered": 88,
  "high_risk_paths": 13,
  "top_10_paths": [{
    "path_id": "…",
    "source": "arn:aws:iam::123:role/role-priv-h1-025",
    "target": "arn:aws:lambda:…:lambda-res-0079",
    "hops": 2,
    "risk_score": 0.76,
    "attack_technique": "iam:PassRole -> Lambda CreateFunction",
    "mitre_mapping": "T1078.004",
    "remediation": "Remove iam:PassRole from policy 'privesc-027' attached to 'role-priv-h1-025'"
  }]
}
```

---

## Notebooks

| Notebook | Contents |
|----------|----------|
| `01_eda.ipynb` | degree distributions, policy complexity, node/edge type mix, common privesc entry points |
| `02_gnn_training.ipynb` | training/validation curves, hyper-parameter sensitivity, class-imbalance handling |
| `03_evaluation.ipynb` | full metrics table, ROC curves, confusion matrix, failure-case analysis |
| `04_case_study.ipynb` | a `dev-intern → prod` walkthrough, GNNExplainer output, remediation impact (re-score) |

```bash
jupyter lab cloudgraphsec/notebooks/
```

---

## Testing

```bash
pytest -q          # 28 tests; GNN/API tests skip cleanly if torch is absent
```

---

## Citation

```bibtex
@mastersthesis{cloudgraphsec,
  title  = {CloudGraphSec: A Graph Neural Network Framework for Discovering and
            Prioritising Privilege-Escalation Attack Paths in Cloud-Native
            Environments},
  author = {<author>},
  school = {<institution>},
  year   = {2026},
  note   = {Professional Masters in Information \& Cyber Security}
}
```

## License & ethics

Research and authorised-assessment use only. The simulator generates synthetic
data; no real credentials or cloud calls are involved. See the disclaimer above.
