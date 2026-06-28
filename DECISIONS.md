# CloudGraphSec — Engineering Decisions Log

This file records design decisions where more than one reasonable path existed,
with the rationale, so they can be defended in a viva. Newest phase last.

---

## Phase 1 — IAM Graph Construction

### D1. Canonical graph = `networkx.MultiDiGraph`, PyG is an adapter
The single source of truth for an environment is a heterogeneous
`networkx.MultiDiGraph` (node attr `kind`, edge attr `etype`). The PyTorch
Geometric `HeteroData` object is produced by a thin adapter only when the GNN
path runs. **Rationale:** the simulator, rule baseline, risk scorer, dashboard
and tests all need the graph, but only training/inference needs torch. Making
torch a *lazy* dependency keeps the whole non-ML pipeline installable and
testable in minimal environments (CI, graders without a GPU).

### D2. Permission nodes are shared per action string
There is exactly one `perm::<action>` node per distinct IAM action across the
graph (e.g. one `perm::iam:PassRole`). Policy→permission specificity is carried
by the per-policy `GRANTS` edge, not by duplicating permission nodes.
**Rationale:** keeps the node count bounded and lets the GNN learn an embedding
per *action semantic* while edges still distinguish which policy grants it.
**Trade-off:** the action→resource scoping of an individual statement is
abstracted to a graph-level `CAN_ACCESS` relation (an action connects to every
resource any granting statement allows it on). Documented and accepted.

### D3. Edge ground-truth label = "lies on an injected attack path"
The binary edge label (`1 = privesc/lateral risk`) is set only on the
*risk-bearing* edges of an injected path: the `ASSUMES_ROLE` hops, the
`HAS_POLICY` edge that confers the privesc capability, the `GRANTS` edges to
privesc permissions, and the `CAN_ACCESS` edge to a sensitive target. Plumbing
edges (e.g. the `HAS_POLICY` to an intermediate assume-policy) stay benign.
**Rationale:** a crisp, defensible positive set rather than over-labelling every
mechanically-involved edge; supports clean path-level metrics (MRR, FNR).

### D4. Scenario file format = AWS `get-account-authorization-details`
Scenarios are emitted in the exact shape of the AWS authorization-details dump
so third-party tools (PMapper, Steampipe) could parse the same file, plus a
`_CloudGraphSec` extension block for data the real dump omits (resource
inventory, MFA/key-age credential metadata, ground-truth `InjectedAttacks`).
**Rationale:** satisfies the "valid AWS IAM JSON so real tools can parse it"
requirement; the extension block is namespaced and ignorable by real tools.

### D5. Synthetic marker + live-environment guard
Every generated dump is stamped `_CloudGraphSec.Synthetic = true`. The parser's
`looks_like_live_environment()` returns true for any auth-details-shaped dump
that lacks this marker, so the API/CLI can warn/refuse on real account data
(research-ethics constraint — no real cloud calls).

### D6. `sts:AssumeRole` privesc primitives are scoped to one role
A pure `sts:AssumeRole` primitive is injected with `Resource` scoped to a single
concrete role, never `"*"`. **Rationale:** the graph builder derives
`ASSUMES_ROLE` edges from held `sts:AssumeRole` permissions; a wildcard would
explode into an assume edge to *every* role and pollute the negative class. The
clean generator also seeds benign, scoped assume edges so the classifier sees
both malicious and legitimate role assumption.

### D7. Difficulty controls path shape
`EASY` = single-hop direct primitive; `MEDIUM` = 2–3 hop assume-role chains;
`HARD` = 3–5 hop chains with condition-constrained near-misses. The injected
positive ratio lands ~2–5% of edges, matching the rare-class reality and
motivating weighted-loss training.

### Phase 1 validation result
Rule baseline vs ground truth across scenarios: **recall = 1.00, precision
0.08–0.17**. The heuristic catches every real path but drowns in false
positives — the explicit motivation for the GNN (recover precision/ranking
without sacrificing recall).

---

## Phase 2 — GNN

### D8. torch / torch_geometric are a lazy, optional dependency
Only `gnn/*` and the evaluation harness import torch, and `api/state.py` /
`risk_scorer` degrade to the rule baseline if torch is missing. **Rationale:**
the graph build, simulator, risk formula and rule/RF baselines stay usable and
testable without a GPU/PyG install; the GNN is additive.

### D9. Train on a *population* of synthetic environments, split by environment
The 70/15/15 split is over whole environments (not edges), and the dataset is a
generated population of 40 varied environments — not the 3 named scenarios.
**Rationale:** splitting by environment is the only way to prevent edge leakage;
three environments are too few, so we synthesise many. The named scenarios are
reserved as fixed demo/eval fixtures.

### D10. Bidirectional message passing via synthetic reverse relations
For every forward relation a `rev_<etype>` relation is added to the HeteroData
so GAT messages flow both ways (a permission must inform its policy, a resource
its permission). Only forward relations are scored/supervised.

### D11. GNNExplainer via occlusion + saliency, not the PyG `Explainer` class
PyG's hetero edge-level explainer API is unstable across releases. We implement
the GNNExplainer *principle* directly: edge-occlusion importance (mask an edge,
measure the target score drop) plus gradient feature-saliency. Always available,
version-independent, and faithful. For node-feature-driven predictions (e.g. a
`HAS_POLICY` edge) occlusion is legitimately ~0 and saliency carries the
explanation.

## Phase 3 — Risk engine

### D12. Pattern-complete primitive matching
A multi-action pattern (e.g. PassRole+RunInstances) is only flagged as an
escalation primitive when the holder holds **every** action in it. **Rationale:**
some pattern actions (`lambda:InvokeFunction`) are also benign in isolation;
requiring completeness removes false escalation points and makes the remediation
target the real primitive (the highest-weight control-plane action).

### D13. Detection sub-score is a logging proxy
We do not model CloudTrail/GuardDuty configuration. `detection_likelihood` is a
proxy: control-plane actions (heavily logged) score higher than data-plane.
Documented as a simplification; the risk weights make it the smallest term.

## Phase 5 — Evaluation

### D14. Ablation = feature-group occlusion on the trained model
"Remove each node-feature type" is implemented as zeroing each node kind's
feature matrix at inference and measuring the AUROC drop, rather than retraining
per ablation. **Rationale:** orders of magnitude cheaper and still a faithful
measure of how much the trained model relies on each feature group.

## Phase 6 — Serving

### D15. Dashboard runs the pipeline inline (not only via the API)
The Streamlit app loads the model and runs scan/explain directly (with the API
available separately). **Rationale:** guarantees `docker-compose up` yields a
working dashboard even if the API container is slow to start, and keeps the demo
path single-process for graders.
