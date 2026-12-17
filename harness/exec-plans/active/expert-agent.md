---
status: active
kind: roadmap
epics: ["#386", "#239", "#249", "#255", "#260"]
completed_epics: ["#200", "#205", "#211", "#218", "#229"]
issues_file: harness/exec-plans/active/expert-agent-issues.md
updated: 2026-12-17
---

# dmx-learn Expert Agent Roadmap

**Goal:** turn dmx-learn into a dedicated expert system for deep graphical
models on heterogeneous tabular data. A user brings a table and talks with an
AI agent. The agent profiles the data, proposes a typed schema with no one-hot
encoding, fits and compares structured latent-variable models, explains what
it finds (clusters, dependencies, anomalies, search depth, embeddings), and
scales the same model to MPI or Spark when the data grows.

---

## 1. Positioning: dmx-learn vs. mixle

mixle forked dmx-learn and grew it into a broad platform: about 90 families,
neural densities, flows, VAEs, transformers, a PPL, LLM distillation
(`task.solve`), copulas and vines, NUTS, an MLOps gateway, and five scale-out
backends. dmx-learn should not compete on breadth. It should be the
**narrow, exact, transparent** tool, with an expert agent built in.

| Axis | mixle | dmx-learn (target) |
|---|---|---|
| Scope | General probabilistic and neural platform | Latent-variable graphical models for heterogeneous records, nothing else |
| Model class | Classical, neural, PPL, and LLM teachers mixed together | Exponential-family leaves composed into mixtures, HMMs, trees, and composites; exact EM or variational updates only |
| Primary user surface | Python API and PPL | A conversation with an expert agent, backed by a small deterministic tool API |
| Model selection | `propose(data)` and information criteria | Explicit, inspectable structure search with a leaderboard, lineage, and diagnostics-driven moves |
| Output | A fitted model object | A fitted model, a written analysis, and plain dmx Python code that reproduces the fit exactly |
| Distributed | Many backends behind one argument | MPI and Spark built for HPC (LLNL), with the same sufficient-statistics path as local fits |
| Dependencies | About 20 extras | Core: numpy, scipy, numba, mpmath, pandas. Extras: `[torch]`, `[spark]`, `[optional]` (mpi4py, umap-learn), `[distributed]` (pyspark, mpi4py), `[viz]`, `[agent]`, and `[all]`. pyspark moved out of core in Epic 1 (D5) |

**Things we deliberately won't build** (documented as out of scope in
`docs/scope.rst`):
neural densities, PPL syntax, LLM distillation, MCMC/NUTS, MLOps serving,
copulas or vines. Anything we add has to be a closed-form or variational
sufficient-statistics model that runs through `seq_update` and therefore
distributes for free.

The tagline is something like *"The expert for mixture models on messy
tables. Every model it fits is one you can read, rerun, and scale to a
cluster."*

---

## 2. Current assets (what we build on)

- **Engine:** `dmx.stats` (about 55 distributions: composite, mixture,
  hierarchical, joint, semi-supervised, HMM variants, tree HMM, ICL tree,
  LDA, PLSI, sets, rankings, optional, conditional), `dmx.bstats` (conjugate
  priors, DPM, variational), `torch_stats`, `mpi4py`, and the Spark sampler.
- **Fitting:** `utils/estimation.py` (`optimize`, `best_of`, `hill_climb`,
  `partition_data`, `empirical_kl_divergence`) and `bstats/bestimation.py`.
- **Automatic structure:** `utils/automatic.py`: `DatumNode`,
  `get_estimator`, `get_dpm_mixture`, `prepare_mixture_model`.
- **Exploration:** `utils/htsne.py` (htsne, dpmsne), `utils/humap.py`, and
  `utils/metrics.py` (`ranking_depth`, ROC, classify).
- **Agent knowledge already written:** `.codex/skills/*` (orchestrator, local
  modeling, implementation, test), `_references/*` (notebook distillations),
  and `_benchmarks/*` (canonical prompts and rubric).

**Gaps that block an agent from being an expert:**

1. No parameter counting, so no BIC, AIC, or ICL. *(Addressed in Epic 2:
   #206, #207, #208.)*
2. No general marginal or conditional query API on fitted composites and
   mixtures (for example, P(field_j | other fields) or imputation).
3. Fitting helpers `print` to stdout, so there are no structured progress
   events or quiet mode for tools. *(Addressed in Epic 2: #209.)*
4. `DatumNode` infers a schema implicitly. There is no editable, serializable
   schema the user and agent can negotiate.
5. No DataFrame or CSV ingestion. Users have to hand-build tuples.
6. Models round-trip only through `__str__`/`eval` or pickle. There is no
   stable JSON model spec and no graph or plate rendering.
7. Skills exist only for Codex and explicitly exclude distributed work.

---

## 3. Target architecture

```
                ┌─────────────────────────────────────────────┐
  User  ◄─────► │ Agent client (Claude Code / Desktop / any   │
                │ MCP client, optional `dmx chat` CLI)        │
                └──────────────┬──────────────────────────────┘
                               │ MCP (JSON tools) + skills/playbooks
                ┌──────────────▼──────────────────────────────┐
                │ dmx.agent  - session, registry, tools, MCP  │  Layer 4
                ├─────────────────────────────────────────────┤
                │ dmx.explore - profiles, queries, embeddings │  Layer 3
                ├─────────────────────────────────────────────┤
                │ dmx.search  - scoring + structure search    │  Layer 2
                ├─────────────────────────────────────────────┤
                │ dmx.tabular - ingestion, Schema, encoding   │  Layer 1
                ├─────────────────────────────────────────────┤
                │ dmx.stats / bstats / torch_stats / mpi4py / │  Layer 0
                │ spark  (existing engine, hardened)          │
                └─────────────────────────────────────────────┘
```

Each layer is plain Python and useful without the agent. The agent only
orchestrates deterministic tools. That keeps results reproducible and makes
`export_code` possible.

---

## 4. Layer 0: engine hardening (prerequisites)

| Item | Detail |
|---|---|
| `num_params()` on every distribution | Free-parameter count, recursive through composite and mixture. Enables BIC, AIC, and ICL. **Done in Epic 2** for every `dmx.stats` and `dmx.bstats` distribution, with keyed parameters counted once (#206, #207). |
| Structured logging | Replace `print` in `optimize`, `best_of`, `get_dpm_mixture`, `htsne`, and `humap` with a callback or `logging` plus `verbose=` (default behavior unchanged). Tools get JSON progress events. **Done in Epic 2** (#209): `verbose=` and `progress_callback` on the fitting and embedding helpers (including `bstats` and MPI variants), DEBUG logging per module, and `dmx.utils.progress.ProgressEvent` with `to_dict()` for JSON. |
| Marginal and conditional ops | `marginalize(dist, keep_fields)` for composite, mixture, and optional; `conditional(dist, observed)` returning the posterior-reweighted mixture over unobserved fields; `impute`. The math is already in `_references/posterior-reweighting.md`. |
| Posterior API parity | Uniform `seq_posterior` for mixture, hierarchical, joint, DPM, and HMM (state marginals) so explore tools are type-agnostic. |
| JSON model spec | `to_spec()` / `from_spec()`: a stable, versioned, human-readable tree (family, params, keys, children). Pickle stays for speed. |
| `to_graph()` | Emit the estimator tree as a graphical model (latent nodes, observed fields, shared keys) in Mermaid or Graphviz, so the agent can show the model. |
| Seed discipline | Every stochastic entry point takes `seed`/`rng` and records it in the spec. **Done in Epic 2** (#210) except the spec: no entry point falls back to NumPy's global state, an unseeded call draws and reports its seed (a `"start"` progress event, `sampler.seed`), and `docs/seeds.rst` audits every entry point. Recording the seed in the JSON spec waits for `to_spec`. |

Exit criteria: tests for each op on composite, mixture, and DPM, plus a
round-trip of every distribution through `to_spec`/`from_spec`.

---

## 5. Layer 1: `dmx.tabular` (no one-hot, ever)

**`Schema`**: an editable, JSON-serializable list of `FieldSpec(name, role,
family, options)`.

- **Roles:** continuous, positive-continuous, count, binary, categorical,
  high-cardinality ID, text (to token bag or sequence), set or multi-label,
  ordered sequence, datetime (decomposed into cyclic or ordinal parts),
  ignored, group key, label.
- **Missingness:** any field can be wrapped in `Optional`, with a missingness
  rate recorded.
- **Inference:** generalize `DatumNode` to columns, with heuristics
  documented in one place: integer cardinality vs. range, skew and positivity
  tests, delimiter detection for list-like strings, and ID detection
  (cardinality ≈ n).
- **Candidate families per field**, not just one, for example
  `continuous → [Gaussian, LogGaussian, Gamma]` and
  `count → [Poisson, Geometric, IntegerCategorical]`. Search (Layer 2) uses
  these.

**Ingestion:** `load_table(path_or_df) -> Table`. pandas is already a core
dependency, so it is used directly (CSV and parquet go through pandas). `Table.to_records(schema)` yields the tuples dmx
already consumes. `schema.to_estimator(structure)` builds the composite.

**Why this is the key UX:** the user edits a schema in plain language ("treat
zip code as an ID, not a number") and never sees an encoding step.

---

## 6. Layer 2: `dmx.search`, model selection beyond "automatic"

### 6.1 Scoring

- Held-out log-likelihood (k-fold through `k_fold_split_index`), the default.
  `heldout_log_likelihood` and `kfold_log_likelihood` are in `dmx.utils.scores`
  (Epic 2, #208).
- BIC, AIC, and ICL (needs `num_params`). ICL penalizes posterior entropy
  and is good for "are these clusters real?" Implemented in `dmx.utils.scores`
  (Epic 2, #208) on the deviance scale (lower is better). ICL covers
  mixture-type models with an `(n, K)` `seq_posterior`; HMMs need the
  state-path entropy from pairwise posteriors, after posterior parity (#240).
- ELBO for `bstats`, and effective component count for DPM. The DPM
  effective component count shipped in Epic 2 (#207); ELBO is still open.
- Task scores: `ranking_depth`, classification accuracy, and imputation
  error.
- Stability: adjusted Rand index across restarts and seeds, plus
  bootstrap K-stability.

### 6.2 A structure grammar

Each candidate is a node in a small grammar the agent can reason about:

```
M := Composite(fields)                   # independence baseline
   | Mixture_K(M)                        # one latent class
   | Hierarchical(K1, K2, M)             # nested latent classes
   | TreeOverFields(M)                   # Chow-Liu / ICL tree dependencies
   | Blocks([fields_a]->Mixture_Ka, ...) # multiple latent variables over field blocks
   | Keyed(M, group_field, shared=...)   # group-specific weights, shared components
   | Sequence/HMM(M)                     # for ordered fields
```

### 6.3 Search moves (diagnostics-driven, not brute force)

| Diagnostic | Suggests move |
|---|---|
| Per-field held-out LL much worse than a single-field model | Swap that field's family |
| High residual mutual information between fields given Z | Add a tree edge or move the fields into a shared block |
| Near-empty or duplicate components | Decrease K, or switch to a DPM |
| Posterior entropy high everywhere | Clusters are weak: try blocks or report "no structure" |
| Component weights differ strongly by a group column | Keyed sharing by group |
| Field irrelevant to all components (low KL across comps) | Mark it as conditionally independent (move it outside the mixture) |

**Code drives, the LLM steers (D2).** The search driver is deterministic
code: a budgeted beam or greedy search over these moves, reusing warm starts
(`init_estimator`). It has to produce good models even when the client LLM is
a weak on-prem model. The LLM steers through arguments (pin or forbid moves,
fix field families, set the budget or K range, choose the objective) and can
explore manually with step-level tools (`diagnose_model`, `propose_moves`,
`fit_model`). A strong LLM adds judgment on top; it is never needed for a
correct result.

**v1 move vocabulary uses existing classes only (D4):** independent blocks as
`Composite([Mixture(Composite(block_a)), Mixture(Composite(block_b))])`, two
coupled blocks as `JointMixtureDistribution` (latent coupling `taus12`), and
nesting via `HierarchicalMixtureDistribution`. A general `LatentTreeMixture`
(a tree of discrete latent variables over three or more blocks, exact
sum-product EM) is a v2 research item, built once benchmarks show where the
two-block limit hurts.

The search runs interactively at about 100k rows × 50 fields, with a full
search in about 5 minutes on a laptop. Above that it automatically
subsamples, searches, and refits the top candidates on the full data. It returns a **`SearchReport`**: a
leaderboard, the lineage tree of moves, why each move was proposed, scores
with confidence intervals across folds, and the selected model.
`get_estimator`/`get_dpm_mixture` become *one starting point* in the search,
not the answer.

### 6.4 Residual dependence diagnostic (new, core differentiator)

Compute empirical pairwise MI between fields (discretized where needed) vs.
model-implied MI (by sampling, or analytically where available). The gap
matrix is the agent's main evidence for *where structure is missing*, and it
renders well as a heatmap.

---

## 7. Layer 3: `dmx.explore`, what users actually ask for

| Capability | Built on |
|---|---|
| Fit a joint density, score rows, flag anomalies (lowest LL, per-field blame) | `seq_log_density`, per-field contributions from composite |
| Cluster profiles: per-component field summaries, top distinguishing fields (KL vs. global) | posteriors and component params |
| Conditional queries ("given A and B, what's the distribution of C?"), imputation, what-if sampling | Layer 0 `conditional` |
| Group and latent comparisons: how cluster mix differs by group | keyed mixtures, weight comparisons with bootstrap CIs |
| Search depth and ranking (paired or retrieval tasks, both conditioning directions) | `metrics.ranking_depth`, `_references/variable-sequence-length-search-depth.md` |
| Low-dimensional embeddings | `htsne`, `dpmsne`, `humap` (reuse the selected model, never refit). `humap(representation="fisher")` also keeps within-cluster structure, and `humap_transform` places new records; tools should expose `representation`, `fisher_scale` and `top_m` (see `harness/exec-plans/completed/humap-fisher.md` and `docs/utils/fisher_embedding.rst`) |
| Model graph view | `to_graph()` |

**Plots (D6):** every explore function returns tidy pandas DataFrames (core,
no plotting dependency). A `[viz]` extra (matplotlib, included in `[agent]`)
adds `.plot()` helpers. MCP tools return PNG image content, the saved file
path under `.dmx/plots/`, and summary JSON, which works in every MCP client.
There is no Vega-Lite in v1.

---

## 8. Layer 4: `dmx.agent`, the expert

### 8.1 Tool server

Ship `dmx.agent` as an **MCP server** (`dmx-mcp`, optional extra
`dmx-learn[agent]`). Any MCP client works, including clients backed by
on-prem or open-weight models (D1). We test against Claude and at least one
local open-weight model in CI-adjacent evals. There is no bundled chat app.
That makes it a dedicated tool rather than a chat app we have to maintain.

Session state lives on disk in `.dmx/` (datasets, schemas, model registry
with spec, pickle, scores, and seed, plus an experiment log).

Tools (JSON in, JSON out, all quiet and deterministic):

```
load_table, profile_table, propose_schema, update_schema,
fit_model, compare_models, run_structure_search, diagnose_model,
residual_dependence, cluster_profiles, anomalies, conditional_query,
impute, group_comparison, search_depth, embed, render_model_graph,
export_code, export_report, scale_out_plan
```

`export_code` emits a standalone script using only public dmx APIs that
reproduces the selected fit bit-for-bit (same seed). This is the
transparency guarantee and the clearest contrast with black-box platforms.

### 8.2 Expert knowledge (skills and playbooks)

- Port `.codex/skills/*` to an agent-agnostic `AGENTS.md` plus
  `.claude/skills/` (keeping Codex copies generated from one source).
- Rewrite the skills around tools instead of hand-written code: *intake →
  profile → schema negotiation → baseline + primary → diagnostics → search
  moves → explain → export*.
- Add playbooks: **choosing K and when to trust clusters**, **when to use
  keys**, **field family selection**, **detecting missing dependence**,
  **search depth direction choice**, **when to go Bayesian (DPM)**, and
  **when to scale out**.
- Keep `_references/` as the evidence base the skills cite.

### 8.3 Data handling (local first, D8)

The LLM never sees raw rows by default. A `privacy` level on the session
controls what every tool returns:

- **`summaries` (default):** column names and aggregate statistics are
  shared. Category values are included only below a cardinality threshold,
  and never for fields with the `sensitive` or ID role.
- **`aliased`:** column names and category values are replaced with stable
  tokens (`col_3`, `cat_17`). The alias map stays in `.dmx/`, and locally
  exported reports and code resolve the real names.
- **`full`:** explicit opt-in. Sample rows may be shared.

The privacy level is recorded in every report and registry entry. Privacy
filtering happens in the tool layer, never in prompts. This matters for LLNL
and sensitive data.

### 8.4 Optional thin front-end

`dmx chat <table.csv>` is a thin wrapper that launches an MCP-capable client
with `dmx-mcp` attached. It does not depend on a particular LLM vendor.
Notebook integration: a `dmx.agent.Session` you can drive from Jupyter.

---

## 9. Distributed computing

- Introduce an `Engine` interface (`local`, `mpi`, `spark`; MPI first, and
  no `torch` engine, D37) that `fit_model` and `run_structure_search` accept.
  The model spec never changes, only the engine. This builds on the existing
  `optimize_mpi`, `best_of_mpi`, `get_dpm_mixture_mpi`, `humap_mpi`, and the
  Spark sampler. The search plugs it in at `dmx.search.fit_candidate` (D28).
- Fit the candidates of one search level in parallel across ranks (#384).
  They are independent and their seeds come from the node JSON (D28), so the
  result matches the serial search.
- `scale_out_plan` tool: measure one EM iteration on a shard, extrapolate
  memory and time, and emit an `srun`/`mpirun` or `spark-submit` script plus
  a data-sharding recipe.
- Search on big data: 1.2.1 already searches a subsample above 100,000 rows
  and refits the top candidates (D28). 1.2.4 adds a stratified subsample,
  refits on an engine, and reports how the ranking changed (#251). The agent
  explains this tradeoff.
- New distributed skill, replacing the current "out of scope" boundary in
  the orchestrator skill.

---

## 10. Evaluation

1. **Synthetic ground-truth suite** (`tests/agent_bench/`): generators with a
   planted K, planted field families, planted inter-field dependence, planted
   group-specific weights, and planted anomalies. Metrics: structure recovery,
   held-out LL vs. the `get_dpm_mixture` baseline, and ARI to true clusters.
2. **Real datasets** already in `data/` (search_depth, process_sequences,
   malware, subset_keys, geotweet, embedding).
3. **Agent transcripts** scored with an extended
   `_benchmarks/evaluation-rubric.md` (add: schema correctness,
   search-reasoning quality, explanation faithfulness, export_code runs and
   reproduces).
4. **External baselines (D10):**
   - **One-hot + sklearn** `GaussianMixture`/`BayesianGaussianMixture` on
     standardized, one-hot data. This directly tests the "no one-hot" claim on
     held-out log-likelihood (with a change-of-variables correction back to
     the original scale) and on cluster recovery.
   - **StepMix**, a mixed-data latent class tool in Python, for parity with
     domain-standard tooling.
   - mixle `propose` is run internally to track differentiation, but is not
     part of published claims.
5. **Headline claim to prove:** on the synthetic suite, agent-driven search
   beats `get_dpm_mixture` alone, one-hot GMMs, and StepMix on held-out
   log-likelihood and structure recovery in most cases, with a readable
   rationale.
6. **Evidence added in 1.2.2 (Epic 5.1, D37):** set, sequence, and
   three-block synthetic cases with timings and a win/tie/loss verdict
   (#380); public mixed-type datasets (#381); and a comparison of the agent
   with `structure_search` alone (#385). The tech report (#258) waits on
   these.

---

## 11. Phased delivery (vertical slice first, D9)

Get a working end-to-end agent in front of users first, then deepen it. Real
transcripts drive the search and explore design.

| Release | Scope | Exit criteria |
|---|---|---|
| **1.2: MVP slice** (6–8 wk) | `num_params` (BIC/ICL); quiet `verbose=` logging; pyspark moved to `[spark]`; `Schema` + `load_table`; `dmx-mcp` wrapping existing `optimize`/`best_of`, `get_estimator`/`get_dpm_mixture`, `htsne`/`humap`, and `ranking_depth`; session registry; `export_code`; `summaries`/`aliased` privacy; PNG plots; skills ported to `AGENTS.md`/`.claude/skills`; README repositioning | End-to-end conversation on 3 repo datasets with Claude and one local model; exported code reproduces each fit with the same seed |
| **1.2.1 (planned as 1.3): Diagnostics + search** (5–7 wk) | Per-field LL, residual MI matrix, component health; deterministic beam search over the D4 vocabulary; `SearchReport`; steering arguments; synthetic benchmark suite with sklearn GMM + StepMix baselines | Search beats `get_dpm_mixture` and both external baselines on most synthetic cases; lineage is readable |
| **1.2.2: Search hardening + evidence** | Diagnostics on every grammar node (#359, #362, #365, #360, #363); `Mixture(GaussianBlock)` proposed (#382); keys (#330) and nested sequences (#334) through the tools; open-weight and live search-tool evaluation (#337); expanded synthetic suite, real-data benchmark, agent-value comparison (#380, #381, #385) | The search expands blocks, keys, and trees; results on real data and with an open-weight model are recorded, whatever they show |
| **1.2.3 (planned as 1.4): Queries + explore** (4–5 wk) | `to_spec` first, then `to_graph` from structure nodes; anomalies with per-field blame; posterior parity for the grammar's models; cluster profiles and stability; `marginalize`/`conditional`/`impute` on every grammar node; group comparison, search depth both ways | Each capability demoed through the agent on a repo dataset |
| **1.2.4 (planned as 1.5): Distributed** (3–4 wk) | `Engine` (local/mpi/spark, MPI first); candidates fitted in parallel across ranks; refit on an engine; measured `scale_out_plan`; distributed skill | The same conversation scales a fit to MPI (4+ ranks) with an identical spec |
| **1.3.0 (planned as 2.0): Release** | Deprecation list and warnings; library-first user guide; tech report on structure search with synthetic, real-data, and agent-value results; skills in the wheel | Tagged release; benchmark results published |
| **Research** | `LatentTreeMixture` over 3+ field blocks, and other candidates | Started only where #380 or #381 shows a gap the v1 vocabulary cannot close |

All 1.x releases are additive: existing signatures stay frozen and defaults
keep current behavior (D3). Breaking changes wait for 2.0, which has no date;
1.3.0 only lists and warns about what 2.0 will remove (#256, D37).

### Progress

| Epic | Issue | Status | Delivered |
|---|---|---|---|
| 1. Positioning and packaging (1.2) | #200 | Complete | README and package metadata repositioned around the expert agent (#201); `docs/scope.rst` scope and non-goals page (#202); pyspark moved from core to the `[spark]` and `[distributed]` extras with import guards (#203); `[viz]` and `[agent]` extras plus the shared `dmx.utils.optional` import-guard helper (#204) |
| 2. Engine hardening for scoring and quiet tools (1.2) | #205 | Complete | `num_params()` on every `dmx.stats` distribution, with keyed parameters counted once (#206); `num_params()` on every `dmx.bstats` distribution plus DPM `effective_num_components` / `effective_num_params` (#207); `dmx.utils.scores` with held-out and k-fold log-likelihood, BIC, AIC, and ICL (#208); `verbose=` and `progress_callback` with `dmx.utils.progress` events and per-module DEBUG logging, default output unchanged (#209); seed discipline with `dmx.utils.seeding`, reported seeds, `sampler.seed`, and the `docs/seeds.rst` audit (#210). Also fixed the pylint gate so `examples/` is linted (#270) |
| 3. Tabular ingestion and Schema layer (1.2) | #211 | Complete | Done: `dmx.tabular.Schema` and `FieldSpec` with roles and versioned JSON round-trip (#212); `infer_schema` with `InferenceConfig` thresholds and per-field reasons (#213); candidate families per role with `build_estimator` for `dmx.stats` and `dmx.bstats` (#214); `load_table` and `Table.to_records(schema)` (#215); `Schema.to_estimator` for composite, mixture, and DPM structures, with a documented parity check against `get_estimator` (#216). a 10-table schema-inference corpus (7 synthetic, 3 derived from `data/`) with hand-written expected schemas in `tests/tabular/corpus` (#217). |
| 4. Agent MVP: `dmx-mcp` vertical slice (1.2) | #218 | Complete (2026-12-01) | Done: the `dmx.agent` tool registry and `dmx-mcp` stdio server (#219); the session store with the dataset, schema, and model registry, lineage, and experiment log (#220); tiered privacy and the alias map (#221); data tools (#222); fit tools with seeded splits and registered scores (#223); `embed`, `cluster_summary`, and `search_depth` (#224); `export_code` (#225); skills with one source and generated Claude and Codex copies, `dmx-agent-workflow`, and four playbooks (#226); `dmx chat`, `dmx.agent.Session`, and a notebook of the whole chain (#227); the MVP evaluation kit, with all three conversations completed on Claude Haiku 5.5 and exports that reproduce exactly (#228); user docs (`docs/cli.rst`, `docs/agent.rst`, the README demo) and the `agent` extra fixed to include `umap-learn`. Record: `harness/exec-plans/completed/agent-mvp.md`. Open follow-ups: #330, #333 and #337 (open-weight model run), #334, #336, #338 |
| 5. Diagnostics and structure search (1.2.1, planned as 1.3) | #229 | Complete (2026-12-16) | Done: the synthetic ground-truth suite (#237); `dmx.search` structure nodes and builder (#233); per-field diagnostics (#230), residual dependence (#231), and component health (#232); the beam search with steering (#234); `SearchReport` (#235); `run_structure_search`, `diagnose_model`, `propose_moves`, `residual_dependence` and three playbooks (#236); one-hot sklearn and StepMix baselines (#238); `GaussianBlock` (#367); aliased short names (#371); `export_code` for searched models (#370). 1.3 claim supported: best in 20 of 30 runs, 4 of 6 cases. Record: `harness/exec-plans/completed/diagnostics-search.md`. Open follow-ups: #359, #360, #362, #363, #365, #376 |
| 5.1. Search hardening and evidence (1.2.2) | #386 | Not started | Open: #359, #362, #365, #360, #363, #382, #330, #334, #337, #380, #381, #385. Next unblocked: #359 (per-field diagnostics on every node), #380 (suite expansion), #337 (open-weight run) |
| 6. Model queries and exploration (1.2.3, planned as 1.4) | #239 | Not started | Open: #243, #244, #246, #240, #245, #383, #241, #242, #247 (with #336), #248. Next unblocked: #243 (`to_spec`), #246 (anomalies). Starts after Epic 5.1 |
| 7. Distributed scale-out (1.2.4, planned as 1.5) | #249 | Not started | Open: #250, #384, #251 (with #376), #252, #253, #254. Next unblocked: #250 (`Engine` abstraction) |
| 8. dmx-learn 1.3.0 release (planned as 2.0) | #255 | Not started | Open: #256–#259. Waits on 1.2.4; #258 also waits on #380, #381, #385 |
| 9. Future research: model classes driven by benchmark gaps | #260 | Not started | Open: #261, gated on #380's three-block case. Benchmark gaps from #237 and #238 are recorded in the Epic 5 record |
| Side epic: Fisher-geometry humap | #276 | Complete (2026-11-04) | `seq_fisher_score` across `dmx.stats`/`dmx.bstats` leaves, combinators, and latent families; `humap(representation="fisher")` with local, MPI, and Spark paths and `humap_transform`; benchmark and docs (#277–#292). Plan: `harness/exec-plans/completed/humap-fisher.md`. Follow-ups #312–#319 |
| Legacy: agentic DMX skill system | #71 | Mostly complete | Skills, references, and benchmarks delivered (#72–#95). Open: #96, #97 (benchmark reviews); candidates to fold into #228 |

**Epic 5 exit criteria (section 11, planned for 1.3, released as 1.2.1), status on 2026-12-16:** search beats
`get_dpm_mixture` and both external baselines on most synthetic cases: met under
D31's definition (best held-out LL in 20 of 30 runs, 4 of 6 cases; it loses
`dependent_fields` and ties `anomalies`). Lineage is readable in `SearchReport`.
The search tools have not been run with a live model (TD-52).

**1.2 exit criteria (section 11), status on 2026-12-01:** an end-to-end
conversation on three repo datasets completed with Claude (Haiku 5.5) and the
exported code reproduces each fit with the same seed. The "one local model" half
is not met and is tracked in #337. Release 1.2 ships with that stated in the docs.

Critical path to the 1.2 MVP: #212 → #213/#214 → #215 → #216 → #222 → #223 →
#224/#225 → #226 → #228. In parallel: #219 → #220 → #221.

---

## 12. Decision log (resolved during review, 2026-10-27)

| # | Decision | Resolution |
|---|---|---|
| D1 | Agent host / LLM access | MCP server first; must work with any MCP client, including on-prem/open-weight models. No bundled chat app. |
| D2 | Where model-selection expertise lives | Deterministic code runs the search; the LLM steers through arguments and step-level tools, and explains. |
| D3 | Backward compatibility | 1.x releases are additive with frozen signatures; breaks wait for 2.0. |
| D4 | Multi-latent / block models | v1 composes existing classes (Composite-of-Mixtures, JointMixture, HierarchicalMixture); `LatentTreeMixture` is v2 research. |
| D5 | Packaging | One package; tabular, search and explore in core; `[agent]` extra for MCP. pyspark moves from core to `[spark]`. pandas stays core (already a dependency). Packaging part implemented in Epic 1 (#203, #204); MPI and UMAP stay together in the existing `[optional]` extra. |
| D6 | Plot output | Tidy DataFrames in core; matplotlib in `[viz]`; MCP returns PNG + path + JSON. No Vega-Lite in v1. |
| D7 | Naming | Keep `dmx-learn` / `dmx` / `dmx-mcp` everywhere. |
| D8 | Privacy default | Tiered: `summaries` default, `aliased` opt-in, `full` explicit; enforced in the tool layer. |
| D9 | Sequencing | Vertical slice first (1.2 MVP), then search, queries/explore, distributed. |
| D10 | External baselines | One-hot + sklearn GMM and StepMix are published; mixle is tracked internally only. |
| D11 | Interactive scale target | About 100k rows × 50 fields with a search in about 5 min on a laptop; auto subsample-then-refit above that. |
| D12 | Privacy filter mechanics (#221) | One `PrivacyFilter` is the registry's output filter and error filter. Protected values are string values of fields that a stored schema marks `sensitive` or `id`, plus string fields with more than 20 distinct values; they become `[redacted]` at `summaries` and `aliased`. Numbers are not redacted by value, so aggregates of sensitive numeric fields are shared. `aliased` tokens (`col_N`, `cat_N`) live in `.dmx/aliases.json`. Dict keys `rows`, `sample_rows`, `sample`, `samples`, `records`, `raw_rows`, `head` are reserved for raw rows and dropped below `full`. `ToolRegistry` gained an optional `error_filter` (additive). The `privacy` stamp goes on every filtered result, so on tools with `returns_data=True` |
| D13 | Data tools (#222) | Schemas are immutable and stored by content hash, so `update_schema` returns a new `schema_id` and records `parent_schema_id`; all edits in one call apply or none do. Tools take explicit `dataset_id` and `schema_id` (the store does not link them). `load_table` reads only inside allowed data roots (default: the working directory; `dmx-mcp --data-root`). At `aliased`, `ToolRegistry(argument_resolver=...)` turns tokens in arguments back into real names before the handler runs; the experiment log keeps the tokens. `Schema.set_sensitive` and `Schema.set_optional` added (additive) |
| D14 | Fit tools (#223) | A fit holds out `validation_fraction` (default 0.2) of the rows by a shuffle that depends only on `split_seed` (default: the fit seed), so fits that share data, fraction, and `split_seed` are scored on the same rows. Registered scores: `k`, `num_params`, `n_train`, `n_val`, `train_ll`, `heldout_ll`, `heldout_ll_per_obs`, `bic`, `aic`, `icl`, `val_fraction`, `split_seed`. BIC, AIC, and ICL use the training rows; a DPM is scored on effective components at `0.5 / n`. Non-finite scores are stored as `null` with a warning, because categories unseen in training have zero probability. `compare_models` ranks stored scores, never refits, and reports whether the models are comparable. Tool results never include the model's text (it can hold category values) |
| D15 | Exploration tools (#224) | The tools reuse a registered model and never refit it. A `dpm` model is scored through a pruned view (components with weight at least `0.5 / n`, as `get_dpm_mixture` does), because the unpruned DPM has no posterior or density methods that `humap` or `ranking_depth` accept. Images are drawn with `matplotlib.figure.Figure` (no pyplot, no global backend) and saved as `.dmx/plots/<tool>_<model>[_<seed>].png`; the result carries the data, the `ImageContent`, and `plot_path`. Plots show component numbers, ranks, and weights only, and field names go through `PrivacyFilter.label`; there is no colour-by-field option, because a legend would print category values. `search_depth` ranks target values among a seeded pool by joint log density (proportional to the conditional given the query field) and checks both directions by default |
| D16 | `export_code` (#225) | Registry entries gain an optional `fit_config` (additive; `None` for models registered by hand) holding the structure, `k`, restarts, `max_its`, `delta`, `init_p`, seeds, and split, or the `auto_model` settings; `export_code` renders a script from it plus the schema and dataset location. The script is generated as black-stable text from templates, with the schema as an exploded Python literal (`reason` options dropped, since nothing reads them), and long strings as implicit concatenation. The handler writes the file before the privacy filter runs, so the file has real names, and the filter tokenizes only the returned `code`. Exports go under `.dmx/exports/` with bare file names. Fixed seeds give exactly the registered log-likelihoods in a fresh process on the same machine and package versions (tests cover composite, mixture, dpm, and auto) |
| D17 | Skills port (#226) | The one source of the skills is `skills/src/<name>/` (SKILL.md, `references/`, optional `codex/openai.yaml`), with `skills/manifest.json` giving each skill an audience (`modeler` or `contributor`). `harness/gen_skills.py` writes `.codex/skills/`, `.claude/skills/`, and `skills/dist/AGENTS.md`; each generated file carries a marker and CI runs `--check` (it also fails on stray files, so the generator owns both skill folders). The root `AGENTS.md` stays a hand-written contributor map and is never generated; the agent-agnostic `AGENTS.md` for people who use dmx-learn is `skills/dist/AGENTS.md`, built from `skills/agents.header.md` plus the `modeler` skills. New skill `dmx-agent-workflow` carries the tool workflow and the four MVP playbooks (choosing K, field families, keys, DPM) and the privacy rules and limits; the orchestrator routes to it when `ping` answers, and `dmx-local-modeling` remains the code path. Knowledge-rule evidence cites `skills/src/`, not the generated copies. "Skills reference only things that exist" is `tests/harness/test_skills.py`: tool names and arguments against `default_registry`, `dmx.*` names must import, bare call names must be defined in `src/dmx`, every tool must be documented, and the checker has tests that show it fails. Playbook rules that are only `proposed` (DM-04 to DM-07) are presented as heuristics. |
| D18 | `dmx chat` and `Session` (#227) | `dmx chat <table>` (console script `dmx`, `dmx.agent.cli`) is a launcher only: it writes an `mcpServers` JSON file in the session directory (or passes `-c` overrides to Codex), starts `claude`, `codex`, or `mcphost` with a first message that names the table, and hands over the terminal. It starts the server with the launcher's own interpreter (`python -m dmx.agent.server`, so `dmx.agent.server` gained a `__main__` guard) and sets `--data-root` to the table's folder. `--print-config` supports any other client. `dmx.agent.Session` wraps `SessionStore` and `default_registry` with the same privacy filter and log as the server, and keeps the `summaries` default (a shared notebook is safe unless the author opts in to `full`). Tools are methods that return the data dictionary and raise `ToolError`. The notebook test executes the notebook's code cells in-process rather than through `nbclient`, so no dev dependency was added; it checks that the notebook calls every tool and that the chain runs. |
| D19 | Default embedding (#227 follow-up) | `embed` with `method="humap"` defaults to Fisher-score features (`representation="fisher"`), the 2.0 candidate from the Fisher humap epic (#276). If a component family has no Fisher score (TD-03 to TD-05), it falls back to UMAP on posterior features and reports `representation` and `fallback` in the result. An explicit `representation="fisher"` that is unavailable is a `ToolError`, not a silent switch. `htsne` stays posterior-only. The change is to an unreleased tool, so it does not break D3. |
| D20 | MVP evaluation (#228) | The evaluation is scripted: `_benchmarks/mvp_eval/conversations.json` holds three conversations (`search_depth`, `subset_keys`, and `malware` at the `aliased` level) of three fixed user turns each. `run_eval.py` plays them through `claude -p` in a scratch directory that holds only `.claude/skills` and allows only the `Skill` tool and `mcp__dmx__*`, with a fresh `dmx-mcp` session per conversation. `evalkit.py` scores each run from the transcript and the session directory, with no model in the loop: schema correctness, export reproducibility (the script is run and compared with the registered scores), privacy (no protected value or aliased column name visible), and faithfulness (every number in the final answer comes from a tool result). "Completed" means finished, all required tools called, a composite baseline and a latent primary fit, and a reproducing export. Quality is judged separately through rubric dimensions 7 to 10 and the `manual` block. `data/process_sequences` is replaced by `subset_keys` because its nested pair field is ignored by schema inference (TD-43). Claude runs use Haiku 5.5 only, to keep cost low (about $0.08 for all three). The open-weight local-model run is deferred (#333). |
| D21 | `agent` extra includes `umap-learn` (1.2 close-out) | `embed` imports `dmx.utils.humap`, which imports `umap` at module level, and the registry builds `embed` whenever a session exists. With `pip install "dmx-learn[agent]"` alone (the extra had `mcp` and `matplotlib`), `dmx-mcp` and `Session` failed to start with `ModuleNotFoundError: umap`. The development environment has every extra, so no test saw it. The `agent` extra now lists `umap-learn`, `poetry.lock` was regenerated (markers, the extras line, and the content hash; an unused duplicate `idna` entry for the docs group went with it), and `tests/agent/test_extras.py` hides `torch`, `mpi4py`, and `pyspark` and builds a session. Additive (D3). |
| D22 | How Epic 4 is closed (1.2 close-out) | The roadmap and its issue specs stay in `exec-plans/active/` because they still drive Epics 5 to 9; moving them would hide open epics. This is the rule `harness/check_issue_refs.py` states when other epics are open: move the epic from `epics` to `completed_epics` and update the Progress table. The epic's own record is `exec-plans/completed/agent-mvp.md` (as for the Fisher humap epic). The roadmap files move when the last epic closes. |
| D23 | Epic 5 order and structure-recovery metric (#237) | Epic 5 lands in the order in `exec-plans/completed/diagnostics-search.md` (#237, #233, #230 to #232, #234, #235, #236, #238), which differs from the epic body's listed order only to put the planted-data generators first. Structure recovery is `0.5 * k_score + 0.5 * partition_score` in `[0, 1]`: `k_score = max(0, 1 - abs(K_hat - K_true) / K_true)`, and `partition_score` is the pair-counting F1 of the recovered field blocks against the planted blocks (omitted, so the score is `k_score`, when a case or method has no blocks). Exact-match flags are reported beside it, because exact match alone is too coarse to compare #234 with #238. Defined in `_benchmarks/evaluation-rubric.md`. |
| D24 | Structure grammar and builder (#233) | `dmx.search.structure` holds frozen-dataclass nodes (`Composite`, `Mixture`, `Blocks`, `Coupled`, `Hierarchical`, `Keyed`, `TreeOverFields`, `Sequence`) with a `type` tag and a JSON form `{"version": 1, "node": ...}` (`STRUCTURE_VERSION`); `dmx.search.build` has `build_estimator(schema, node)` and `node_records(table, schema, node)`. Per-field estimators and values come from `dmx.tabular`, so there is no forked logic. An unsupported node/field pair raises `StructureError` (a `SchemaError`), never a fallback. `Hierarchical` applies to one collection field only, because `HierarchicalMixtureEstimator` models a record as a sequence of items; flat nested latent classes use `Mixture(Mixture(...))` instead. `Keyed` keeps its group labels in the node and shares components through a mixture key. Backend is `dmx.stats` only; bstats/DPM stay with `Schema.to_estimator`. |
| D25 | Per-field diagnostics (#230) | `dmx.search.field_diagnostics.diagnose_fields` supports `Composite` and `Mixture(Composite)` (other nodes raise `StructureError`; the rest wait for #234). Each field's held-out marginal log-likelihood inside the fitted structure (`model_ll`) is reported as evidence only. The baseline for a swap is the single-field k-fold fit of the field's *current* family, on the same folds, because a mixture marginal is more flexible than one family and would mask a wrong family. A swap is suggested when the best candidate's gain is at least `MIN_GAIN = 0.05` nats per observation and its paired per-fold t statistic is at least `MIN_Z = 3.0` (about a 4% chance level with five folds; both are arguments). A `continuous` field also tries the `positive_continuous` families and the reverse, because the role table puts `LogGaussian` under `positive_continuous`; the suggestion carries the role. One seed fixes the folds, and each fold's fit takes a child seed from one `RandomState`, so the same seed gives the same result. Knowledge rule DM-01 stays `proposed`: it speaks of inside-model versus alone, and this diagnostic uses the current family alone as the baseline. |
| D26 | Residual dependence (#231) | `dmx.search.residual_dependence` supports `Composite` and `Mixture(Composite)` (other nodes raise `StructureError`, #362). MI is plug-in, in nats, on discrete codes from the record values the model consumes and samples, with one mapping fitted on the data and applied to the model samples: numeric fields take their values if there are at most `MAX_BINS = 5` distinct ones, else equal-frequency bins with unique quantile edges; categorical fields keep the `MAX_SYMBOLS - 1 = 7` most frequent labels plus `other`; set, sequence and text fields are reduced to their size (content dependence is not seen, TD-50, #363); `None` is its own symbol. The model-implied MI and the noise floor come from a parametric bootstrap: `REPS = 20` samples of `n` rows (the data's size, so the plug-in bias matches and cancels in the gap) are drawn from the fitted model, `model_mi` is their mean and `floor` is `NOISE_Z = 3` times their standard deviation. A pair is flagged when its gap exceeds the floor and `MIN_GAP = 0.01` nats. MI is in-sample, because it diagnoses the fitted structure; #230's held-out scores answer a different question. On the planted case, a Composite flags all three dependent pairs on every one of six seeds, `Mixture(Composite, 3)` flags none, and 90 pair tests on independent fields flagged none. One seed derives the fit and each sample. Knowledge rules DM-02 and DM-03 stay `proposed`: the tests show the diagnostic works, not that the move improves a model (#234). |
| D27 | Component health (#232) | `dmx.search.component_health.diagnose_components` supports `Mixture(Composite)` (other nodes raise `StructureError`, #365) and is in-sample, like D26. KL between components is family-generic Monte Carlo: a `Composite` component factorizes, so the KL is the sum over fields of `mean(log f_k - log f_l)` on `N_SAMPLES = 2000` draws from the field distribution of component `k`, using only `sampler` and `seq_log_density`. The same draws give the component-field mutual information `sum_k w_k mean(log f_k - log m)`. Thresholds (named constants, arguments): near-empty weight below `MIN_WEIGHT = 0.05`; duplicate when symmetric KL is below `DUP_KL = 2.0` nats; irrelevant field when MI is below `IRRELEVANT_MI = 0.05` nats; ambiguous when more than `AMBIGUOUS_FRAC = 0.15` of rows have a largest posterior below `AMBIGUOUS_P = 0.8`. Group-weight divergence is `KL(group mean posterior || pooled)` per group and size-weighted in total (the soft mutual information of group and component), with a floor of the mean plus `NOISE_Z = 3` standard deviations over `REPS = 200` label permutations, and `MIN_GROUP_DIV = 0.01` nats. Evidence on the #237 cases (seed 0, several fit seeds): K=3 on `planted_k` has weights above 0.3, closest-pair KL near 22, MI of 0.23 to 1.0 and 0.015 ambiguous rows, and fires nothing; K=5 has a closest pair near 1.9; the 3% outliers of `anomalies` take a component of weight 0.029; the `redundant_field` noise field has MI 0.001 (0.034 at K=5), so only it is flagged; the means of `planted_k` one standard deviation apart give 0.20 ambiguous rows; on `group_weights` the total divergence is 0.245 against a floor near 0.007 and the group matching the pooled weights is not flagged, while shuffled labels give 5e-5. One seed derives the fit, every draw and every permutation. Knowledge rules are not promoted: the tests show the diagnostics work, not that the moves they suggest improve a model (#234). |
| D28 | Beam search driver (#234) | `dmx.search.structure_search` runs a deterministic beam search; `fit.py` holds the one fitting function (`fit_candidate`, so the `Engine` of #250 swaps in one place), `moves.py` the move table and `SearchSteering`, `beam.py` the loop and `SearchResult`. Candidates are `(schema, node)` pairs, because a family swap changes the schema. Roots are `Composite` and `Mixture(Composite)` at `K = 2, 4, 8` (a doubling ladder inside `k_range`) plus any `start_nodes`; each level expands the best `beam_width = 3` candidates and keeps the best `beam_width` of old and new, until nothing new is proposed, `max_depth = 4`, `max_fits = 40` or `time_budget`. Moves come from the diagnostics (roadmap 6.3): `swap_family` from `diagnose_fields` suggestions; `change_k` to `K` minus the near-empty and duplicate components (and `K - 1`) from `diagnose_components`, and `K + 1` when the posterior is ambiguous; `drop_field` moves all irrelevant fields into `Blocks((Mixture(rest), Composite(irrelevant)))`; `split_blocks` puts each group of fields linked by flagged residual pairs (at most 2 groups) in `Mixture(Composite(group), K)` beside the rest, and `tree_edge` does the same with `TreeOverFields` when every field is `IntegerCategorical` with `min_val` 0; `keyed_sharing` wraps the mixture in `Keyed` when group-weight divergence is flagged for a `group_key` field. Neighbors `K - 1` and `K + 1` are also tried for every mixture although no diagnostic proposes them: the root ladder is coarse and without them the search stopped at K=4 on K=3 data. A move the builder rejects goes to `result.skipped`, never a substitute. Only `Composite` and `Mixture(Composite)` have diagnostics (#359, #362, #365), so other candidates are scored but are leaves. Objective: k-fold held-out log-likelihood per row (`k_folds = 3`, every candidate on the same folds); BIC, AIC and ICL are options, and a candidate that cannot be scored (ICL without a latent class) is kept as `unscorable` with its reason. The winner follows the one-standard-error rule: among candidates within one fold standard error of the best, the fewest parameters wins. Seeds: a candidate's seed is the first 31 bits of `sha256(search_seed | stage | node JSON | families)`, and each diagnostic's seed derives from the parent's key and a label, so results do not depend on visit order and the same seed gives the same path. `max_fits` (candidates fitted) is the deterministic budget; `time_budget` is wall-clock and the one place a run can differ. Diagnostics' internal fits are not counted in `max_fits`. D11: above `SCALE_ROWS = 100,000` rows the search runs on a seeded subsample of `SUBSAMPLE_ROWS = 20,000` and refits the best `REFIT_TOP = 3` on all rows, warm-started from the subsample fit (`prev_estimate`); this is the only warm start, because every other move changes the structure and has no model to start from (the issue named `init_estimator`, which does not warm start a different structure). Pinned moves are expressed as `start_nodes` and `fixed_families`. Evidence (full run, 5 seeds, n_train 1000, 6 cases, `_benchmarks/synthetic_suite/`): on the planted structure the search recovers K on `planted_k` (all seeds), the LogGaussian swap, the noise field's removal and the group-keyed structure when the schema is set up as the test does (wrong-family start, `group_key` role); on `dependent_fields` it finds the block but uses 7 components for the pair (K_hat 7 on all five seeds), since no family in the grammar is a full-covariance Gaussian. Against `get_dpm_mixture` it has higher held-out LL on 23 of 30 runs, mean structure score 0.82 against 0.47 and K exact in 0.67 against 0.33 of runs. This is a first reading on the in-house cases, not the exit claim (#238 compares with the external baselines). Knowledge rules DM-01 to DM-07 are not promoted: the tests show the moves land on the planted structure, not that each move beats its parent. |
| D29 | SearchReport (#235) | `dmx.search.report.SearchReport.from_result(result, ci_level=0.95)` renders a `SearchResult` as a leaderboard, a lineage tree, a rationale, warnings, and `to_dict`/`to_json`/`to_markdown` (version `dmx.search.report/1`, no NaN in JSON, no wall-clock time in the Markdown so it is repeatable). It runs no fits and draws no random numbers, so it has no seed of its own and reports the search seed. The leaderboard is the last stage (the refits after a subsample), best score first; the interval is `score +/- t(1 - (1 - level)/2, folds - 1) * se` with `se` the standard error of the per-row fold scores (the one the one-standard-error rule uses), and it is `n/a` with fewer than two folds or for BIC, AIC and ICL. `comparable` is false, and the Markdown says so under "Warnings", when leaderboard candidates model different field sets or were scored on different row counts (TD-46: an agent must not have to find this in a separate field). Other warnings: unscorable candidates with reasons, a subsample, and a stop by a budget. The lineage lists every candidate under its parent with the move, its description, the trigger (`diagnostic` and numbers) and the score change; the selected path and the skipped moves are marked. The report holds field names, family names and numbers only; a `Keyed` node's group labels are data values, so labels show their count. Registration: `dmx.search` does not know the session; `dmx.agent.store.SessionStore.add_report` takes any object with `to_dict()` and `to_markdown()` and writes `reports/rep_NNN.json` and `.md` (the directory is added on open, so the session format number stays), with `load_report`, `report_markdown` and `list_reports`. #236 calls it and passes anything it returns to a model through the privacy filter (D8). |
| D30 | Agent search tools (#236) | `dmx.agent.search_tools` registers `run_structure_search`, `diagnose_model`, `propose_moves` and `residual_dependence` (17 tools in all). The tools wrap `dmx.search` and decide nothing (D2); each takes a `seed`, draws one when it is omitted, derives the seed of each diagnostic from it with `derive_seed`, and reports it. Registration (D29's open question): the tool, not `dmx.search`, registers. `run_structure_search` stores the report (`SessionStore.add_report`), the winning schema (`add_schema`: a family swap changes it) and the winning model (`add_model`), whose `fit_config` holds `tool`, the seed, the report id, the steering, and the winning node as JSON (`Node.to_dict`). The diagnostics find a model's structure from that node; for a `fit_model` model they map `structure` `composite` to `Composite()` and `mixture` with `k` to `Mixture(Composite(), k)`. Any other model (a DPM, `auto_model`, a search winner with blocks, keys or a tree) is refused with a message that names the supported shapes (#359, #362, #365 track the rest); `propose_moves` on such a node returns no moves and the reason. A searched model's stored scores are cross-validated on all rows (`val_fraction` 0, no `split_seed`), so `compare_models` marks them not comparable with a `fit_model` split rather than ranking them silently; `k` is the largest mixture in the winning node. The exploration tools read a searched model's records through its node (`model_records`). `export_code` first refused a searched model with a clear error; #370 made it export (D34). Keys: the keys playbook does not wait on #330 for its content, but it promises nothing beyond the `keyed_sharing` move the search tries, which the report shows and `forbid` can turn off; setting keys by hand waits on #330. Tool output goes through the privacy filter (D8); the residual dependence heatmap labels its axes with `PrivacyFilter.label`. The playbooks (missing dependence, reading a report, steering) cite only what the tools return. |
| D31 | External baselines and the 1.3 claim (#238) | `tests/agent_bench/baselines.py` runs three baselines on the suite, outside `src/dmx`, with `scikit-learn` and `stepmix` from `_benchmarks/requirements-baselines.txt` (not a poetry group, so `poetry.lock` and CI's extras are untouched; they are not in `METHODS`). `onehot_gmm` and `onehot_bgmm` use sklearn on standardized data: string fields become dummies with the last level dropped, counts and floats stay numeric (no log transform), K by BIC over 1..10 (GMM) or a Dirichlet-process prior with weights above 0.01 (BGMM). Held-out LL is mapped back by the change of variables `log p(x) = log q(z) - sum log std_j`, and discrete columns (counts, dummies) get seeded `U[0,1)` noise so the value estimates a lower bound on the discrete log-likelihood (Jensen). The plan proposed unit-width bins without noise; the noise replaced it because a bare density lets a component collapse on a dummy column and inflate the LL. `stepmix` uses `gaussian_full` over continuous fields and `categorical` over strings and counts (no Poisson in StepMix), K by BIC, and its `score` is already on the original scale. All use one seed. The headline: a *win* is a (case, seed) run where `structure_search` has the highest held-out LL of all methods (ties are not wins); a case is won with more than half of its seeds; the claim is supported if more than half of the cases are won. `python -m tests.agent_bench.report` writes `_benchmarks/synthetic_suite/baselines.md` with the verdict generated from the counts. Observed (5 seeds, n_train 1000, 6 cases): best in 19 of 30 runs, 4 of 6 cases won, so the claim is supported under this definition. It beats `get_dpm_mixture` in 23 of 30 runs, both sklearn baselines in 30 of 30 and StepMix in 21 of 30. It loses `dependent_fields` (StepMix's full-covariance Gaussian fits the pair with one component, where the search needs 7, #367) and `anomalies` (a tie within 0.01 nats on the mean). Margins over StepMix and `get_dpm_mixture` on `planted_k` and `redundant_field` are small (0.03 and 0.005 nats). Limits: in-house cases, one generator family per case, the sklearn rows are approximate, and baselines have no field blocks, so their structure score is K alone. |
| D32 | Multivariate Gaussian block node (#367) | `dmx.search.GaussianBlock(fields)` is a leaf node over two or more `Gaussian`, non-optional fields; it builds `MultivariateGaussianEstimator(dim)` and its record is a float vector. Any other family or an optional field raises `StructureError` (no fallback, D24), so a `LogGaussian` field is swapped first. It has no smoothing, since the estimator has no data-free prior. The JSON version stays 1: adding a node type is additive and old JSON still reads. `split_blocks` proposes it for a flagged block whose fields are all `Gaussian`, beside the mixture-of-independents block, and with the rest of the fields independent (`Composite`) as well as in the mixture when the parent is a `Mixture`: with only the mixture rest, the search kept a 2-component mixture on the independent `cat` field, which is not K=1. The one-standard-error rule picks the fewest parameters among near-ties. It supersedes D28's "K_hat 7" on `dependent_fields`: the search now returns the block as one component on all five seeds (regenerated: held-out LL higher than `get_dpm_mixture` on 25 of 30 runs, up from 23; structure score 0.90 against 0.47; K exact in 0.83 against 0.33 of runs; D31's win rate against all methods went from 19 to 20 of 30 runs, still 4 of 6 cases). `Mixture(GaussianBlock)` is expressible but nothing proposes it yet. |
| D33 | Short column names at the aliased level (#371) | `Replacer(mapping, inline_short)` also replaces the named keys shorter than `MIN_SUBSTRING_LEN` inside strings, as whole words; `AliasMap.short_columns()` lists the column names, and `PrivacyFilter` passes them for `aliased` only. A match is skipped beside a slash or backslash, after a `.`, or before `=` (paths, attributes, `k=3`). Building the text from aliased names in the tool layer was rejected: the text comes from `dmx.search` (labels, reports, rationale, move descriptions), which cannot import `dmx.agent`, and from many places. Privacy is chosen over prose: a column named `id` also rewrites the word "id" in tool text. Not covered: a short name with no letter or underscore (`1`), still whole-string only, and short category values, which the issue does not name. |
| D34 | `export_code` for searched models (#370) | The script for a model from `run_structure_search` is the one candidate that won, not the search: it loads the data, applies the winning schema (`entry.schema_id`, which a family swap changes), builds the winning node from its JSON (`Node.from_dict`, so blocks, keys and trees export) and calls `dmx.search.fit_candidate` with the model's seed (`entry.seed`), the objective, `k_folds` and `max_its` from `fit_config["steering"]`, and `fold_seed=derive_seed(SEARCH_SEED, "folds")`. The issue named `build_estimator` and `node_records`; `fit_candidate` calls both, and spelling out its seed derivation (`derive_seed(seed, "all")`, the folds) in generated text would break silently if D28 changes, so the script uses the one fitting function. It prints `train_ll` (on the node's records, equal to the stored one), `heldout_ll` (`null`, no validation split) and `search_score` (the cross-validated score); `expected` in the tool result gains `search_score` for a searched model only (D3). The search is not rerun, so `time_budget`, the subsample and the report are not reproduced. `fit_config` gains `stage`. A winner of the `refit` stage (a search above 100,000 rows) warm-starts from its subsample fit, which the script cannot recreate, so `export_code` refuses it and names the report rather than write a script whose numbers differ (#376). |
| D35 | How Epic 5 is closed (1.3 close-out) | Same rule as D22: the roadmap and its issue specs stay in `exec-plans/active/` because Epics 6 to 9 still use them; `#229` moves from `epics` to `completed_epics`, and the epic's record is `exec-plans/completed/diagnostics-search.md` (its working plan, rewritten as a record). The six open follow-ups (#359, #360, #362, #363, #365, #376) stay open and are not sub-issues of #229, because none blocks the exit criterion. The 1.3 claim is reported as observed (20 of 30 runs, 4 of 6 cases) with the two lost cases named. A live-model run of the search tools was not done; it is TD-52, owned by #337. User-facing release notes are `docs/whats_new.rst`, which keeps the 1.2 section and adds 1.3 above it. |
| D36 | Epic 5 ships as 1.2.1 (1.2.1 release prep) | The release that carries Epic 5 is numbered 1.2.1, not 1.3, because every change is additive (D3) and nothing a 1.2.0 user relies on changes. Users see 1.2.1 in `pyproject.toml`, `docs/conf.py`, `CHANGELOG.md`, `docs/whats_new.rst`, and the README. The roadmap keeps the rows for 1.4 and 1.5 as planned; the number 1.3 is unused until a later release takes it. Names that said "1.3" (the "1.3 claim", `Unreleased (1.3)`) now say "search claim" or 1.2.1. The branch name `develop-1.3`, the GitHub issue titles (#229 still says v1.3), and the decision rows above keep the old name, because they are history. The release also stops tracking `doc_v1.1.1.pdf` at the repository root. The docs PDF for a release is built from the Sphinx sources and attached to the GitHub release as `doc_vX.Y.Z.pdf`, as for 1.2.0; it is not committed and not in the sdist or wheel (`CONTRIBUTING.md`, "Releasing"). |
| D37 | 1.2.x replan (2026-12-17) | Releases follow D36's numbering: additive work ships as 1.2.x patch releases, so Epic 6 is 1.2.3 and Epic 7 is 1.2.4, and the consolidation release (Epic 8, #255) is 1.3.0. 1.3.0 is additive too: #256 became a deprecation list with warnings, and removals wait for a 2.0 with no date. GitHub milestones `v1.2.2`, `v1.2.3`, `v1.2.4`, and `v1.3.0` hold each release's issues. A new Epic 5.1 (#386, 1.2.2) comes first, because a review of Epic 5's results found three gaps under later claims. (1) The search is shallow: only `Composite` and `Mixture(Composite)` are diagnosed, so a candidate with blocks, keys, or a tree is a dead end. #359, #362, #365, #360, and #363 move from follow-ups into the epic, with #382 (`Mixture(GaussianBlock)`). (2) The evidence is thin. Six in-house cases, all drawn from the model class searched. No set or sequence field, where avoiding one-hot encoding matters most. The `group_weights` baselines never see the group column. Ties are counted as losses (`dependent_fields` is an exact tie with StepMix). No timings. No real data. These are #380 and #381. (3) The agent part is the least tested: the search tools never ran with a live model (TD-52), no open-weight model has run (D1, #337), and nothing measures what the agent adds over `structure_search` alone (#385). Keys (#330) and nested sequences (#334) join because they block the flagship datasets. Epic 6 is reordered around the structure grammar. `to_spec` comes first, because Epic 7's identical-spec check and `export_report` need it. `to_graph`, `marginalize`, and `conditional` work on `dmx.search` nodes, not only hand-built composites and mixtures (#241 renamed). Posterior parity is narrowed to the grammar's models. Cluster stability (#383), listed in section 6.1 but not delivered, is added. #336 folds into #247. Epic 7 is narrowed. MPI first and Spark second; `torch_stats` leaves the `Engine` (#250 renamed), because it covers a subset of families and is not on the distributed sufficient-statistics path. Parallel candidate fits across ranks are added (#384). #251 is rescoped (renamed), because D28 already ships subsample-then-refit, and it absorbs #376. `scale_out_plan` measures before it estimates. Epic 8: the user guide is library first, with the agent as a layer (#257 renamed). The tech report waits on #380, #381, and #385. #259 ships the skills in the wheel (TD-40). Epic 9 is a research track with no release, started only where #380 or #381 shows a gap (#261 gated on the three-block case). New issues #380 to #385 are source issues 54 to 59 in the issue specs. #333 duplicates #337 and stays open until #337 closes. Issue and epic titles were updated on GitHub to match the specs. #229 keeps "v1.3" as history (D36). |
