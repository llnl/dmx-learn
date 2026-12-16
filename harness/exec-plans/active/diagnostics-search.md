---
status: active
kind: exec-plan
epic: "#229"
plan: harness/exec-plans/active/expert-agent.md
issues_file: harness/exec-plans/active/expert-agent-issues.md
updated: 2026-12-16
---

# Epic 5: Diagnostics and structure search (1.3), exec plan

Epic #229, release 1.3. The product plan is the roadmap
(`harness/exec-plans/active/expert-agent.md`, sections 6, 10, and 11; decisions
D2, D4, D10, D11). The issue specs are in
`harness/exec-plans/active/expert-agent-issues.md` (headings "Issue 26" to
"Issue 34"; the map is `harness/generated/issue-map.md`). This file is the
working plan: the order, what each pull request must touch, and what is left.
Update it in every Epic 5 PR (rule 3 in `harness/PLANS.md`).

## Goal and exit criteria

Model selection moves beyond `get_estimator`/`get_dpm_mixture`: diagnostics say
what is wrong with a fitted model, a deterministic search acts on them, and the
agent can run and explain the search. The 1.3 exit criterion (roadmap section
11) is:

> Search beats `get_dpm_mixture` and both external baselines on most synthetic
> cases; lineage is readable.

The headline claim is reported with the observed win rate, whatever it is
(#238). If it is not true, the report says so and the gap feeds #261.

## Status

| Issue | Slug | Depends on | Status | PR |
|---|---|---|---|---|
| #230 Per-field fit diagnostics and family-swap suggestions | `diag-per-field` | #208, #214 (done) | Done | #361 |
| #231 Residual dependence matrix | `diag-residual-mi` | #215 (done) | Done | #364 |
| #232 Component health diagnostics | `diag-component-health` | #208 (done) | Done | #366 |
| #233 Structure grammar and candidate builder | `search-structure-grammar` | #216 (done) | Done | #358 |
| #234 Beam search driver | `search-beam-driver` | #230 to #233; acceptance also needs #237 | Done | #368 |
| #235 SearchReport | `search-report` | #234 | Done | #369 |
| #236 Agent tools and playbooks | `agent-search-tools` | #226 (done), #235 | Done | #372 |
| #237 Synthetic ground-truth suite | `bench-synthetic-suite` | none | Done | #357 |
| #238 External baselines | `bench-external-baselines` | #237 | Done | #373 |

Follow-ups found during the epic are sub-issues of #229 and close before it
does. They are done in this order (#367 before #370, so the export handles the
new node):

| Issue | Slug | Depends on | Status | PR |
|---|---|---|---|---|
| #367 Multivariate Gaussian block node | `search-mvn-block` | #234 (done) | Done | #374 |
| #371 Aliased privacy level and short column names (TD-51) | `alias-short-names` | #236 (done) | In review | #375 |
| #370 `export_code` for `run_structure_search` models | `export-searched-model` | #236 (done), #367 (done) | In review | none yet |
| #376 `export_code` for winners refit after a subsampled search | `export-refit-winner` | #370 | Not started | none |

Every dependency outside this epic is already closed. #230 to #238 are done, so
only the follow-ups and the close-out PR are left (see "Closing the epic"). It also needs the
live-model run for #236 (see "Follow-ups").
The roadmap's Progress table named only #237 as next; the others were also free.

## Order

The epic body says to land in listed order unless a dependency changes. The
listed order is valid, but this order shortens the critical path and puts the
planted-data generators in place before anything needs them:

1. **#237** first. It has no dependencies, and its generators give #230 to #232
   planted cases for their acceptance tests and #234 its recovery test. Keep the
   first PR to the generators, metrics, and the `get_dpm_mixture` baseline row.
   The search-driver row is added by #234.
2. **#233** next. It is the largest unblocked piece and the only structural
   dependency of #234 that is not a diagnostic. It also creates the `dmx.search`
   package (see "Package setup").
3. **#230, #231, #232** in any order, or in parallel. They are independent.
4. **#234**, once #230 to #233 and #237 have landed.
5. **#235**, then **#236**.
6. **#238** after #237. It can run in parallel with #234 to #236, but the final
   report needs the driver, so it closes last.

```
#237 ─────────────┬──────────────► #234 ─► #235 ─► #236
#233 ─────────────┤                  ▲
#230 ─┐           │                  │
#231 ─┼───────────┘ (diagnostics) ───┘
#232 ─┘
#237 ─► #238 (report needs #234 to include the search row)
```

Recording this order is a decision. Add it to the roadmap's decision log as the
next free D-number in the first Epic 5 PR (rule 3 in `harness/PLANS.md`).

## Package setup (first PR that adds code under `dmx.search`)

The roadmap's Layer 2 is `dmx.search`, and `ARCHITECTURE.md` and
`harness/check_imports.py` already reserve it. Whichever PR lands first (#233
is the likely one) does the one-time setup:

- Create `src/dmx/search/` with an `__init__.py`.
- In `harness/check_imports.py`, remove `search` from `FUTURE_LAYERS` and update
  the module docstring. `LAYERS["search"]` is already `("dmx.search.*",)`.
  Search may import `dmx.stats`, `dmx.bstats`, `dmx.utils`, and `dmx.tabular`;
  it must **not** import `dmx.agent`. Run `python harness/check_imports.py`.
- Update `ARCHITECTURE.md`: change the Layer 2 line from "planned" to the state
  it is in, and the "where does a new thing go" table row for scoring helpers.
- Add `tests/search/` (it mirrors `src/dmx`) and add it to the CI test set in
  `.github/workflows/test.yml` and to the "CI set" command in `AGENTS.md`.
- Keep `dmx.search` free of optional extras at module level (golden rule 6).
  Heatmaps (#231) import matplotlib lazily through `dmx.utils.optional`.

#237 puts its generators under `tests/agent_bench/` (the roadmap's path). Add
that directory to the CI set too, for the fast subset only. The full offline
run is a script, not a test (see #237 below).

## Definition of done for every Epic 5 PR

Each issue is one PR, branched from the issue's "Suggested branch slug", with
`#NNN` in the title and commit messages. A PR is done when all of these hold:

- Acceptance criteria in the issue are tested, not only claimed. Name the test in
  the PR description.
- Gates pass on the touched files: `pytest`, `black --check`, `isort --check`,
  `mypy --explicit-package-bases src/dmx`, `pylint --fail-under=10`,
  `pydocstyle`. For docs, `sphinx-build -W`.
- Golden rules hold: every stochastic entry point takes a seed and reports it
  (`dmx.utils.seeding`; the same seed gives the same result); no `print`
  (`verbose=` and `progress_callback`); no one-hot inside dmx; additive only (D3).
- Docs: a Sphinx page or section under `docs/` for any public API, and a line in
  `CHANGELOG.md` under "Unreleased (1.3)" (create the section in the first PR).
- Harness: this plan's Status table updated and `updated:` bumped; if you touched
  a plan, the tracker, or anything under `harness/`, run
  `python harness/lint_plans.py && python harness/check_links.py`. New debt gets
  a `TD-NN` row with an owner.
- Follow-ups are new issues, not a broader PR (epic note). Record them in the
  "Follow-ups" section below.

## Work items

Module names below are proposals; the owning PR may choose different ones and
should record the choice here.

Chosen in #233: `src/dmx/search/structure.py` (nodes and JSON, D24),
`src/dmx/search/build.py` (`build_estimator`, `node_records`, `node_fields`),
`tests/search/`. #234 imports the nodes and the builder; moves are functions from
one node to another.

Chosen in #230: `src/dmx/search/field_diagnostics.py` (`diagnose_fields`, D25).
#234 turns `FieldDiagnostics.suggestions` into family-swap moves.

Chosen in #231: `src/dmx/search/residual_dependence.py` (`residual_dependence`,
D26). #234 turns `ResidualDependence.flagged` into tree-edge and block moves.
The shared `composite_of` helper in `build.py` checks the supported node shape.

Chosen in #232: `src/dmx/search/component_health.py` (`diagnose_components`,
D27). #234 turns `ComponentHealth.empty`, `.duplicates` and `.irrelevant` into
change-K and drop-field moves.

Chosen in #234: `src/dmx/search/fit.py` (`fit_candidate`, the one fitting
function), `src/dmx/search/moves.py` (`propose_moves`, `SearchSteering`) and
`src/dmx/search/beam.py` (`structure_search`, `SearchResult`, `Candidate`), D28.
#235 renders `SearchResult` (candidates with parent, move, trigger, score, fold
log-likelihoods and standard error); `dmx.search` keeps the registration out of
the result, so the agent tool (#236) registers it. The suite's `methods` registry
gains a `structure_search` row.

Chosen in #235: `src/dmx/search/report.py` (`SearchReport`, D29) and
`SessionStore.add_report`, `load_report`, `report_markdown` and `list_reports` in
`src/dmx/agent/store.py`. #236's `run_structure_search` builds the report from the
result, registers it with the store, and passes what it returns through the
privacy filter.

Chosen in #238: `tests/agent_bench/baselines.py` (`onehot_gmm`, `onehot_bgmm`,
`stepmix_baseline`, `external_methods`), `tests/agent_bench/report.py` (the one
command, `WinSummary`, `headline`), `_benchmarks/requirements-baselines.txt`, D31.

Chosen in #236: `src/dmx/agent/search_tools.py` (`register_search_tools`,
`model_records`), D30. The four tools are `run_structure_search`,
`diagnose_model`, `propose_moves` and `residual_dependence`; the winning model's
`fit_config` holds its node, which is how the diagnostics find a model's
structure. The playbooks are `playbook-missing-dependence.md`,
`playbook-search-report.md` and `playbook-steering-search.md` under
`skills/src/dmx-agent-workflow/references/`.

Chosen in #367: `GaussianBlock` in `src/dmx/search/structure.py` (a leaf over
`Gaussian` fields), built in `build.py` and proposed by `split_blocks` in
`moves.py`, D32.

Chosen in #370: `render_script` in `src/dmx/agent/export_tools.py` renders a searched
model with `_render_search`, and `fit_config` gains `stage`, D34.

Chosen in #371: `Replacer(inline_short=...)` and `AliasMap.short_columns()` in
`src/dmx/agent/aliases.py`, wired in `PrivacyFilter`, D33. TD-51 is resolved.

### #237 Synthetic ground-truth benchmark suite

- **Deliver:** generators in `tests/agent_bench/` with planted K, field families,
  inter-field dependence, group-specific weights, and anomalies; metrics for
  structure recovery, held-out LL, and adjusted Rand index; a fast CI subset and
  a full offline run; a results table.
- **Why first:** the planted cases are shared fixtures for #230 to #232, the
  recovery acceptance test in #234, and the baselines in #238.
- **Decide:** what "structure recovery" means as a number (for example, exact
  match of the block partition and of K, with partial credit), because #234 and
  #238 both report it. Write the definition in the PR and in
  `_benchmarks/evaluation-rubric.md`.
- **Watch:** the fast subset must be fast enough for the CI set (seconds per
  case); keep generators seeded and deterministic. TD-32 (a categorical value
  seen only in held-out rows gives `-inf`) can break held-out LL on
  high-cardinality fields, so avoid or handle it in the generators.
- **Docs/harness:** `_benchmarks/` README entry; resolves part of TD-38.

### #233 Structure grammar and candidate builder

- **Deliver:** serializable structure nodes (Composite, Mixture_K, Hierarchical,
  independent blocks, coupled two-block `JointMixtureDistribution`, Keyed
  sharing, ICL tree over fields, Sequence/HMM) and a builder from `Schema` plus a
  node to an estimator, including record regrouping for blocks.
- **Builds on:** `Schema.to_estimator` (#216), which already covers composite,
  mixture, and DPM, and `dmx.tabular` candidate families (#214). Reuse them; the
  builder should not fork that logic.
- **Decide:** the node schema and its JSON version string, following
  `Schema`'s versioned round-trip. #234 and `export_code` depend on it. Also
  decide how an unsupported node/field combination fails (a clear error, not a
  silent fallback).
- **Test:** every node type builds and fits on synthetic data; every node
  round-trips through JSON.
- **Tie-in:** keys are not yet exposed in the agent fit tools (#330). The grammar
  node for Keyed sharing is core code and does not wait for #330, but #236 should
  not promise keyed sharing through tools until #330 lands or is folded in.

### #230 Per-field fit diagnostics and family-swap suggestions

- **Deliver:** per-field held-out LL contributions from composite models,
  comparison with single-field fits of each candidate family, and a ranked list
  of swap suggestions with evidence.
- **Builds on:** `dmx.utils.scores` (#208), candidate families (#214).
- **Test:** detects a planted wrong family (Gaussian on log-normal data). Also
  assert it stays quiet on a correctly specified field.
- **Output shape:** return plain dataclasses or a tidy DataFrame (D6) that #234
  turns into moves and #235 renders. Keep evidence numeric and the wording out of
  the library; the agent explains it.

### #231 Residual dependence matrix

- **Deliver:** pairwise empirical MI (discretizing continuous fields),
  model-implied MI by sampling from the fitted model, a gap matrix with a
  bootstrap noise floor, and a heatmap under `[viz]`.
- **Test:** planted dependence between two fields shows above the noise floor and
  disappears after fitting a model that captures it.
- **Decide:** the discretizer (bin rule, and how categorical, count, set, and
  sequence fields are reduced to a comparable symbol), and the sample size for
  model-implied MI. Both set the noise floor, so record them.
- **Docs/harness:** the playbook "detecting missing dependence" is written in
  #236, and this issue is its evidence (TD-38 names #231). Promote the related
  knowledge rule (DM-04 to DM-07 are `proposed`) only if this issue's tests give
  it evidence.

### #232 Component health diagnostics

- **Deliver:** near-empty and near-duplicate components (weight and KL
  thresholds), posterior entropy summary, group-weight divergence for a
  group-key field, and irrelevant fields (low between-component KL).
- **Test:** each diagnostic triggers on a planted case and stays quiet on a clean
  case (both directions are in the acceptance criteria).
- **Decide:** default thresholds, as named constants with a docstring on how they
  were chosen, in the style of `InferenceConfig` in `dmx.tabular`.
- **Watch:** KL between components needs a family-generic route; check
  `harness/generated/capability-matrix.md` for what exists and open an issue for
  gaps instead of special-casing.

### #234 Deterministic beam search driver

- **Deliver:** moves proposed from diagnostics (family swap, change K, add tree
  edge, split blocks, keyed sharing, drop irrelevant field); budgeted beam search
  with warm starts through `init_estimator`; steering arguments (pinned or
  forbidden moves, fixed families, K range, objective, time and fit budget);
  automatic subsample-then-refit above the interactive scale target (D11).
- **Test:** the same seed gives the same search path; budgets are respected;
  planted structure is recovered on the #237 suite.
- **Decide:** the move-to-diagnostic mapping lives in code (table in roadmap
  section 6.3), the default objective (held-out LL, per section 6.1), and how a
  candidate's seed derives from the search seed so reruns are identical.
- **Watch:** this PR is where the "beats `get_dpm_mixture`" claim first becomes
  testable. Add the search row to the #237 results table here. #250 (Epic 7)
  will later own the engine abstraction, so keep fitting behind one function so
  that swap is local.

### #235 SearchReport

- **Deliver:** a leaderboard with fold-level confidence intervals, a lineage tree
  of moves with the triggering diagnostic for each, JSON and Markdown renderers,
  and registration in the session store.
- **Test:** a snapshot test of a synthetic run's report that is readable and
  complete.
- **Watch:** `dmx.search` cannot import `dmx.agent`. The registration goes through
  an interface the agent layer implements, or the agent tool (#236) does the
  registering. Pick one and record it. Leaderboards marked not comparable must
  say so in the report itself (TD-46).

### #236 Agent tools and playbooks

- **Deliver:** tools `run_structure_search`, `diagnose_model`, `propose_moves`,
  and `residual_dependence`; playbooks for detecting missing dependence, when to
  use keys, reading a `SearchReport`, and steering the search.
- **Touches:** `src/dmx/agent/` with the privacy filter (D8: output goes through
  it, and plots show only component numbers and aliased labels, TD-30);
  `docs/agent.rst`; `skills/src/dmx-agent-workflow/` and its references, then
  `python harness/gen_skills.py`; `harness/knowledge/` rules with quotes checked
  by `python harness/check_knowledge.py`; `tests/agent/` (the skills test fails if
  a skill names a tool that does not exist).
- **Test:** a model can run and explain a search end to end on one dataset. Extend
  the evaluation kit in `_benchmarks/mvp_eval/` with a search conversation, and
  run it. Be honest about which model ran it: the open-weight run is still open
  (#337).
- **Decide:** whether the keys playbook waits on #330.

### #238 External baselines

- **Deliver:** a baseline harness for sklearn `GaussianMixture` and
  `BayesianGaussianMixture` on standardized one-hot data with a
  change-of-variables correction for held-out LL; a StepMix baseline on the same
  tables; benchmark-only dependencies, not added to dmx extras; a report
  comparing dmx search, `get_dpm_mixture`, and the baselines.
- **Test:** the report regenerates from one command, and the headline claim is
  stated with the observed win rate, whatever it is.
- **Watch:** one-hot is allowed here only because it is the baseline under test
  (golden rule 2 is about dmx itself). Put it under `_benchmarks/` or
  `tests/agent_bench/`, never in `src/dmx`. Declare the benchmark dependencies in
  a separate poetry group or requirements file, and make sure CI's `ci` and
  `optional` extras do not pull them in. State the correction for held-out LL in
  the report so the comparison can be checked.
- **Closes:** the exit criterion above, and the 1.3 record. Findings feed #261.

## Decisions to record

Decisions go in the roadmap's decision log (D-numbers continue after D22) in the
PR that acts on them. Known ones, with the owning issue:

| Decision | Owner |
|---|---|
| Work order for Epic 5 (this file) | first PR |
| Structure-recovery metric definition | #237 |
| Structure node schema and version | #233 |
| MI discretizer and noise-floor sampling | #231 |
| Health-check thresholds | #232 |
| Search objective, seed derivation, and move table | #234 |
| How a report is registered without importing `dmx.agent` | #235 |
| Whether keyed-sharing tools wait on #330 | #236 |

## Related open work

| Item | Why it matters here |
|---|---|
| #330 expose keys in the fit tools (TD-36) | Keyed sharing in the search and the keys playbook |
| #336 `search_depth` conditioning (TD-45) | None for the search; do not copy its scoring |
| #337, #333 open-weight model run (TD-42) | #236's acceptance says "a local model"; this is the evidence |
| #334 nested sequence fields (TD-43) | The Sequence/HMM node in #233 |
| #250 `Engine` abstraction (Epic 7) | Fitting inside #234 should be swappable |
| #261 `LatentTreeMixture` research | Driven by gaps found in #238 |
| TD-38 playbook gaps | Resolved by #231, #236, #237 |

## Follow-ups

- #359, per-field diagnostics for `Blocks`, `Coupled`, `Hierarchical`,
  `Keyed`, and tree nodes, found in #230. Needed by #234 only if its moves reach them.
- #360, an in-structure swap check (refit the whole node with the
  swapped family) as a confirmation step, found in #230. Do it if #234 finds the
  single-field evidence insufficient.

- #362, residual dependence for `Blocks`, `Coupled`, `Hierarchical`, `Keyed`, and
  tree nodes, found in #231. Needed by #234 only if it re-diagnoses after such a move.
- #363, residual dependence on the content of set, sequence, and text fields
  (TD-50), found in #231.

- #365, component health for nodes other than `Mixture(Composite)`, found in #232.

- #367, a multivariate Gaussian block node, so `dependent_fields` is fitted with
  one component per block instead of 7, found in #234. Done (D32). It leaves
  one gap: nothing proposes `Mixture(GaussianBlock)` for a multimodal block.

Expanding `Blocks`, `Keyed` and tree candidates in the search waits on #359, #362
and #365 (found in #234 as well; no new issue).

- #370, `export_code` for models from `run_structure_search`, found in #236.
  Done (D34). Diagnosing a search winner with blocks, keys or a tree waits on
  #359, #362 and #365.
- #376, `export_code` for a winner refit after a subsampled search, found in
  #370: its warm start cannot be recreated, so the tool refuses it (D34).

Note from #237 and #234: the suite's `methods` registry holds `get_dpm_mixture`
and `structure_search`. The external baselines (#238) are not in it: they need
benchmark-only packages, so `tests/agent_bench/baselines.py` has
`external_methods()` and `python -m tests.agent_bench.report` runs both sets.

## Prompt for starting the next issue

Epic 5 work integrates on the `develop-1.3` branch, not `main`: feature
branches start from it and PRs target it.

Paste this into a clean session. It picks the issue from the Status table, so
it needs no edits between issues.

```text
Work on the next open issue of Epic 5 (#229), following this repo's rules.

1. Read AGENTS.md, then harness/exec-plans/active/diagnostics-search.md (the
   Status table, "Order", "Package setup", "Definition of done", and the work
   item for your issue). Read harness/GOLDEN_PRINCIPLES.md and ARCHITECTURE.md.
2. Pick the issue: the first row of the Status table, in the "Order" list
   sequence (#237, #233, #230, #231, #232, #234, #235, #236, #238), that is
   "Not started" and whose dependencies are all closed. Confirm with
   `gh issue view <N>` and `gh pr list --search "<N>"` that it is still open and
   has no PR. If the order says it is blocked, say so and stop.
3. Read the issue's spec (`gh issue view <N>`) and its "Issue NN" section in
   harness/exec-plans/active/expert-agent-issues.md, plus the roadmap sections
   and _references/ files it cites. Read the skills dmx-python-implementation
   and dmx-test-and-quality before editing code.
4. Enter plan mode and propose a plan: files to add or change, the decisions
   the work item says to record, tests that prove each acceptance criterion,
   and docs/harness updates. Wait for my approval before writing code.
5. Branch from the local `develop-1.3` (run `git fetch origin` and make sure it
   matches `origin/develop-1.3` first) with the issue's suggested slug. Implement it as one PR's
   worth of work and nothing broader; open a follow-up issue for anything else
   and list it in the plan's "Follow-ups".
6. Meet the plan's "Definition of done": acceptance tests, black, isort, mypy,
   pylint 10/10, pydocstyle, and sphinx -W on touched files; seeds reported, no
   print, no one-hot in dmx, additive only; docs and CHANGELOG "Unreleased
   (1.3)"; new D-number decisions in the roadmap log; Status table and
   `updated:` in diagnostics-search.md; new tech debt as a TD row; the harness
   checks (lint_plans, check_links, check_imports, check_knowledge,
   gen_skills --check, check_issue_refs) when relevant.
7. Show me the results (what passed, anything skipped or failing) and stop.
   Do not commit, push, or open a PR until I say so. When I do, use the
   branch slug, put "#<N>" in the title, open the PR with base `develop-1.3`
   (`gh pr create --base develop-1.3`), not main, and follow my memory notes on
   attribution.
```

## Closing the epic

When #230 to #238 are closed, the closing PR does what D22 and
`harness/PLANS.md` rule 4 require:

1. Update the Progress row for Epic 5 in the roadmap, and move `#229` from
   `epics` to `completed_epics` in its front matter. The roadmap and its issue
   specs stay in `active/` while other epics are open.
2. Set this file to `status: completed`, add `completed:` and `follow_ups:`,
   `git mv` it to `harness/exec-plans/completed/`, and rewrite it as a record of
   what shipped, by issue and pull request, as `agent-mvp.md` does.
3. Update the PLANS.md index, `AGENTS.md` (open and done epics), and
   `CHANGELOG.md`.
4. Run `python harness/lint_plans.py`, `python harness/check_links.py`, and
   `python harness/check_issue_refs.py`.
