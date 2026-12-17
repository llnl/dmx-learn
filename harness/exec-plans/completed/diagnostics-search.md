---
status: completed
kind: exec-plan
epic: "#229"
plan: harness/exec-plans/active/expert-agent.md
issues_file: harness/exec-plans/active/expert-agent-issues.md
completed: 2026-12-16
follow_ups: ["#359", "#360", "#362", "#363", "#365", "#376"]
updated: 2026-12-17
---

# Epic 5: Diagnostics and structure search (1.2.1), completed record

Epic #229, released as 1.2.1 (planned as 1.3; see D36). The plan and the decision log are in the roadmap
(`harness/exec-plans/active/expert-agent.md`, sections 6, 10, and 11, decisions
D23 to D35). This file is what was delivered and what is left, so nobody has to
reconstruct it from pull requests. Epic 5 integrated on the `develop-1.3` branch
(one pull request per issue); the close-out pull request merges it to `main`.

## Outcome

Model selection moved beyond `get_estimator` and `get_dpm_mixture`. Diagnostics
say what is wrong with a fitted model (per-field family fit, residual dependence,
component health). A deterministic beam search, `dmx.search.structure_search`,
turns their flags into moves over existing `dmx.stats` classes (D4), scores every
candidate on the same folds, and returns a `SearchResult` that `SearchReport`
renders as a leaderboard, a lineage tree, and the reason for the choice. The
agent runs it with `run_structure_search`, `diagnose_model`, `propose_moves`, and
`residual_dependence` (17 `dmx-mcp` tools in all), steers it through arguments,
and can export the winner with `export_code`.

**The exit criterion** (roadmap section 11, planned for 1.3) was "search beats
`get_dpm_mixture` and both external baselines on most synthetic cases; lineage is
readable". Result, from `_benchmarks/synthetic_suite/baselines.md` (5 seeds,
`n_train` 1000, 6 cases): `structure_search` has the best held-out log-likelihood
of all methods in 20 of 30 runs and wins 4 of 6 cases, so the claim is supported
under the definition in D31. It beats `get_dpm_mixture` in 25 of 30 runs, both
one-hot sklearn baselines in 30 of 30, and StepMix in 22 of 30. It does not win
`dependent_fields` (StepMix's full-covariance Gaussian fits the pair as well) or
`anomalies` (a tie within 0.01 nats). Limits: in-house cases, one generator
family per case, and approximate sklearn rows. These gaps go to #261.

**Not verified:** the search tools were not run with a live model (TD-52). The
`structure_search` conversation is in `_benchmarks/mvp_eval/` but has no recorded
result.

## What shipped, by issue

| Issue | Pull request | Delivered |
|---|---|---|
| #237 | #357 | Synthetic ground-truth suite in `tests/agent_bench/`: planted K, families, dependence, group weights, anomalies, an irrelevant field; held-out LL, ARI, and the structure-recovery score (D23) |
| #233 | #358 | `dmx.search` package: structure nodes with versioned JSON, `build_estimator`, `node_records` (D24) |
| #230 | #361 | `diagnose_fields`: per-field held-out LL and ranked family-swap suggestions (D25) |
| #231 | #364 | `residual_dependence`: empirical against model-implied MI, with a bootstrap floor (D26) |
| #232 | #366 | `diagnose_components`: empty, duplicate, and irrelevant components, ambiguity, group-weight divergence (D27) |
| #234 | #368 | `structure_search`, `SearchSteering`, `fit_candidate`; moves from diagnostics; one-standard-error rule; subsample and refit above 100,000 rows (D28) |
| #235 | #369 | `SearchReport` and `SessionStore.add_report`, `load_report`, `report_markdown`, `list_reports` (D29) |
| #236 | #372 | `run_structure_search`, `diagnose_model`, `propose_moves`, `residual_dependence`, and three playbooks (D30) |
| #238 | #373 | One-hot sklearn GMM and BGMM and StepMix baselines, and the win-rate report (D31) |
| #367 | #374 | `GaussianBlock`, a multivariate Gaussian block node (D32) |
| #371 | #375 | Short column names replaced inside strings at the `aliased` level, TD-51 (D33) |
| #370 | #377 | `export_code` for models from `run_structure_search` (D34) |
| close-out | this change | Roadmap and tracker updated, this record, the 1.2.1 what's-new page (D35, D36) |

## Where to read

- Users: `docs/search.rst` (grammar, diagnostics, search, report), `docs/agent.rst`
  (the tools), and `docs/whats_new.rst`.
- Skills: `skills/src/dmx-agent-workflow/references/` has
  `playbook-missing-dependence.md`, `playbook-search-report.md`, and
  `playbook-steering-search.md`.
- Benchmarks: `_benchmarks/synthetic_suite/` (results and `baselines.md`), the
  rubric in `_benchmarks/evaluation-rubric.md`, and `tests/agent_bench/`. The
  baselines need `_benchmarks/requirements-baselines.txt`, which is not an extra.
- Release notes: `CHANGELOG.md`, "1.2.1".

## What the work found

- The first search on `dependent_fields` used 7 components for a correlated
  Gaussian pair, because no family in the grammar was a full-covariance
  Gaussian. #367 added one and the search now returns the block as one component.
- `K - 1` and `K + 1` are tried for every mixture although no diagnostic proposes
  them. The root ladder is coarse, and without them the search stopped at K=4 on
  K=3 data (D28).
- A held-out LL for the one-hot baselines needs a change of variables and seeded
  dequantization, or a component collapses on a dummy column (D31).
- A search on over 100,000 rows ends in a warm-started refit, which a standalone
  script cannot recreate, so `export_code` refuses it (#376).
- The diagnostics reach only `Composite` and `Mixture(Composite)`. A winner with
  blocks, keys, or a tree is scored and exported but not re-diagnosed (#359,
  #362, #365).

## Open follow-ups

| Item | Owner |
|---|---|
| Per-field diagnostics for `Blocks`, `Coupled`, `Hierarchical`, `Keyed`, and tree nodes | #359 |
| In-structure confirmation of a family-swap suggestion (refit the node with the swapped family) | #360 |
| Residual dependence for `Blocks`, `Coupled`, `Hierarchical`, `Keyed`, and tree nodes | #362 |
| Residual dependence on the content of set, sequence, and text fields (TD-50) | #363 |
| Component health for nodes other than `Mixture(Composite)` | #365 |
| `export_code` for a winner refit after a subsampled search | #376 |
| Run the search conversation with a live model (TD-52) | #337 |
| Nothing proposes `Mixture(GaussianBlock)` for a multimodal block | untracked |

Expanding `Blocks`, `Keyed`, and tree candidates in the search waits on #359,
#362, and #365.

## Next

The 1.2.x replan (roadmap D37) put most of the follow-ups above into a new
Epic 5.1, search hardening and evidence (#386, release 1.2.2), ahead of Epic 6
(1.2.3) and Epic 7 (1.2.4). #376 moved into #251. The roadmap's Progress table
has the next unblocked work.
