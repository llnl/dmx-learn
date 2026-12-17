---
status: active
kind: quality
epic: untracked
updated: 2026-12-17
---

# Quality score

Grades for each package and layer, with the gaps and the issues that close
them. Debt rows are in
[`exec-plans/tech-debt-tracker.md`](exec-plans/tech-debt-tracker.md).

**These grades are hand-assigned** from the evidence below. Capability and
docs evidence now comes from the generated
[capability matrix](generated/capability-matrix.md) (H6). Coverage is still
unmeasured (TD-19). The refresher agent ([spec](agents/debt-quality-refresher.md)) will update this file once agents are scheduled (TD-25).

## Scale

| Grade | Meaning |
|---|---|
| A | Gated by CI or checked mechanically, and no known gaps |
| B | Solid, with gaps that are tracked |
| C | Material gaps, or behavior that CI doesn't verify |
| D | Missing or broken |
| — | Not built yet |

## Axes

- **Tests:** tests exist for the unit and run in CI.
- **Static:** mypy, pylint (10/10) and pydocstyle are CI-gated on the unit.
- **Docs:** the user docs cover the unit (Sphinx builds with `-W`).
- **Legibility:** an agent can learn how to use it from a reference, skill,
  example, or `ARCHITECTURE.md`.
- **Capability:** the unit delivers what the roadmap needs of it.

## Layer 0: engine

| Unit | Tests | Static | Docs | Legibility | Capability | Overall | Gaps (debt, issues) |
|---|---|---|---|---|---|---|---|
| `dmx.stats` (49 families, 43.5k lines) | B | A | A | B | B | **B** | Fisher scores in 36 of 49 families (TD-04: #315). `seq_posterior` in 12 of 49 (TD-08: #240). No JSON spec (TD-09: #243). Stray prints in LDA (TD-16). 13 files over 1,000 lines (TD-14) |
| `dmx.bstats` (25 families, 12.8k lines) | B | A | B | C | B | **B** | Docs cover all 25 families, but in 5 pages. No page in `_references/` mentions `dmx.bstats`. Fisher in 13 of 25 (TD-05, TD-06: #316, #317). Three accumulators incomplete (TD-22) |
| `dmx.torch_stats` (20 families, 11.8k lines) | B | A | B | B | B | **B** | Covers a subset of `dmx.stats`, by design. No Fisher scores (none in `torch_stats`). Torch tests run on CPU only in CI. `hmm.py` imports `dmx.stats.markovchain` (TD-24) |
| `dmx.torch_utils` | C | A | B | C | B | **C** | No dedicated test directory. Exercised through `torch_stats` tests |
| `dmx.utils` (20 modules, 7.0k lines) | B | A | B | B | B | **B** | Default `humap` crashes on one-hot posteriors (TD-01: #312). No real-data benchmark (TD-07: #318, #319). Prints in `pvalues.py` (TD-16) |
| `dmx.mpi4py` (9 modules) | C | A | B | B | B | **C** | `tests/mpi4py` isn't run in CI (TD-17). MVN rows not bit-identical (TD-02: #313) |
| `dmx.arithmetic` | B | A | B | C | A | **B** | Small and stable |

## Layers 1–4: expert agent

| Layer | Overall | Tracking | Next step |
|---|---|---|---|
| 1. `dmx.tabular` | **B** | Epic #211 (done) | Tested against a 10-table corpus. No user docs page (TD-47) |
| 2. `dmx.search` | **B** | Epic #229 (done) | Grammar, three diagnostics, beam search, and report, tested on planted cases and against external baselines (best in 20 of 30 runs). Diagnostics reach only `Composite` and `Mixture(Composite)` (#359, #362, #365; Epic #386, 1.2.2). No live-model run of the tools (TD-52: #337) |
| 3. `dmx.explore` | — | Epic #239 (1.2.3) | After Epic 5.1 (#386): #243 `to_spec`, #246 anomalies |
| 4. `dmx.agent` | **B** | Epic #218 (done) | Thirteen tools tested, documented, and evaluated on Claude Haiku 5.5. No open-weight run (TD-42: #337), no keys in the tools (TD-36: #330), nested sequences unsupported (TD-43: #334). Limits in `docs/agent.rst` |
| Distributed agent | — | Epic #249 (1.2.4) | #250 `Engine` abstraction |

## Knowledge and process

| Unit | Overall | Evidence | Gaps (debt, issues) |
|---|---|---|---|
| Skills (`skills/src/`, 5 skills; generated Claude and Codex copies) | **B** | One source with CI-checked copies. A tool workflow skill with four playbooks, tested to name only tools, arguments, and APIs that exist | No scale-out guidance (TD-10: #253). Three playbooks missing, K rules unvalidated (TD-38). Syntactic reference check only (TD-37) |
| References (`_references/`, 12 pages) | **B** | Distilled notebooks, keys, posterior reweighting, init and pseudo-counts, scaling | No index page. No reference covers `dmx.bstats` |
| Benchmarks (`_benchmarks/`) | **B** | Canonical prompts, rubric, and the Fisher humap benchmark | One live Claude Haiku run is scored, no local model (TD-42). Review issues #96, #97 open (TD-20) |
| Harness (this directory) | **B** | `AGENTS.md`, `ARCHITECTURE.md`, plan index, issue map, debt tracker | Plan lint, link check, import layers, the capability matrix, and the modeling-rule check run in CI. No issue-state check yet. Old filenames in 12 open issue bodies (TD-15) |
| CI and contributor docs | **C** | Format, types, lint, docstring, docs build, and tests run in CI | Python 3.10 job passes (TD-13 resolved). 3.13 jobs segfault intermittently (TD-48). No coverage gate (TD-19) |

## Evidence behind the grades

Measured 2026-11-30:

- **Static:** `quality.yml` runs `mypy` on `arithmetic`, `utils`, `stats`,
  `bstats`, `torch_utils`, `torch_stats`, `mpi4py`, `examples` and `tests`;
  `pylint --fail-under=10` on the same packages (not `arithmetic`); and
  `pydocstyle src/dmx`. There are 24 `type: ignore` comments in `src/dmx`, 20
  of them in `utils`.
- **Tests:** test files per package are `stats` 50, `bstats` 16,
  `torch_stats` 21, `utils` 13, `mpi4py` 7. `test.yml` runs `bstats`, `stats`,
  `torch_stats` and `utils`.
- **Docs:** the capability matrix finds an `autoclass` or `automodule` docs
  entry for every family: 49 of 49 (`stats`), 25 of 25 (`bstats`), 20 of 20
  (`torch_stats`). `bstats` and `torch_stats` use 5 pages each. An earlier
  draft of this file graded `bstats` docs C from the page count alone, which
  was wrong.
- **Capability matrix** (`harness/generated/capability-matrix.md`): Fisher
  scores 36/49 (`stats`) and 13/25 (`bstats`); `seq_posterior` 12/49, 1/25,
  2/20; `num_params` and `sampler` on every family; `to_spec` on none (#243).
  The Fisher docs table lists 32 `stats` and 12 `bstats` families (TD-23).
- **Coverage:** not measured. See TD-19.
- **Library prints:** 5 lines in `stats/lda.py` and `utils/pvalues.py`.
  No legacy `np.random.*` calls in `src/dmx`.

## How to update

1. Change a grade in the same PR that changes the evidence, and cite the debt
   row or issue.
2. A grade moves up only when the gap's issue closes. Never move one up on
   judgment alone.
3. Update the date in the front matter.
