# AGENTS.md

dmx-learn fits exact, transparent latent-variable graphical models (mixtures,
HMMs, trees, composites) to heterogeneous records **without one-hot
encoding**. It's being turned into an expert agent for graphical modeling. This
file is a **map**: read it first, then open only what your task needs.

## Start here

| If you need… | Read |
|---|---|
| Package layers, import rules, the distribution protocol | [`ARCHITECTURE.md`](ARCHITECTURE.md) |
| What's in and out of scope | [`docs/scope.rst`](docs/scope.rst) |
| Product roadmap and decisions D1–D35 | [`harness/exec-plans/active/expert-agent.md`](harness/exec-plans/active/expert-agent.md) |
| Diagnostics and structure search (completed epic #229): what shipped, the search claim, follow-ups | [`harness/exec-plans/completed/diagnostics-search.md`](harness/exec-plans/completed/diagnostics-search.md) |
| Detailed issue specs for the roadmap | [`harness/exec-plans/active/expert-agent-issues.md`](harness/exec-plans/active/expert-agent-issues.md) (headings use local numbers; dependencies use `#NNN`; map: [`issue-map.md`](harness/generated/issue-map.md)) |
| Plan index and plan rules | [`harness/PLANS.md`](harness/PLANS.md) |
| Running the tools: `dmx chat`, `Session`, and the `dmx-mcp` server | [`docs/agent.rst`](docs/agent.rst), [`notebooks/dmx_agent_session.ipynb`](notebooks/dmx_agent_session.ipynb) |
| Which distributions support what (Fisher, posterior, keys, docs) | [`capability-matrix.md`](harness/generated/capability-matrix.md) (generated) |
| Tech debt, quality grades, golden principles | [`tech-debt-tracker.md`](harness/exec-plans/tech-debt-tracker.md), [`QUALITY_SCORE.md`](harness/QUALITY_SCORE.md), [`GOLDEN_PRINCIPLES.md`](harness/GOLDEN_PRINCIPLES.md) |
| Recurring agents that keep the harness current | [`agents/README.md`](harness/agents/README.md) |
| How plans, debt, and quality are tracked | [`harness/exec-plans/active/harness-engineering.md`](harness/exec-plans/active/harness-engineering.md) |
| Fisher humap (completed epic #276) | [`harness/exec-plans/completed/humap-fisher.md`](harness/exec-plans/completed/humap-fisher.md) |
| Agent skills (one source, generated copies) and the user-facing `AGENTS.md` | [`skills/src/`](skills/src/), [`skills/dist/AGENTS.md`](skills/dist/AGENTS.md), [`CONTRIBUTING.md`](CONTRIBUTING.md#agent-skills) |
| Code style, CI gates, PR process | [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| Seeds and reproducibility | [`docs/seeds.rst`](docs/seeds.rst) |

## Modeling knowledge (for answering "how should I model this?")

- **Rules as data:** [`harness/knowledge/`](harness/knowledge/README.md) holds
  rules in three graphs: field role to family, diagnostic to search move,
  data shape to model structure. Each cites a quote from the references below,
  and CI checks the quote still exists. Start here when choosing a model.

- **Workflow skills:** the one source is `skills/src/`. Don't edit
  `.codex/skills/`, `.claude/skills/`, or `skills/dist/AGENTS.md`: run
  `python harness/gen_skills.py` after editing the source (CI runs it with
  `--check`). They're plain markdown, and any agent can read them.
  - `dmx-expert-orchestrator`: intake, data shape, routing. Start here for
    any modeling request.
  - `dmx-agent-workflow`: the `dmx-mcp` tool workflow (profile, schema, fit,
    diagnose, export) with the playbooks for choosing K, field families, keys,
    and DPM.
  - `dmx-local-modeling`: building, fitting, and diagnosing models in code.
  - `dmx-python-implementation`: editing `src/dmx`.
  - `dmx-test-and-quality`: tests and CI gates.
  - `skills/dist/AGENTS.md` is the generated, agent-agnostic file for people
    who *use* dmx-learn. This file, the one you're reading, stays the
    contributor map.
- **Evidence base:** [`_references/`](_references/) has distilled notebooks
  and concepts. Cite these instead of guessing:
  - [`keys-and-parameter-sharing.md`](_references/keys-and-parameter-sharing.md)
  - [`posterior-reweighting.md`](_references/posterior-reweighting.md)
  - [`init-suffstats-pseudocounts.md`](_references/init-suffstats-pseudocounts.md)
  - [`conditional-vs-composite-mixture.md`](_references/conditional-vs-composite-mixture.md)
  - [`compute-and-scaling.md`](_references/compute-and-scaling.md)
  - [`repo-canonical-examples.md`](_references/repo-canonical-examples.md)
- **Benchmarks and rubric:** [`_benchmarks/`](_benchmarks/) holds the canonical
  prompts, [`evaluation-rubric.md`](_benchmarks/evaluation-rubric.md), and
  [`fisher-humap.md`](_benchmarks/fisher-humap.md). Scripted conversations that drive the
  tools with a model, and their scorer, are in
  [`_benchmarks/mvp_eval/`](_benchmarks/mvp_eval/README.md).
- **Runnable examples:** `examples/` (`stats_examples`, `bstats_examples`,
  `utils_examples`, `mpi4py_examples`, `spark_examples`, `torch_examples`) and
  `notebooks/`. Datasets are in `data/`.

## Golden rules

Short form. Each rule's check and fix message is in
[`harness/GOLDEN_PRINCIPLES.md`](harness/GOLDEN_PRINCIPLES.md).

1. **Scope:** a new model must be a closed-form or variational
   sufficient-statistics model that runs through `seq_update`. No neural
   densities, PPL syntax, MCMC, or copulas (`docs/scope.rst`).
2. **No one-hot inside dmx.** Model categorical, count, set, and sequence
   fields with their own families.
3. **1.x is additive (D3).** Don't change existing signatures or defaults.
   Breaking changes wait for 2.0 (#256).
4. **Every stochastic entry point takes a seed and reports it** (`dmx.utils.seeding`).
5. **No `print` in library code.** Use `verbose=` and `progress_callback`
   (`dmx.utils.progress`).
6. **Imports go down the layers only** (`ARCHITECTURE.md`). `dmx.stats` never
   imports an optional extra at module level.
7. **Deterministic tools, LLM steers (D2).** Model selection logic lives in
   code, and agents call it and explain it.
8. **Privacy is enforced in the tool layer (D8)**, not in prompts.
9. **Knowledge goes in the repo.** If a decision matters, write it into a plan,
   a reference, or a decision log. Leaving it only in a chat or a GitHub
   comment isn't enough.

## Commands

```bash
poetry install --with dev --extras "ci optional"     # dev env (torch, umap, mpi4py)
poetry run pytest tests/stats/gaussian_test.py       # one file
poetry run pytest tests/bstats tests/stats tests/torch_stats tests/utils tests/harness tests/agent tests/tabular tests/agent_bench tests/search  # CI set
TEST_TORCH_DEVICE=cpu poetry run pytest -m torch     # torch tests on CPU
NUMBA_DISABLE_JIT=1 mpiexec -n 4 python -m pytest tests/mpi4py/test_estimation.py
poetry run black . && poetry run isort .             # format (line length 88)
poetry run mypy --explicit-package-bases src/dmx     # types (strict defs)
poetry run pylint src/dmx/<pkg> --fail-under=10      # lint (CI requires 10/10)
poetry run pydocstyle src/dmx                        # Google-style docstrings
poetry run sphinx-build -W -b html docs/ docs/_build/html
python harness/lint_plans.py && python harness/check_links.py   # plans, debt, links
python harness/check_imports.py                      # layer rule (GP-06)
python harness/check_knowledge.py                    # modeling rules and their evidence
python harness/gen_skills.py                         # regenerate skill copies (--check in CI)
python harness/check_issue_refs.py                   # plans and debt vs GitHub issue state
poetry run python harness/gen_capability_matrix.py   # after adding or changing a family
```

Run `pytest`, `black --check`, `isort --check`, `mypy`, `pylint`, and
`pydocstyle` on the files you touched before you call a change done. If you
edit a plan, the tracker, or a doc under `harness/`, also run the two
`harness/` checks above and bump the file's `updated:` date.

## Work tracking

- Work is tracked in **GitHub issues**: `gh issue list --label agentic-dmx`.
  Open epics, in release order: #386 (search hardening, 1.2.2), #239 (explore,
  1.2.3), #249 (distributed, 1.2.4), #255 (1.3.0 release), #260 (research).
  GitHub milestones `v1.2.2` to `v1.3.0` hold each release's issues (D37).
  Done: #200, #205, #211 (tabular), #218 (agent MVP; record in
  `harness/exec-plans/completed/agent-mvp.md`), #229 (diagnostics and search;
  record in `harness/exec-plans/completed/diagnostics-search.md`).
- Refer to an issue as `#NNN` in plans, commits, and PRs. Name a branch with
  the issue's "Suggested branch slug".
- When an epic finishes, update the roadmap's Progress table and give it a
  record in `harness/exec-plans/completed/`. The roadmap itself moves when its
  last epic closes (rules: `harness/PLANS.md`).

## Layout cheat sheet

```
src/dmx/stats        ~55 distribution families (estimator/accumulator/encoder/sampler)
src/dmx/bstats       Bayesian / variational families, DPM, bestimation
src/dmx/torch_stats  torch subset          src/dmx/mpi4py   MPI drivers
src/dmx/utils        drivers (estimation, automatic, scores, humap, htsne) + primitives
tests/               mirrors src/dmx; answer keys in tests/answerkeys
docs/                Sphinx user docs (not the place for plans)
```
