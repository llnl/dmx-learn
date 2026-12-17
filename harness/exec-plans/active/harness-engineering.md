---
status: active
kind: exec-plan
epic: untracked
issues: []
updated: 2026-12-16
---

# Harness engineering plan for `dmx-agent`

**Status:** in progress on branch `dmx-agent`. H1 and H2 are done (see §7).

**Goal:** make this repository the agent's main interface, following OpenAI's
[harness engineering](https://openai.com/index/harness-engineering/) write-up.
Plans, quality grades, technical debt, and modeling knowledge should live in
versioned, cross-linked, mechanically checked files, and each one should point
to the GitHub issue that owns the work.

This plan covers the **harness**: how agents find, track, and check work. The
**product** roadmap (the expert agent itself) stays in
`harness/exec-plans/active/expert-agent.md`. The harness should make that roadmap easier to
carry out, not replace it.

---

## 1. What the article prescribes, and what this repo already has

| Harness practice | Where this repo stands | Gap |
|---|---|---|
| Short `AGENTS.md` (~100 lines) used as a map, not a manual | None. Agent guidance sits in `.codex/skills/*` (Codex only, 567 lines) and `CONTRIBUTING.md` | No entry point. No `CLAUDE.md`. Claude and other MCP clients can't see the skills (#226) |
| `ARCHITECTURE.md` with layers and dependency direction | The layer diagram is in roadmap §3 | Not a standalone document. Layer rules aren't enforced |
| `docs/exec-plans/{active,completed}/` | Four root-level plan files: `DMX_EXPERT_AGENT_{ROADMAP,ISSUES}.md`, `HUMAP_FISHER_{ROADMAP,ISSUES}.md` | Active and completed plans are mixed. Fisher epic #276 is closed but its plan is still at the root |
| `tech-debt-tracker.md` | None. Debt is spread across follow-up issues (#312–#319) and roadmap notes | No single register, so debt isn't visible in one place |
| `QUALITY_SCORE.md` graded per domain and layer | None | Nothing shows which packages are weakest |
| `docs/references/*-llms.txt` | `_references/` (notebook distillations) and `_benchmarks/` | Good material. It needs an index and a link from `AGENTS.md` |
| `docs/generated/` (artifacts produced from code) | None | A generated **capability matrix** would be very useful here (see §4) |
| Doc linters and CI freshness checks | `quality.yml` runs black, isort, mypy, and pylint on code only | Docs, links, and issue references aren't checked |
| Doc-gardening and garbage-collection agents | None | Can be added once the files above exist |
| Golden principles enforced as lint rules with remediation text | Partly: D3 (frozen 1.x signatures), seed discipline (#210), `verbose=` (#209) | Written as prose, not checked |

### Tracking problems found while surveying

1. ~~The issue spec and issue bodies use **local numbers**~~ ("Depends on:
   Issue 7, Issue 12"). Fixed in H3: the specs and the bodies of 39 GitHub
   issues now say `#NNN`, and `harness/generated/issue-map.md` maps the spec
   headings to GitHub.
2. ~~The roadmap **Progress** table stops at Epic 2.~~ Fixed in H2: it now
   has rows for epics 3–9, Fisher (#276), and #71, plus the MVP critical path.
3. Master plan #71 is still open, with only #96 and #97 left. Either finish
   them or close them in favor of #228 (MVP eval).
4. Tracked clutter at the root: `doc_v1.1.1.pdf`, `pyproject.toml.backup`,
   `requirements.txt.backup`, `setup_and_test.py`, `test_runner.sh`.
5. Python versions disagree: `CONTRIBUTING.md` says 3.10–3.12, CI tests only
   3.13, and `pyproject` declares `>=3.10`.

---

## 2. Target layout

```
AGENTS.md                      # ~100-line map; the only file agents must read
CLAUDE.md                      # one line: "@AGENTS.md" (+ Claude-only notes)
ARCHITECTURE.md                # layers 0–4, allowed import directions, owners
docs/                          # Sphinx user docs (unchanged)
harness/                       # agent system of record (not built by Sphinx)
  PLANS.md                     # how plans work; index of active/completed  (H2 ✓)
  QUALITY_SCORE.md             # grades per package and layer; links to issues
  GOLDEN_PRINCIPLES.md         # numbered rules; each names its check
  core-beliefs.md              # D1–D11 restated as agent operating principles
  exec-plans/
    active/                                                               (H2 ✓)
      expert-agent.md          # was DMX_EXPERT_AGENT_ROADMAP.md
      expert-agent-issues.md   # was DMX_EXPERT_AGENT_ISSUES.md
      harness-engineering.md   # this file (was HARNESS_ENGINEERING_PLAN.md)
    completed/                                                            (H2 ✓)
      humap-fisher.md          # was HUMAP_FISHER_ROADMAP.md
      humap-fisher-issues.md   # was HUMAP_FISHER_ISSUES.md
    tech-debt-tracker.md
  references/                  # ← _references/ (+ index.md)
  benchmarks/                  # ← _benchmarks/
  generated/                   # never hand-edited; CI regenerates and diffs
    capability-matrix.md       # + .json — see §4  (H6 ✓)
    issue-map.md               # local Issue N ↔ GitHub #NNN, epic tree, state
  knowledge/                   # modeling rules as data — see §4
skills/                        # single source for skills (#226)
  → generated .claude/skills/, .codex/skills/
```

Why use `harness/` instead of `docs/`: `docs/` is the Sphinx source tree, and
mixing the two would mean either Sphinx warnings or publishing internal plans.
The `_references/` and `_benchmarks/` moves are optional. Leaving them where
they are, with links from `AGENTS.md`, works too.

**H2 decisions:**

- **H-1.** Epics 1 and 2 aren't split into their own completed plans. Their
  record stays in the roadmap's Progress table, so nothing is duplicated.
- **H-2.** `_references/` and `_benchmarks/` stay where they are for now
  (open question 1).
- **H-3.** Plans are referred to by repo-root path. The rules are in
  `harness/PLANS.md`.
- **H-4.** The tracker extends §3.2 with TD-15 to TD-21, found while measuring
  (stray prints in LDA, MPI tests not in CI, `CONTRIBUTING.md` drift from CI,
  no coverage gate, old filenames in issue bodies, legacy #71 track, the
  `dmx.utils` layering). Grades in `QUALITY_SCORE.md` are hand-assigned until
  H6 and TD-19 supply measurements. GP-01 to GP-11 refine §3.4, adding
  optional-dependency and module-size principles.
- **H-5.** `lint_plans.py` and `check_links.py` run on every push and pull
  request. The issue-map check needs the network and breaks when an issue is
  renamed, so it runs after merges, weekly, and on demand, not on pull
  requests. `check_issue_refs.py` (issue open/closed state against plan
  status, §5) is not built yet. The link check found four dead links in
  `_references/` to an `AGENTIC_DMX_PLAN.md` that was never committed. They
  now point to the orchestrator skill, which holds the routing rules they
  cited. The staleness limit (60 days) will fail the weekly run if an active
  plan isn't touched, which is the intent.
- **H-6.** The capability matrix (`gen_capability_matrix.py`) is introspected,
  with no hand-curated columns. It covers 49 `stats`, 25 `bstats` and 20
  `torch_stats` families, and writes Markdown and JSON. The drift check is a
  pytest test in `tests/harness/`, run by `test.yml`, because it needs torch.
  Roles such as "continuous" or "count" are not in it: they need curated data
  and belong to H9. The MPI column of the plan became `accumulator`, a
  protocol-completeness check, because nothing in code says "MPI-safe". The
  same tests gate the core protocol (GP-01), with `BSTATS_ACCUMULATOR_GAPS`
  recording TD-22. Touching a family's docs, examples, or tests can flip the
  `docs`, `examples`, or `tests` cells, so regenerate after such edits.
- **H-7.** Not everything listed as clutter was dead. `doc_v1.1.1.pdf` stayed
  until the 1.2.1 release prep, which removed it (D36): the docs PDF is now
  built per release and attached to the GitHub release, not tracked (release
  packaging is #259) and `test_runner.sh` stays (the README documents it).
  Removed: the two `.backup` files, `requirements.txt` (a pinned export that
  predates the `agent` and `viz` extras and nothing references) and
  `setup_and_test.py` (installed an extra that no longer exists; one
  reference in `_references/compute-and-scaling.md` now points to
  `test_runner.sh`). CI now tests Python 3.10 and 3.13 (Spark only on 3.13).
  I could not run 3.10 locally, so that job is unproven until the first CI run.
- **H-8.** The layer rule is checked by `harness/check_imports.py`, not
  `import-linter` as §5 planned. `import-linter` isn't installed, and adding it
  means a new dev dependency and a regenerated `poetry.lock`. The script reads
  source with `ast` (standard library only), runs in the dependency-free
  `harness.yml` job, counts deferred and `TYPE_CHECKING` imports, prints the
  fix with each error, and fails on modules no layer claims. Switching to
  `import-linter` later is easy, since the `LAYERS` table maps directly onto a
  `layers` contract. Layers 1 to 4 are listed but empty. Findings: the real
  graph already obeys the rule, and the only cross-backend import is
  `torch_stats.hmm` -> `stats.markovchain` (TD-24).
- **H-9.** The rules are JSON, not the YAML §4.2 sketched. JSON needs no
  parser dependency, so the harness job stays standard-library only, and
  `dmx.search` can load the same files at runtime without PyYAML (core
  dependencies stay numpy, scipy, numba, mpmath, pandas). 60 seed rules: 29
  role to family, 15 diagnostic to move, 16 shape to structure. Each cites an
  exact quote, and `harness/check_knowledge.py` fails if the quote is gone
  from its file or a family isn't in the capability matrix. Statuses:
  `documented` (a repo reference says it: 47 rules), `proposed` (roadmap only,
  with an issue to test it: 13), `validated` (needs a benchmark: none yet).
  Findings for #212 to #214: `continuous-vector` and `ranking` are covered by
  the routing reference but not in #212's role list; `datetime`, `group-key`
  and `sensitive-flag` have no family, `binary` has only proposals, and
  neither `positive-continuous` nor `count` has a documented default. I did
  not post any of this to those GitHub issues.
- **H-10.** Open question 3 (where the agents run) is unanswered, so I built
  what any runtime needs and did not schedule anything. `check_issue_refs.py`
  compares issue state with plan status, the Progress table, and debt rows, and
  prints a fix with each finding (`--json` for agents). It runs weekly in
  `harness.yml`. Three runtime-neutral task specs in `harness/agents/` give each
  agent its steps, the paths it may change, what it must never touch, and a
  pull request template. Safety rules shared by all three: one small pull
  request per run, a human merges, GitHub is read-only (no issue edits), and no
  agent may weaken a check. The specs are linted like plans (`kind:
  agent-spec`). Wiring them is outward-facing and persistent, so it needs your
  go-ahead, and the harness branch has to reach the default branch first.
  Answered 2026-11-30: local scheduled tasks. Created `harness-doc-gardener`
  (enabled), `harness-debt-quality-refresher` and `harness-plan-sync` (both
  paused, to roll out one at a time). Each prompt guards on the spec existing on
  `origin/main`, works in a throwaway git worktree so it never touches the
  maintainer's checkout, and repeats the README's rules. The task definitions
  live in `~/.claude/scheduled-tasks/`, outside the repo, so
  `harness/agents/README.md` records their ids, schedules, and state.

### Conventions every plan and debt entry follows

- Each work item names its owner as `#NNN`, or `untracked` if there's no issue.
  The linter (§5) rejects anything else.
- Each plan has a front-matter block:
  `status: active|completed`, `epic: #NNN`, `issues: [#…]`, `updated: YYYY-MM-DD`.
- When the epic issue closes, its plan moves to `completed/` in the closing PR.
- Decisions go in the plan's decision log (D-numbers). Nothing that matters
  stays only in a GitHub comment.

---

## 3. Contents of the seed files, linked to open issues

### 3.1 Active plan: `exec-plans/active/expert-agent.md`

Carries over the roadmap, with a status table generated from GitHub:

| Epic | Release | Issue | Sub-issues (open) | Next unblocked |
|---|---|---|---|---|
| 3. Tabular and Schema | 1.2 | #211 | none (complete) | done |
| 4. Agent MVP (`dmx-mcp`) | 1.2 | #218 | none (complete; follow-ups #330 #333 #334 #336 #337 #338) | done |
| 5. Diagnostics and search | 1.2.1 (planned 1.3) | #229 | none (complete; follow-ups #359 #360 #362 #363 #365 #376) | done |
| 6. Queries and explore | 1.4 | #239 | #240–#248 | #240 posterior parity, #243 `to_spec`, #246 anomalies |
| 7. Distributed | 1.5 | #249 | #250–#254 | #250 engine abstraction |
| 8. 2.0 release | 2.0 | #255 | #256 #257 #258 #259 | after 1.5 |
| 9. Research | v2 | #260 | #261 | after #237 shows gaps |
| Legacy master plan | — | #71 | #96 #97 | close, or fold into #228 |

Critical path to the 1.2 MVP: **#212 → #213/#214 → #215 → #216 → #222 → #223
→ #224/#225 → #226 → #228**. #219 → #220 → #221 can run in parallel.

### 3.2 `tech-debt-tracker.md`

One row per item: id, area, description, impact on the agent, issue, size, and
the grade it affects.

| ID | Area | Debt | Issue |
|---|---|---|---|
| TD-01 | humap | NaN in UMAP spectral init when posteriors are one-hot | #312 (bug, fix first) |
| TD-02 | stats/mvn | MVN log density depends on batch, so distributed Fisher rows aren't bit-identical | #313 |
| TD-04 | Fisher coverage | Latent `dmx.stats` families (LDA, HMM variants, trees) | #315 |
| TD-05 | Fisher coverage | Remaining `dmx.bstats` observation families | #316 |
| TD-06 | Fisher/Bayes | Fisher scores taken at plug-in values, not posterior expectations (F6) | #317 |
| TD-07 | humap | Default representation for 2.0 not decided; no real-data benchmark | #318, #319 |
| TD-08 | API parity | `seq_posterior` differs across mixture types | #240 |
| TD-09 | Serialization | Models round-trip only through `eval(str)` or pickle | #243 |
| TD-10 | Agent skills | Skills are Codex only and exclude distributed work | #226, #253 |
| TD-11 | Tracking | ~~Local "Issue N" dependency numbers in specs and issue bodies~~ Resolved in H3 | resolved |
| TD-12 | Repo hygiene | Tracked backups and old scripts at the root (§1, item 4) | untracked → new issue |
| TD-13 | CI | Python matrix is 3.13 only; docs say 3.10–3.12 | untracked → new issue |
| TD-14 | Code size | `hidden_markov.py` (2.5k lines), `tree_hmm.py` (2.2k), `int_hidden_markov.py` (1.8k) | untracked (gardening) |

### 3.3 `QUALITY_SCORE.md`

Grade each package from A to D on five axes: tests, docs, type coverage, agent
legibility (has a reference or playbook), and capability completeness (rows
filled in the capability matrix). Start with these rows:

| Unit | Layer | Notes / gaps | Linked issues |
|---|---|---|---|
| `dmx.stats` | 0 | `num_params` complete; Fisher and posterior parity partial | #240 #315 |
| `dmx.bstats` | 0 | DPM is good; Fisher partial; F6 open | #316 #317 |
| `dmx.utils` (estimation, automatic, scores, progress, seeding) | 0 | Hardened in Epic 2 | — |
| `dmx.utils.humap` / `htsne` | 0/3 | NaN bug, scaling guidance missing | #312 #318 #319 |
| `dmx.mpi4py` | 0 | Not bit-identical for MVN | #313 #250 |
| `dmx.torch_stats` | 0 | Coverage unknown; should come from the capability matrix | — |
| `dmx.tabular` | 1 | Exists (Epic #211 done); graded B | TD-47 |
| `dmx.search` | 2 | Exists (Epic #229 done); graded B | TD-50, TD-52 |
| `dmx.explore` | 3 | Doesn't exist yet | #239 |
| `dmx.agent` | 4 | Exists (Epic #218 done); graded B | TD-36, TD-42 |
| Skills and references | — | One source, Claude and Codex copies generated | TD-37, TD-38 |

As much of the grading as possible should come from scripts (coverage report,
mypy, capability matrix). The gardening agent (§6) refreshes the grades.

### 3.4 `GOLDEN_PRINCIPLES.md`

Each principle names its check. Start with:

1. **Everything goes through `seq_update`.** New models must be closed-form or
   variational sufficient statistics (scope.rst). *Check:* the capability
   matrix fails if a distribution lacks an estimator, accumulator, or encoder.
2. **1.x is additive** (D3). *Check:* an API-signature snapshot test against
   the last tag.
3. **Every stochastic entry point takes and reports a seed** (#210).
   *Check:* AST lint for `np.random.*` calls without an RNG argument.
4. **No `print` in library code; use `verbose=` and `progress_callback`**
   (#209). *Check:* a pylint plugin or a grep in CI.
5. **No one-hot inside dmx** (roadmap §5). *Check:* review rule. Not easy to
   automate.
6. **Privacy filtering happens in the tool layer** (D8). *Check:* each
   `dmx.agent` tool must be registered with a privacy filter. A test walks the
   registry.
7. **Layer imports point down only** (0 ← 1 ← 2 ← 3 ← 4). *Check:*
   `harness/check_imports.py` in `harness.yml` (H8; chosen over `import-linter`, see H-8).

Lint messages must say how to fix the problem, because agents act on them.

---

## 4. Should the repo use a formal knowledge graph?

**Short answer:** a formal KG (RDF/OWL, a graph database, SPARQL) doesn't pay
for itself here. Three small typed graphs kept as data do, and two of them are
already planned in open issues under other names.

### 4.1 For helping agents navigate and reason about the repo: not a formal KG

Agents already navigate well with grep, file reads, and cross-linked markdown.
The article reaches the same conclusion: progressive disclosure through
`AGENTS.md` → docs → code, kept honest by linters. A graph database for code
navigation would go stale and need its own upkeep.

What works better is **one generated capability matrix**
(`harness/generated/capability-matrix.{json,md}`). It's built by introspecting
`dmx.stats`, `dmx.bstats`, and `dmx.torch_stats`, with one row per
distribution:

```
family | module | support/role | latent? | estimator | num_params | keys |
seq_posterior | fisher_score | conjugate prior (bstats twin) | torch twin |
mpi-safe | to_spec | reference doc | example notebook
```

This is a knowledge graph in all but storage format: nodes are families, edges
are "bstats twin of", "torch twin of", and "documented in". It's derived from
code, so CI can regenerate it and fail when it drifts. It directly drives these
issues:

- #314, #315, #316: the Fisher coverage gaps become an empty-cell count.
- #240: the posterior-parity checklist.
- #243: `to_spec` coverage.
- #214: the candidate families for each role come from this list.
- `QUALITY_SCORE.md` "capability completeness" is computed from it.

### 4.2 For guiding model-fitting and exploration decisions: yes, as executable rule data

This is where structured knowledge helps the product. Decision D2 already says
deterministic code runs the search and the LLM steers it. So the modeling
expertise should be **data the search code runs**, not a graph the LLM queries
in free form. Three small curated graphs, stored as YAML under
`harness/knowledge/` (or `src/dmx/search/rules/` once it ships):

| Graph | Nodes → edges | Used by | Issue |
|---|---|---|---|
| **Role → family** | field role → candidate families (with priors and conditions such as "skew > 2 → LogGaussian") | `infer_schema`, `propose_schema` | #213 #214 |
| **Diagnostic → move** | diagnostic signal (residual MI gap, near-duplicate component, per-field LL deficit) → search move (add edge, merge K, family swap) | beam search, `propose_moves` | #230 #231 #232 #234 |
| **Data shape → structure** | data pattern (group key, variable-length sequence, sets) → structure grammar node (keyed mixture, HMM, set dist) + reference | orchestrator skill, structure grammar | #233 #226; `_references/*` |

Each edge cites its evidence (a `_references/` page or a `_benchmarks/`
result). That gives:

- **Explanations.** `SearchReport` lineage (#235) can say *"moved to
  JointMixture because residual MI(A,B)=0.21 (rule DM-04, see
  conditional-vs-composite-mixture.md)"*.
- **Testability.** Each rule gets a planted synthetic case in #237.
- **Model independence.** Local open-weight models (D1, #228) get the same
  expertise because it lives in the tools, not in a frontier model's prompt.

### 4.3 The third graph: provenance, per session

The session registry (#220) already stores parent-model lineage, and the
SearchReport (#235) stores a move tree. Use one schema for both, shaped like a
lightweight PROV-O: `dataset → schema → model → (diagnostic → move) → model`,
written as JSON-lines in `.dmx/`. That's what makes `export_code` (#225) and
reproducible reports possible. Rendering it with `to_graph()` (#244) is cheap.

### 4.4 When to revisit a formal KG

Reconsider once there are **many sessions across datasets** and the question
becomes cross-dataset meta-learning: "which structures won for tables shaped
like this?" At that point an experiment-memory store with data-profile
embeddings and outcome edges is a reasonable v2 research item, next to #260.
Building it before #237 and #228 produce real data would be premature.

### 4.5 Proposed new issues

- **Capability matrix generator, CI drift check, and `harness/generated/`**
  (feeds #214 #240 #243 #314–#316).
- **Modeling rules as data: role → family, diagnostic → move, shape →
  structure, with evidence links.** Make it a dependency of #214 and #234.
- **Unified provenance schema for the registry and SearchReport.** Fold into
  #220 and #235 as acceptance criteria instead of opening a new issue.

---

## 5. Mechanical checks (CI: new `harness.yml` job)

| Check | Fails when |
|---|---|
| `harness/lint_plans.py` | A plan or debt row has no `#NNN` or `untracked`; front matter missing; `updated:` older than 60 days on an active plan |
| `harness/check_issue_refs.py` (uses `gh`, runs on a schedule rather than every PR) | A referenced issue is closed but its plan is still `active`, or the issue is open but marked done |
| `harness/gen_capability_matrix.py --check` | The generated matrix differs from the committed one |
| `harness/gen_issue_map.py --check` | The local "Issue N" ↔ #NNN map is stale |
| Link checker over `AGENTS.md` and `harness/**` | A relative link is broken |
| `harness/check_imports.py` | A module imports upward, a model backend imports another, or a module is in no layer |
| Skills generator `--check` (#226) | `.claude/skills` or `.codex/skills` drifts from `skills/` |

---

## 6. Recurring agents (after the files exist)

Use Claude Code scheduled tasks or a GitHub Actions cron with an agent, each
opening small PRs:

- **Doc gardener (weekly):** compare `AGENTS.md`, references, and skills
  against code changes since the last run, and open fix-up PRs.
- **Debt and quality refresher (weekly):** regenerate the matrix, recompute
  grades, update `QUALITY_SCORE.md`, and point out debt rows whose issue
  closed.
- **Plan sync (on issue close, via webhook or cron):** update the progress
  table, and move a plan to `completed/` when its epic closes.

---

## 7. Execution order (each step is one small PR)

| # | PR | Size | Depends on | Issue |
|---|---|---|---|---|
| H1 ✓ | `AGENTS.md` (map), `CLAUDE.md` → `@AGENTS.md`, `ARCHITECTURE.md` | S | — | new; partially covers #226. Done in 4079ee2 |
| H2 ✓ | Create `harness/`; move the roadmaps into `exec-plans/active` and `completed`; add front matter; add the progress rows for epics 3–9 and Fisher | S | H1 | new. Done |
| H3 ✓ | `gen_issue_map.py` and rewrite "Issue N" references to #NNN in the plans. Edited the 39 GitHub issue bodies with local references, with your confirmation | M | H2 | TD-11. Done |
| H4 ✓ | `tech-debt-tracker.md`, `QUALITY_SCORE.md`, `GOLDEN_PRINCIPLES.md` seeded from §3 and from measurements | S | H2 | new. Done |
| H5 ✓ | `harness.yml`: plan lint, link check, issue-map check, with tests in `tests/harness/` | M | H3, H4 | new. Done |
| H6 ✓ | Capability matrix generator and CI drift check | M | H2 | new (§4.5). Done |
| H7 ✓ | Repo hygiene: delete tracked backups and fix the Python matrix and docs | S | — | TD-12, TD-18 resolved; TD-13 open until CI runs 3.10. Done |
| H8 ✓ | Layer import checks (`harness/check_imports.py`; planned as `import-linter`) | S | H1 | new. Done |
| H9 ✓ | Modeling-rules schema and seed rules from `_references/` | M | H6 | new; feeds #214 and #234. Done |
| H10 ◐ | Scheduled gardener and refresher agents | S | H4, H5, H6 | new. Specs, checks, and three local scheduled tasks done; blocked on merging the harness to `origin/main` (TD-25) |

H1–H5 are the minimum useful harness, roughly one or two days of agent work.
H6 and H9 are where the harness starts producing the product's knowledge.
After H5, return to the product critical path at **#212** and **#219**.

---

## 8. Open questions for you

1. Should the harness directory be `harness/`, or would you rather move
   `_references/` and `_benchmarks/` into it too (more churn, one place)?
2. ~~When H3 runs, may I edit GitHub issue bodies?~~ Answered: yes. Done in
   H3 for the 39 bodies that had local references.
3. Should the gardening agents run as Claude Code scheduled tasks on your
   machine, or as GitHub Actions (which needs an API key in repo secrets)?
4. Should #71 and its leftovers #96 and #97 be closed, or kept as the
   skill-review track?
