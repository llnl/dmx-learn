---
status: active
kind: tracker
epic: untracked
updated: 2026-12-15
---

# Technical debt tracker

One row per known debt item. Each names its owner: a GitHub issue (`#NNN`) or
`untracked`. Untracked rows should become issues. The ID stays stable for the
life of the item, so other files can cite it (`TD-16`).

**Size:** S is under a day, M is a few days, L is a week or more of agent work.
**Grade** is the row of [`QUALITY_SCORE.md`](../QUALITY_SCORE.md) the item
holds down. Evidence is dated 2026-11-30 unless noted.

## Open

### Correctness and behavior

| ID | Area | Debt | Impact on agents and users | Issue | Size | Grade |
|---|---|---|---|---|---|---|
| TD-01 | `utils/humap` | Posterior humap fails with NaN in the UMAP spectral init when many posteriors are one-hot | The default `humap` path crashes on well-separated data | #312 (bug) | S | utils |
| TD-02 | `stats/mvn` | `seq_log_density` solves for all rows at once, so Fisher rows differ in the last bit between batch sizes | Distributed and local Fisher embeddings aren't bit-identical for MVN | #313 | M | stats, mpi4py |
| TD-16 | `stats/lda`, `utils/pvalues` | Stray `print` calls in library code. `LDAAccumulator.initialize` (`lda.py:415-422`) prints `theta` and `idx_list` on every call. `pvalues.py:133,142` prints inside a function | Violates GP-05. LDA fits write debug output, which breaks quiet tool use | untracked | S | stats, utils |
| TD-28 | `bstats/dpm`, `bstats/gamma`, `bstats/setdist` | Two `dmx.bstats` families can't be components of a `DirichletProcessMixtureEstimator`: `GammaDistribution` raises `NotImplementedError: does not expose a prior`, and `BernoulliSetDistribution` raises `TypeError: 'int' object is not iterable` on set data. Both fit outside a DPM. Found in #216; `dmx.tabular.families.DPM_UNSUPPORTED` works around it | A DPM schema can't use `Gamma` for positive fields or any `set` field. `to_estimator("dpm")` picks `Exponential` for positive fields and rejects set fields | untracked | S | bstats |

### Coverage gaps (features the agent will want)

| ID | Area | Debt | Impact | Issue | Size | Grade |
|---|---|---|---|---|---|---|
| TD-04 | Fisher, `dmx.stats` latent | No Fisher score for topic models, HMM variants, trees, specialized mixtures | Same, for latent-structure models | #315 | L | stats |
| TD-05 | Fisher, `dmx.bstats` | Remaining observation families lack Fisher scores | A bstats model built from them can't use Fisher humap | #316 | M | bstats |
| TD-06 | Fisher, bstats | Scores use plug-in parameters (posterior means) instead of expectations under the parameter posterior (decision F6) | The default DPM path ignores parameter uncertainty | #317 | M | bstats |
| TD-07 | `utils/humap` | No real-data benchmark, so the 2.0 default representation is undecided. No scaling comparison against `htsne` | Agents can't say when to use which embedding | #318, #319 | M | utils |
| TD-08 | `seq_posterior` | Only 12 of 49 `dmx.stats` families define it (1 of 25 in `bstats`, 2 of 20 in `torch_stats`), and return shapes differ. `JointMixtureDistribution` has none | Agent tools can't treat models uniformly | #240 | M | stats |
| TD-09 | Serialization | Models round-trip only through `eval(str(model))` or pickle. No stable JSON spec | No reviewable, diffable model exchange. Blocks `export_code` and registry specs | #243 | L | stats, bstats |

### Agent harness and knowledge

| ID | Area | Debt | Impact | Issue | Size | Grade |
|---|---|---|---|---|---|---|
| TD-10 | Skills | The skills have no scale-out guidance: Spark and MPI are excluded, and no tool exists for them (the Claude and Codex copies were solved by #226) | An agent asked to scale out can only say it is out of scope | #253 | M | skills |
| TD-20 | Tracking | Legacy master plan #71 and its review issues #96, #97 are open while #228 covers the MVP evaluation | Two overlapping tracks. Unclear which is current | #71, #96, #97 | S | skills |
| TD-15 | Tracking | 16 GitHub issue bodies still cite the old root plan filenames (`DMX_EXPERT_AGENT_ROADMAP.md`, `HUMAP_FISHER_ROADMAP.md`, and the `_ISSUES` files). Open: #211 #218 #229 #239 #249 #255 #313 #314 #315 #317 #318 #319 (closed: #200 #205 #276 #292) | Agents following those links hit missing files | untracked | S | skills |

### Repository, CI, and process

| ID | Area | Debt | Impact | Issue | Size | Grade |
|---|---|---|---|---|---|---|
| TD-17 | CI | `test.yml` runs `tests/bstats`, `stats`, `torch_stats`, `utils` and skips `tests/mpi4py`. The `mpiexec -n 4` answer-key tests run only by hand | The MPI layer can regress unnoticed. Risk for #254 | untracked | M | mpi4py |
| TD-19 | Quality | No coverage gate or trend. `pytest` writes `coverage.xml`, but nothing enforces a floor, and the copy in the working tree is from a partial run (25%) | `QUALITY_SCORE.md` can't cite coverage | untracked | S | all |
| TD-26 | CI | CI workflows run only for pull requests into `main` or `develop`, so the 31 sub-PRs that targeted `dmx-agent` or a feature branch never ran CI. Their first run was PR #320, which found a Sphinx warning from `dmx.utils.spark` and a link to an untracked file | Regressions in stacked branches show up only at the final merge. Run CI for pull requests into any branch to fix this | untracked | S | all |
| TD-27 | Repo hygiene | `scripts/create_github_issue_plan.py` and `scripts/create_github_issues.py` are untracked, but the committed issue specs tell the reader to run the first | Issue plans can't be regenerated or extended from a clean checkout | untracked | S | harness |
| TD-14 | Code size | 13 files exceed 1,000 lines. Largest: `stats/hidden_markov.py` 2,505, `stats/tree_hmm.py` 2,199, `stats/int_hidden_markov.py` 1,763, `torch_stats/hmm.py` 1,319, `stats/markovchain.py` 1,272 | Hard for agents to read whole. Raises edit risk | untracked | L | stats |
| TD-22 | Protocol gaps | The capability matrix shows `dmx.bstats` accumulators missing methods: `CategoricalDistribution` lacks `key_merge` and `key_replace`, `DirichletDistribution` lacks `initialize` and `acc_to_encoder`, `GammaDistribution` lacks `acc_to_encoder`. `SelectDistribution` (stats) and `DiagonalGaussianDistribution` (bstats) take no `keys` | These fits can't share parameters across nodes or run through every driver. Tracked by `BSTATS_ACCUMULATOR_GAPS` in `tests/harness/` | untracked | S | bstats, stats |
| TD-23 | Docs, tests | The Fisher support table in `docs/utils/fisher_embedding.rst` and its registry (`tests/stats/fisher_score_test.py`) have no `dmx.stats` case for `NullDistribution`, though `has_fisher_score` is True | The table understates stats support | untracked | S | stats |
| TD-25 | Agents | The three harness agents run as local Claude Code scheduled tasks (created 2026-11-30; only the doc gardener is enabled) but can do nothing until the harness branch is merged to `origin/main`, and they only run while the desktop app is open. The first run needs tool approvals | Plans, debt rows, and quality grades stay stale until the merge and the first approved run. The weekly `harness.yml` run flags drift in the meantime | untracked | S | harness |
| TD-24 | Layering | `dmx.torch_stats.hmm` imports `dmx.stats.markovchain`, the only import between model backends. It is allowlisted in `harness/check_imports.py` | The torch backend isn't independent of the NumPy backend, which `ARCHITECTURE.md` says it is | untracked | S | torch_stats |
| TD-29 | `agent/privacy_filter` | Numbers are never redacted by value (D12), so min, max, and quantiles of a `sensitive` numeric field are shared as aggregates. Non-string category values (integer labels) get no `cat_N` alias. Only exact keys and whole words are matched, so a name inside a compound identifier such as `dept_counts` is not aliased, and above 2,000 protected values a multi-word value embedded in a longer string is missed | A sensitive numeric field leaks its extremes. Tool authors must build keys and messages from `PrivacyFilter.label`. Tools that return extremes of a sensitive field need an opt-out | untracked | M | agent |
| TD-30 | `agent/privacy_filter` | The filter protects values of a low-cardinality field only after a stored schema marks it `sensitive` or `id`. `propose_schema` (#222) stores a schema and protects `id` fields, but the user or agent must flag `sensitive` fields with `update_schema`. Images are not filtered after they are drawn: `embed`, `cluster_summary`, and `search_depth` (#224) show only component numbers, ranks, and labels from `PrivacyFilter.label`, but any later plot tool must do the same. The filter loads every stored dataset when the dataset or schema set changes | A sensitive low-cardinality field is visible until it is flagged. A plot can leak real names or categories at `aliased`. Large sessions pay a rescan cost | untracked | M | agent |
| TD-31 | `agent/data_tools` | `load_table` passes no reader options (separator, header, `na_values`), and `profile_table` scans the whole table with no subsampling above the D11 target of 100k rows. The store does not link a dataset to its schema, so `profile_table` needs an explicit `schema_id`. `infer_schema` ignores columns of nested list literals, such as `data/process_sequences` | An agent cannot load an oddly delimited file or profile a very large table interactively, and has to pass ids by hand | untracked | S | agent |
| TD-32 | `stats`, `bstats` categorical | A categorical value that appears only in held-out rows has zero probability (`DEFAULT_PSEUDO_COUNT` does not cover it), so held-out log-likelihood is `-inf`. In `dmx.bstats.dpm` all-`-inf` rows also produce `NaN` and a `RuntimeWarning` in the responsibilities (`dpm.py:220`). Found in #223 | `fit_model` with the default validation split fails on any table with a high-cardinality categorical field (both `data/search_depth` and `data/malware` have one) until that field is ignored or `validation_fraction` is 0 | untracked | M | stats, bstats |
| TD-33 | `agent/fit_tools` | Fit tools run to completion inside one call: progress events are summarized in the result, not streamed as MCP progress notifications, and there is no cancel or time limit. `compare_models` ranks stored scores and cannot rescore models on new data or run k-fold | A long fit blocks the server and the client sees no progress until it ends. Models fit on different splits can't be ranked | untracked | M | agent |
| TD-34 | `agent/explore_tools` | `embed` colors only by component (no color-by-field, which would print category values), and `search_depth` scores joint density over a random pool, so it cannot use the posterior-predictive route `P(target given query)` that the search-depth reference compares. `htsne` is O(n²) and is held down by `max_points` | A user cannot color an embedding by a field they care about, and the routing comparison in `_references/variable-sequence-length-search-depth.md` is only partly reproducible | untracked | M | agent |
| TD-35 | `agent/export_tools` | `export_code` rebuilds only `fit_model` and `auto_model` fits (models registered by hand have no `fit_config`), checks only the row count of the data (no content hash), and matches the registered scores only on the same machine and package versions. A column name over about 70 characters would break the 88-column limit of the generated schema literal | An exported script run on changed data or another stack can differ silently or fail to lint | untracked | S | agent |
| TD-36 | `agent/fit_tools`, `tabular/schema` | `fit_model` and `auto_model` take no `keys`, and a schema cannot name one, so the tools cannot fit models that share parameters across groups. The keys playbook sends users to `export_code` and hand-written code, and a hand-edited model is not registered | Keyed mixtures (rule DM-08) cannot be fit, compared, or exported through the tools | #330 | M | agent |
| TD-37 | `harness/gen_skills.py`, `tests/harness/test_skills.py` | The reference check is syntactic: it verifies tool names and their argument names, `dmx.*` names and imports, and that bare call names are defined somewhere in `src/dmx`. It does not check bare tokens such as result fields, prose claims, or that a playbook's advice matches tool behavior. The generator owns all of `.codex/skills/` and `.claude/skills/` and deletes any file it did not produce, and it adds no agent-specific front matter beyond Codex's `openai.yaml` | A skill can describe a tool result field that does not exist, and a skill added by hand to those folders is removed on the next run | untracked | S | skills |
| TD-38 | Skills playbooks | Only four MVP playbooks exist (choosing K, field families, keys, DPM). The roadmap also lists detecting missing dependence, search-depth direction choice, and when to scale out. Playbook rules DM-04 to DM-07 are still `proposed`, so the playbooks present them as heuristics | An agent has no written guidance for those three decisions, and the K advice has no benchmark behind it | #231, #253, #237 | M | skills |
| TD-39 | `agent/cli` | `dmx chat` is tested by building and checking commands, and by starting the written server config with an MCP client. On 2026-12-15 it was run live with the `claude` client (Claude Code) on `data/helpdesk` and worked end to end (see the comment on #338; version not recorded). Codex and mcphost have not been run live (those need a login or a model). The `claude` and `mcphost` flags come from `--help` and the mcphost README, and only the Codex `-c` syntax was checked against `codex mcp get`. The first message is not sent to `mcphost` | A client release that changes a flag breaks the launcher silently until someone runs it | #338 | S | agent |
| TD-40 | `agent/cli`, skills | The skills ship in the repository, not in the wheel, so a user who installs from PyPI and runs `dmx chat` outside a checkout gets the tools and the first message but not the `dmx-agent-workflow` skill. `skills/dist/AGENTS.md` has to be copied by hand | The agent works from tool descriptions alone, without the playbooks or the privacy guidance | untracked | M | skills |
| TD-41 | `agent/session`, notebook test | `tests/agent/test_session.py` runs the notebook by executing its code cells in-process, because `nbformat` and `nbclient` are not dev dependencies. Magics, cell outputs, and a real kernel are not tested, and `Session.show` is tested with IPython stubbed when IPython is absent | A notebook edit that only breaks in Jupyter passes CI | untracked | S | agent |
| TD-42 | `_benchmarks/mvp_eval` | The evaluation runs only through the `claude` CLI. No open-weight local model has been run, so the second half of #228's first acceptance criterion is open | The MVP claim "works with on-prem or open-weight models" (D1) has no evidence | #333 | M | agent |
| TD-43 | `tabular/infer`, `agent/data_tools` | A field of nested pairs, such as `[[time, "process_N"], ...]` in `data/process_sequences`, is given role `ignored`, so the repo's flagship sequence benchmark cannot be modeled through the tools. The MVP evaluation uses `subset_keys` instead | An agent can fit the other columns of such a table but not its sequences | #334 | M | agent |
| TD-45 | `agent/explore_tools` | `search_depth` scores each candidate by the joint density of the whole row with its target replaced, so every other field conditions the rank and `query_field` is only a direction label. Found by the Haiku run: two different query fields gave identical forward ranks | Retrieval results are described as "given the query field" but measure more than that. Docs, the tool text, and the skill now say so | #336 | M | agent |
| TD-46 | `agent/fit_tools`, skills | Haiku drew a conclusion from a `compare_models` result with `comparable=false` (subset_keys: baseline and mixtures fit under different schemas), although the skill says to fix the cause first. The leaderboard still ranks them | An agent can over-read a leaderboard it was warned about | untracked | S | agent |
| TD-48 | CI | The Python 3.13 test jobs segfault intermittently at startup, before pytest's header: with spark on 2026-12-02 and 2026-12-10, without spark on 2026-12-15. The crash happened with a freshly built venv (`Cache not found`), so it isn't a stale cache. Suspects: the coverage tracer (`--cov` is in `addopts`) or a native import (torch, numba, umap). `PYTHONFAULTHANDLER` printed nothing. #346 runs pytest under `-X faulthandler` and retries once with `--no-cov` on exit 139, with a warning | A PR can fail with no test failing. A retry that passes hides the flake. If it keeps recurring, find the crashing import | #348 | M | all |
| TD-49 | `stats` Fisher scores (#315) | Latent-family Fisher scores are whitened with 4096 model draws, which costs 0.1 to 1 s per call. With the whitening excluded, 20000 records took within about 2x of one `seq_log_density` pass for the Gaussian, hierarchical, tree HMM (numpy encoding) and association families, but 5 to 28x for the look-back HMM, the numba tree HMM and PLSI, and far more against the numba or sparse kernels of the integer and sparse association families (per-record Python loops and dense blocks). `HiddenMarkovModelDistribution` with `taus` has no score because its density ignores `taus` (#353). Measured 2026-12-15 on one core | The runtime acceptance criterion of #315 holds for some families only. Large corpora are slow to embed | #353 | M | stats |
| TD-47 | `docs/`, `dmx.tabular` | `dmx.tabular` has no user documentation page. `docs/agent.rst` mentions `infer_schema` and `load_table` as what the tools call, but nothing documents `Schema`, `FieldSpec`, the roles and families table, `InferenceConfig`, or `Table.to_records` for use from Python | A user who wants a schema without the agent has only docstrings and the tests | untracked | S | docs |

## Resolved

| ID | Debt | Resolved by |
|---|---|---|
| TD-03 | Observed `dmx.stats` families without a Fisher score (VMF, integer sets, edit sets, rankings, wrappers) | #314 (2026-12-15): 36 of 49 families define `seq_fisher_score`. The 13 left are latent-structure models (#315). Spearman is exact by enumeration, so it suits only small rankings; `IntegerMarkovChainDistribution` supports only `sequence_scaling="conditional"` |
| TD-13 | CI tested only Python 3.13 and the 3.10 job had never passed on GitHub | #346 (2026-12-15): the 3.10 job passed (it also found a real bug: `dmx chat -- ARGS` failed on Python < 3.12). 3.11 and 3.12 stay untested |
| TD-11 | Local "Issue N" dependency numbers in specs and issue bodies | H3 (2026-11-30): specs and 39 issue bodies use `#NNN`; map in `harness/generated/issue-map.md` |
| TD-12 | Tracked clutter at the root | H7 (2026-11-30): removed `pyproject.toml.backup`, `requirements.txt.backup`, `requirements.txt` (stale: no `mcp` or `matplotlib` extras, unreferenced) and `setup_and_test.py` (installed a `test` extra that no longer exists). Kept `doc_v1.1.1.pdf` (published docs artifact, may be linked; see #259) and `test_runner.sh` (documented in the README) |
| TD-21 | `dmx.utils` mixed primitives and drivers with nothing enforcing the split | H8 (2026-11-30): `harness/check_imports.py` declares each `dmx.utils` module's layer and fails on upward imports and unclassified modules |
| TD-18 | `CONTRIBUTING.md` commands differ from CI | H7 (2026-11-30): mypy, pylint, pytest, and MPI test commands now match `quality.yml` and `test.yml`; added the `harness/` checks |
| TD-44 | The live Claude runs and the evaluation parser were untested against real output | #228 (2026-12-01): the first live runs found and fixed five scorer bugs (compact JSON, an `[Image:]` line before results, Unicode minus, thousands commas, sentence-final decimals). The `--tools Skill`, `--setting-sources user,project`, and model guard worked; all three conversations completed on `claude-haiku-5.5`. Stored in `_benchmarks/mvp_eval/results/` |

## Rules

1. Add a row when you find debt you aren't fixing in the current PR. Give it
   the next free `TD-NN`, an owner, a size, and the grade it affects.
2. Prefer opening a GitHub issue and citing it in the row over `untracked`.
3. When an item is fixed, move its row to **Resolved** in the same PR and name
   what resolved it. Don't delete rows.
4. Every fix PR for a row should cite the `TD-NN` and the issue.
5. The weekly refresher (H10) will flag rows whose issue has closed and rows
   with `untracked` that are older than 30 days.
