# Changelog

All notable changes to dmx-learn are recorded here.

## Unreleased

Nothing yet.

## 1.2.1 (2026-12-17)

Structure search and model diagnostics. Planned as 1.3, released as 1.2.1: every
change below is additive, so it is a patch-level upgrade from 1.2.0.

### Added

- `dmx.search` package (#233): serializable structure nodes (`Composite`,
  `Mixture`, `Blocks`, `Coupled`, `Hierarchical`, `Keyed`, `TreeOverFields`,
  `Sequence`) with a versioned JSON form, `build_estimator(schema, node)`, and
  `node_records(table, schema, node)` to regroup rows for blocks. Builds only
  existing `dmx.stats` classes (D4). The grammar for the structure search (#234).
- Per-field fit diagnostics (#230): `dmx.search.diagnose_fields(table, schema,
  node)` scores each field of a `Composite` or `Mixture(Composite)` with k-fold
  held-out log-likelihood against single-field fits of every candidate family
  (including the `continuous`/`positive_continuous` swap), and returns a ranked
  list of family-swap suggestions with evidence (`FieldDiagnostics`,
  `.suggestions`, `.to_frame()`). The seed is reported on the result.
- Residual dependence matrix (#231): `dmx.search.residual_dependence(table,
  schema, node)` compares pairwise mutual information in the data with the MI a
  fitted `Composite` or `Mixture(Composite)` implies (sampled from the model),
  with a parametric-bootstrap noise floor, and returns the gap matrix
  (`ResidualDependence`, `.flagged`, `.to_frame()`, `.plot()` under `[viz]`).
  Continuous fields are binned, categorical fields pooled, and set, sequence and
  text fields reduced to their size. The seed is reported on the result.
- Component health diagnostics (#232): `dmx.search.diagnose_components(table,
  schema, node)` checks a fitted `Mixture(Composite)` for near-empty components,
  near-duplicate components (symmetric KL, Monte Carlo and family-generic), the
  posterior entropy, group-weight divergence for a group field (against a
  permutation floor), and irrelevant fields (component-field mutual
  information), and returns `ComponentHealth` with `.empty`, `.duplicates`,
  `.irrelevant`, `.flagged` and `.to_frame()`. Thresholds are named constants.
  The seed is reported on the result.
- Deterministic beam search (#234): `dmx.search.structure_search(table, schema,
  seed=...)` starts from the independence model and mixtures, turns the
  diagnostics' flags into moves (family swap, change K, drop an irrelevant field,
  split blocks or tree edge for residual dependence, keyed sharing for group
  weights), and keeps the best candidates by k-fold held-out log-likelihood (or
  BIC, AIC, ICL) with a one-standard-error rule. `SearchSteering` forbids move
  kinds, fixes families, adds start nodes, sets the K range, the objective and
  the beam, depth, fit and time budgets. Above 100,000 rows it searches a
  subsample and refits the top candidates on all rows (D11). The same seed gives
  the same path; the seed is reported. Returns a plain `SearchResult` with every
  candidate, its parent, the move and the diagnostic numbers behind it
  (`.lineage()`, `.leaderboard()`, `.to_dict()`). The synthetic suite gains a
  `structure_search` row.
- Multivariate Gaussian block node (#367): `dmx.search.GaussianBlock(fields)`
  builds a `MultivariateGaussianEstimator` over two or more `Gaussian` fields
  (not optional; anything else raises `StructureError`), alone or inside
  `Mixture` and `Blocks`. `split_blocks` now also proposes it for a flagged
  Gaussian pair, so `dependent_fields` is fitted with one component for the pair
  instead of 7. The node JSON version stays 1.
- SearchReport (#235): `dmx.search.SearchReport.from_result(result)` renders a
  search as a leaderboard with a confidence interval from the held-out folds,
  a lineage tree (every candidate with its move, the diagnostic that proposed it
  and its score change), the reason for the selection (including the
  one-standard-error rule), and warnings. A report that is not comparable says so
  in its own text. `.to_dict()`, `.to_json()` and `.to_markdown()` render it, and
  it holds field names and numbers, never data values. `SessionStore.add_report`
  registers it in the session (`reports/rep_NNN.json` and `.md`), with
  `load_report`, `report_markdown` and `list_reports`.
- Agent tools and playbooks for diagnostics and search (#236): `dmx-mcp` now has
  seventeen tools. `run_structure_search` runs the beam search and registers the
  report, the winning schema and the winning model (the tool does the
  registering, so `dmx.search` stays free of `dmx.agent`); `diagnose_model`,
  `propose_moves` and `residual_dependence` read a registered `composite` or
  `mixture` model (from `fit_model` or the search) and return per-field family
  evidence, component health, the moves the diagnostics propose with the numbers
  behind them, and the pairs of fields whose dependence the model misses (with a
  heatmap). Every tool takes a seed and reports it, and results pass through the
  privacy filter. New playbooks in `dmx-agent-workflow`: detecting missing
  dependence, reading a search report and steering the search; the keys playbook
  says what the `keyed_sharing` move does. `export_code` refused a searched
  model at first (supported in #370). The exploration tools read a searched
  model's records through its structure node.
- External baselines (#238) for the synthetic suite, in `tests/agent_bench/` (not
  in `src/dmx`): one-hot sklearn `GaussianMixture` and `BayesianGaussianMixture`
  with a change-of-variables and dequantization correction for held-out
  log-likelihood, and a StepMix latent class baseline. Their packages are in
  `_benchmarks/requirements-baselines.txt`, not in any dmx extra.
  `python -m tests.agent_bench.report` regenerates
  `_benchmarks/synthetic_suite/baselines.md` and states the search claim with the
  observed win rate (20 of 30 runs, 4 of 6 cases).
- Synthetic ground-truth benchmark suite (#237) in `tests/agent_bench/`: seeded
  generators with planted K, field families, field dependence, group-specific
  weights, anomalies, and an irrelevant field; held-out log-likelihood, adjusted
  Rand index, and structure-recovery metrics; a runner with the
  `get_dpm_mixture` baseline; and `python -m tests.agent_bench.run_suite` for the
  full offline run and results table (`_benchmarks/synthetic_suite/`). Test-side
  only; no change to `src/dmx`.
- Fisher scores (`seq_fisher_score`, `fisher_dim`, `fisher_field_slices`) for
  the remaining observed `dmx.stats` families (#314): `VonMisesFisherDistribution`,
  `IntegerBernoulliSetDistribution`, `IntegerBernoulliEditDistribution`,
  `IntegerStepBernoulliEditDistribution`, `SpearmanRankingDistribution`,
  `IntegerMarkovChainDistribution`, `SpikeAndSlabDistribution`,
  `DiracMixtureDistribution`, and the wrappers `WeightedDistribution`,
  `SelectDistribution`, and `ConditionalDistribution`. These families no longer
  raise `NotImplementedError` in `humap(representation="fisher")`.
- Fisher scores (`seq_fisher_score`, `fisher_dim`, `fisher_field_slices`) for
  the latent-variable `dmx.stats` families (#315): `GaussianMixtureDistribution`,
  `DiagonalGaussianMixtureDistribution`, `SemiSupervisedMixtureDistribution`,
  `JointMixtureDistribution`, `HierarchicalMixtureDistribution`,
  `TreeHiddenMarkovModelDistribution`, `LookbackHiddenMarkovDistribution`,
  `ICLTreeDistribution` (exact, it is an observed tree),
  `HiddenAssociationDistribution`, `IntegerHiddenAssociationDistribution`,
  `SparseMarkovAssociationDistribution`, `LDADistribution`, and
  `IntegerPLSIDistribution`. Latent families use per-record expected
  sufficient statistics, whitened with deterministic draws from the model.
  `HiddenMarkovModelDistribution` with `taus` still raises
  `NotImplementedError` (its density ignores `taus`, #353). `LDADistribution`
  scores use the variational posterior of its density, so they are not exactly
  centered.

### Documentation

- `docs/whats_new.rst` now has a 1.2.1 section above the 1.2 one: the search, the
  diagnostics, the report, the agent tools, the benchmark result (20 of 30 runs,
  4 of 6 cases), upgrade notes, and known limits. Epic 5 (#229) is closed; its
  record is `harness/exec-plans/completed/diagnostics-search.md`.

### Changed

- The sdist now includes the docs PDF built for the release (`docs/_pdf/*.pdf`,
  not tracked in git). The wheel is unchanged. `doc_v1.1.1.pdf` is removed from
  the repository root. Release steps are in `CONTRIBUTING.md`.
- Locked a single `torch` per Python version in `poetry.lock`. The old lock
  selected `torch` 2.7.1 and 2.11.0 together on Python 3.12 and 3.13, which
  crashed the 3.13 CI jobs (TD-48). `dmx.torch_stats` now calls
  `torch.linalg.cholesky`, because newer torch removed `torch.cholesky`.

### Fixed

- Aliased privacy level (#371, TD-51): a column name shorter than three
  characters (`x`, `id`) is now replaced inside longer strings too, as a whole
  word, so search tool text (structure labels, reports, warnings) no longer
  shows it while other columns are tokens. `Replacer` takes `inline_short` and
  `AliasMap.short_columns()` lists the names.

- `export_code` for models from `run_structure_search` (#370, D34): the script
  applies the winning schema, builds the winning structure node (blocks
  included) and refits it with `dmx.search.fit_candidate` and the recorded
  seeds, then prints `train_ll` and `search_score`, which equal the stored
  scores. `fit_config` of a searched model gains `stage`; a winner refit after
  a subsampled search is refused with the cause (its warm start cannot be
  recreated). `expected` gains `search_score` for a searched model.

## 1.2.0 (2026-12-15)

### Changed

- `optimize` and `iterate` (`dmx.utils.estimation`) and the MPI
  `optimize_mpi` helpers no longer share one import-time
  `RandomState()` default across calls; `rng` now defaults to `None`, and each
  unseeded call gets its own reported seed. Calls that pass `rng` or `seed` are
  unchanged.
- `torch_utils.estimation.optimize` and `optimize_mp`, and
  `dmx.utils.vector.row_choice`, no longer draw from NumPy's global random
  state when no seed or `rng` is given.
- **Packaging: pyspark is no longer a core dependency.** A plain
  `pip install dmx-learn` no longer pulls in pyspark (or its Java runtime
  requirement), and `import dmx`, `dmx.stats`, `dmx.bstats`, and
  `dmx.utils.estimation` work without it. Spark support moved to new extras:
  - `spark`: pyspark
  - `distributed`: pyspark and mpi4py
  - `all`: now also includes pyspark

  If you use Spark RDDs, `dmx.stats.rdd_sampler`, or the Spark examples,
  install the extra with `pip install dmx-learn[spark]` (or
  `poetry install -E spark`). Importing `dmx.stats.rdd_sampler` without
  pyspark raises an `ImportError` with this install hint. The estimation
  helpers still accept RDDs unchanged when pyspark is installed.

### Added

- **The expert agent** (`dmx.agent`, extra `agent`). `pip install
  "dmx-learn[agent]"` installs everything it needs: the MCP SDK, matplotlib, and
  umap-learn. See `docs/agent.rst` and `docs/cli.rst`.
  - `dmx-mcp`, an MCP server on stdio that works with any MCP client, including
    clients for on-premises and open-weight models. It serves thirteen
    deterministic tools: `ping`, `version`, `load_table`, `profile_table`,
    `propose_schema`, `update_schema`, `fit_model`, `auto_model`,
    `compare_models`, `embed`, `cluster_summary`, `search_depth`, and
    `export_code`. The model chooses structure and explains; the tools run the
    fits, report seeds, and compute every number.
  - A session directory (`.dmx/` by default) with a dataset, schema (stored by
    content hash), and model registry, model lineage, and an append-only
    experiment log. A server restart reloads every model identically.
  - Tiered privacy enforced in the tool layer: `summaries` (default),
    `aliased` (column names and category values become stable tokens), and
    `full`. Fields marked `sensitive` or `id` have their string values redacted.
  - Seeded, held-out scoring in `fit_model` and `auto_model` (BIC, AIC, ICL, and
    held-out log-likelihood per observation), a `compare_models` leaderboard,
    and `embed` (Fisher-feature `humap` by default, UMAP on the posterior when a
    family has no Fisher score, or `htsne`), `cluster_summary`, and
    `search_depth`, each with a PNG and its saved path.
  - `export_code` writes a standalone script that refits a registered model and
    prints log-likelihoods equal to its stored scores (same machine and package
    versions).
  - `dmx chat TABLE`, a thin launcher that starts Claude Code, Codex, or
    `mcphost` with `dmx-mcp` attached and a first message that names your table;
    `--print-config` prints the configuration for any other client. Installs the
    `dmx` console script.
  - `dmx.agent.Session`, the same tools as methods for Python and Jupyter, with
    the same privacy filter and experiment log.
  - Agent skills with one source in `skills/src/`, generated for Claude Code
    (`.claude/skills/`) and Codex (`.codex/skills/`) by
    `python harness/gen_skills.py`, and an agent-agnostic
    `skills/dist/AGENTS.md`. `dmx-agent-workflow` drives the tools; its playbooks
    cover choosing K, field families, keys, and when to use a Dirichlet-process
    mixture.
  - An evaluation in `_benchmarks/mvp_eval/`: three scripted conversations,
    scored by code. All three completed on Claude Haiku 5.5, and every exported
    script reproduced its registered scores. No open-weight model has been
    evaluated yet.
  - Known limits are listed in `docs/agent.rst` (unseen categories in the
    validation split, no keys in the tools, nested sequence fields, and
    `search_depth` conditioning on every other field).
- **`dmx.tabular`**: typed tables without one-hot encoding. `Schema` and
  `FieldSpec` with roles and a versioned JSON round trip; `infer_schema` with a
  reason for every field and `InferenceConfig` thresholds; candidate families
  per role (`build_estimator` for `dmx.stats` and `dmx.bstats`); `load_table`
  and `Table.to_records(schema)`; and `Schema.to_estimator` for composite,
  mixture, and Dirichlet-process structures.
- **Fisher-geometry `humap`.** `humap(..., representation="fisher")` embeds
  each record by its posteriors plus its whitened Fisher score under its most
  probable components, so records are spread out by where they sit inside a
  cluster, not only by which cluster they belong to. The default stays
  `representation="posterior"`, and existing calls are unchanged.
  - New keyword-only options on `humap` and `humap_mpi`: `fisher_scale`
    (default `1 / p_eff`), `top_m` (default 3), `fisher_options`, and
    `return_embedding`. In Fisher mode the default UMAP metric is
    `"euclidean"`, fields are balanced by their dimension
    (`balance_fields=True`), and the fourth return value is the sparse feature
    matrix.
  - `humap_transform(fit, mix_model, new_data, embedding=None)` places new
    records in a fitted embedding.
  - `dmx.utils.fisher`: `FisherScoreOptions`, `has_fisher_score`,
    `FisherEmbedding`, `fisher_embedding` (chunked, with optional
    posterior-weighted whitening and `like=` for new records), and
    `EmpiricalFisherWhitener`.
  - Distributions gain `seq_fisher_score`, `fisher_dim`, and
    `fisher_field_slices`. They are implemented for the `dmx.stats` leaves,
    combinators, variable-length families, nested mixtures and HMMs, and for
    the `dmx.bstats` families used by the automatic DPM. Mixtures gain
    `seq_fisher_embedding`.
  - Distributed computation: `dmx.mpi4py.utils.fisher.fisher_embedding_mpi`
    and `dmx.utils.spark.fisher_embedding_rdd` reproduce the local rows bit
    for bit (without `whiten`).
  - Docs: user guide in `docs/utils/fisher_embedding.rst`, example
    `examples/utils_examples/humap_fisher_example.py`, and the benchmark
    `_benchmarks/fisher-humap.md`.
- New optional extras:
  - `viz`: matplotlib, for plotting helpers
  - `agent`: the official MCP Python SDK (`mcp`), everything in `viz`, and
    `umap-learn` (the `embed` tool), for the `dmx-mcp` expert agent server
  - `all`: now also includes matplotlib and mcp

  The core installation still has no matplotlib or mcp dependency.
- `dmx.utils.optional`, a shared helper for optional dependencies.
  `require_optional()` (with `require_matplotlib()` and `require_mcp()`
  wrappers) raises an `ImportError` naming the extra to install, and
  `is_available()` checks for a package without importing it. The Spark and
  PyTorch guards now use it, so their messages share one format; the PyTorch
  message previously suggested `poetry install --with torch`, which is not a
  valid command for an extra.
- `dmx.utils.spark` with `is_rdd()`, which detects RDDs without importing
  pyspark, and `require_pyspark()`, which raises an actionable install hint.
- `num_params()` on every `dmx.stats` distribution. It returns the number of
  free parameters the estimator fits, for use in BIC, AIC, and ICL. A
  probability vector over `K` values counts `K - 1`; support bounds,
  dimensions, and other fixed structure count 0. Combinators (composite, the
  mixture family, optional, sequence, conditional, the HMM variants, the ICL
  tree, and others) add up their children. Parameters tied through estimator
  `keys` are counted once. `IgnoredDistribution` and `NullDistribution` return
  0. Custom distributions implement the `_num_params(seen_keys)` hook; the base
  class raises `NotImplementedError` until they do. Existing behavior is
  unchanged.
- `num_params()` on every `dmx.bstats` distribution, using the same rules and
  `_num_params(seen_keys)` hook as `dmx.stats`. A likelihood counts the
  parameters its estimator fits; its attached prior is fixed metadata and is
  not counted. Distributions used as priors (Beta, Gamma, Dirichlet,
  NormalGamma, and others) count their own hyperparameters. Keys on Bernoulli,
  geometric, Poisson, optional, and composite distributions are counted once.
- `DirichletProcessMixtureDistribution.num_params()` counts the full
  truncation (`K - 1` weights plus all `K` components; the concentration is not
  counted). New `effective_num_components(min_weight)` and
  `effective_num_params(min_weight)` count only the components with
  `w >= min_weight`. With `min_weight = mix_threshold_count / len(data)` they
  match the components `get_dpm_mixture` keeps and the `num_params()` of the
  mixture it returns. `get_dpm_mixture` itself is unchanged.
- `dmx.utils.scores`, model scoring helpers for `dmx.stats` and `dmx.bstats`
  models. `heldout_log_likelihood(model, data)` scores held-out data;
  `kfold_log_likelihood(data, estimator, k, seed)` refits on each training
  fold with `optimize` and scores the held-out fold, reproducibly from `seed`;
  `bic`, `aic`, and `icl` return information criteria on the deviance scale
  (lower is better: `-2 * LL + p * ln(n)`, `-2 * LL + 2 * p`, and BIC plus twice
  the posterior assignment entropy from `seq_posterior`). Results are frozen
  dataclasses and nothing is printed. The criteria take an optional
  `num_params` override, for example a DPM's `effective_num_params()`.
- Quiet fitting and embedding. `optimize`, `best_of`, `iterate`, and
  `hill_climb` (in `dmx.utils.estimation` and `dmx.bstats.bestimation`), the
  MPI `optimize_mpi` and `best_of_mpi`, `get_dpm_mixture`,
  `get_dpm_mixture_mpi`, `prepare_mixture_model`, `htsne`, `dpmsne`, `humap`,
  and `humap_mpi` take `verbose: bool = True` and an optional
  `progress_callback`. The default output is unchanged; `verbose=False` writes
  nothing to standard output or error. Every progress message is also logged
  at `DEBUG` on the module's logger (silent unless logging is configured), and
  the callback receives a `dmx.utils.progress.ProgressEvent` for every
  iteration (independent of `print_iter`), with `to_dict()` for JSON. Existing
  `out=` arguments work as before.
- Seed discipline on every stochastic entry point, with an audit table on the
  new "Seeds and reproducibility" docs page. Fitting helpers (`optimize`,
  `best_of`, `iterate` in `dmx.utils.estimation`, `dmx.bstats.bestimation`, and
  `dmx.mpi4py.utils`, plus `get_dpm_mixture` and `prepare_mixture_model`) gain a
  `seed` argument next to `rng`; passing both raises `ValueError`. With
  neither, a fresh seed is drawn from OS entropy instead of NumPy's global
  state, and the seed used is reported as a `"start"` progress event and a
  DEBUG log record (`htsne`, `dpmsne`, and `humap` report their `seed` the same
  way; MPI helpers broadcast a drawn seed from rank 0). Samplers record their
  seed as `sampler.seed`, so `dist.sampler(seed=sampler.seed)` reproduces an
  unseeded sampler. New `dmx.utils.seeding` helpers: `new_seed`,
  `resolve_seed`, `resolve_sampler_seed`, and `resolve_rng`.

### Fixed

- `dmx chat TABLE --client X -- ARGS` works on Python 3.10 and 3.11. Older
  argparse rejected the client arguments after `--`; `dmx.agent.cli.main` now
  splits at `--` itself.

- `humap` no longer shares the module-level `DEFAULT_UMAP` dictionary with
  UMAP when `umap_kwargs` is None, so per-call changes do not leak into later
  calls. The unused module-level `umap_model` was removed.

- The pylint quality gate passes again. A late import in `dmx.bstats` (added
  when pyspark moved to the `spark` extra) failed `pylint src/dmx/bstats`, and
  `pylint examples` linted only `examples/__init__.py` because the example
  folders were not packages. Each example folder now has an `__init__.py`, so
  all example files are linted; they still run as scripts.
