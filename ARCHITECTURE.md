# Architecture

This document maps the `dmx` packages, their layers, and which way imports may
go. It describes the code **as it is today**, plus the layers the expert-agent
roadmap adds. Product direction is in
[`harness/exec-plans/active/expert-agent.md`](harness/exec-plans/active/expert-agent.md) §3. Scope and
non-goals are in [`docs/scope.rst`](docs/scope.rst).

## Layers

```
 Layer 4  dmx.agent     MCP server, session, registry, tools      (done: #218)
 Layer 3  dmx.explore   profiles, queries, anomalies, embeddings  (planned: #239)
 Layer 2  dmx.search    grammar, diagnostics, beam search; SearchReport  (#233 to #235 done; #236 next)
 Layer 1  dmx.tabular   load_table, Schema/FieldSpec, to_records  (done: #211)
 ───────────────────────────────────────────────────────────────────────────────
 Layer 0  engine (exists)
   0c  drivers     dmx.utils.{estimation, automatic, scores, metrics, htsne, humap}
                   dmx.mpi4py.*   dmx.torch_utils.estimation
   0b  models      dmx.stats  dmx.bstats  dmx.torch_stats
   0a  primitives  dmx.arithmetic
                   dmx.utils.{vector, special, optsutil, seeding, progress,
                              optional, spark, fisher, _fisher_*}
                   dmx.torch_utils.{vector, optsutil}
```

**Import rule: a layer may import only from layers below it.** Layer 0 never
imports layers 1–4, and every layer must keep working without the agent. CI
enforces this with [`harness/check_imports.py`](harness/check_imports.py). Its
`LAYERS` table is the source of truth for which module is in which layer, and a
module that no layer claims fails the check. The model backends (`stats`,
`bstats`, `torch_stats`) also may not import each other. The one exception
today is `dmx.torch_stats.hmm` importing `dmx.stats.markovchain` (TD-24).

### The `dmx.utils` boundary

`dmx.utils` is one package that spans two sublayers. `stats` and `bstats`
import the primitives (`vector`, `special`, `fisher`, `seeding`, and others).
The drivers (`estimation`, `automatic`, `scores`, `metrics`) import `stats`
and `bstats`. That works because primitives never import models, and the
layer check now keeps it that way. When you add a `dmx.utils` module, you
declare its layer in `harness/check_imports.py`:

- A `dmx.utils` module imported by `stats` or `bstats` is a primitive. It must
  not import `dmx.stats` or `dmx.bstats`, even inside a function.
- A new fitting or exploration helper is a driver (0c). Once
  `dmx.search` or `dmx.explore` exists, it goes there instead of `dmx.utils`.

## Layer 0 in detail

### 0b: models

Every distribution follows one protocol, defined in `dmx/stats/pdist.py`
(`dmx/bstats/pdist.py` for the Bayesian variants):

| Class | Role | Key methods |
|---|---|---|
| `*Distribution` | Fitted model | `log_density`, `seq_log_density`, `sampler`, `estimator`, `dist_to_encoder`, `num_params`, `seq_fisher_score` / `fisher_dim` (where implemented), `__str__` (round-trips via `eval`) |
| `*Estimator` | Spec of what to fit (structure, keys, pseudo-counts) | `accumulator_factory`, `estimate` |
| `*Accumulator` | Sufficient statistics | `update`, `seq_update`, `initialize`, `seq_initialize`, `combine`, `value`, `from_value`, `key_merge`, `key_replace`, `acc_to_encoder` |
| `*DataEncoder` | Records → vectorized encoding | `seq_encode` |
| `*Sampler` | Draws with a seed | `sample` |

Composition is the core design. `CompositeDistribution`, `MixtureDistribution`,
`HiddenMarkovModelDistribution`, `SequenceDistribution`,
`OptionalDistribution`, and others take child distributions. Estimators nest
the same way. **Keys** tie parameters together across nodes (see
[`_references/keys-and-parameter-sharing.md`](_references/keys-and-parameter-sharing.md)).

Because every model reduces to accumulators with `combine`, the same estimator
runs locally, under MPI (`dmx.mpi4py`), and on Spark (`dmx.utils.spark`,
`dmx.stats.rdd_sampler`). **This is the scope invariant: anything new must be a
closed-form or variational sufficient-statistics model that runs through
`seq_update`.**

- `dmx.stats` has about 55 families, from classical to latent-structure
  models (mixtures, HMM variants, tree HMM, ICL tree, LDA, PLSI, sets,
  rankings).
- `dmx.bstats` has conjugate-prior and variational versions plus the DPM
  (`dpm.py`). `bestimation.py` is its fitting loop.
- `dmx.torch_stats` is a GPU and autograd subset that mirrors a slice of the
  `dmx.stats` families.

### 0c: drivers

| Module | What it does |
|---|---|
| `utils/estimation.py` | `optimize`, `best_of`, `hill_climb`, `partition_data` (EM loops for `dmx.stats`) |
| `bstats/bestimation.py` | Same for `dmx.bstats` |
| `utils/automatic.py` | `DatumNode` schema guess, `get_estimator`, `get_dpm_mixture` |
| `utils/scores.py` | Held-out / k-fold LL, BIC, AIC, ICL (uses `num_params`) |
| `utils/htsne.py`, `utils/humap.py` | Posterior and Fisher-geometry embeddings |
| `utils/metrics.py` | `ranking_depth`, ROC, classification helpers |
| `mpi4py/utils/*` | MPI versions: `optimize_mpi`, `best_of_mpi`, `get_dpm_mixture_mpi`, `humap_mpi` |

Every stochastic driver accepts and reports a seed (`utils/seeding.py`,
[`docs/seeds.rst`](docs/seeds.rst)). It also accepts `verbose=` and
`progress_callback`, which emit `utils/progress.ProgressEvent`. Library code
does not `print`.

## Dependencies and extras

Core depends on numpy, scipy, numba, mpmath, and pandas. Everything else is an
extra, imported through the guards in `dmx.utils.optional` and
`dmx.utils.spark`, which raise an `ImportError` naming the extra to install:

| Extra | Brings | Used by |
|---|---|---|
| `torch` | torch | `torch_stats`, `torch_utils` |
| `optional` | mpi4py, umap-learn | `mpi4py`, `humap` |
| `spark` / `distributed` | pyspark (+ mpi4py) | `utils/spark.py`, `stats/rdd_sampler.py` |
| `viz` | matplotlib | plotting helpers |
| `agent` | mcp, matplotlib | `dmx.agent` |

Importing `dmx.stats` must never pull in an extra.

## Tests

The `tests/` tree mirrors `src/dmx/` (`stats/`, `bstats/`, `torch_stats/`,
`utils/`, `mpi4py/`). Stats tests share a harness that checks the protocol
for each family. Answer keys live in `tests/answerkeys/`. The `mpi4py` tests
run two ways:

- Under plain pytest, with size-1 fakes from `conftest.py`.
- Under `mpiexec -n 4` for the answer-key tests.

`tests/fisher_contract.py` defines the Fisher-score contract every family with
`seq_fisher_score` must meet.

## Where new work goes

| You are adding… | Put it in | Also update |
|---|---|---|
| A distribution family | `dmx/stats/<name>.py` (+ `bstats` twin if conjugate) | `__init__` exports, tests via the shared harness, `docs/stats/`, then regenerate `harness/generated/capability-matrix.md` |
| A fitting or scoring helper | `dmx/utils/`; structure nodes and builders in `dmx/search/` | `docs/utils/`, `docs/search.rst` |
| CSV/DataFrame handling | `dmx/tabular/` (#211) | — |
| A query or explore function | `dmx/explore/` (#239) | — |
| An agent tool | `dmx/agent/`, with a privacy filter (D8) | `docs/agent.rst`, `skills/src/dmx-agent-workflow/` |
| Modeling knowledge for agents | `_references/` (evidence), `skills/src/` (workflow skills, one source; `.codex/skills/` and `.claude/skills/` are generated), `harness/knowledge/` (rules as data, each citing evidence) | `AGENTS.md` if it's a new entry point; run `python harness/gen_skills.py` after a skill edit |
