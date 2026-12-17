# Synthetic Ground-Truth Suite (#237)

Cases with planted structure, so a method's answer can be scored against the
truth. Code is in `tests/agent_bench/`; the epic plan is
`harness/exec-plans/completed/diagnostics-search.md`.

## Cases

| Case | Planted | Used by |
|---|---|---|
| `planted_k` | K=3 over Gaussian, categorical, and Poisson fields | #234, #238 |
| `wrong_family` | log-normal field modeled as Gaussian by default | #230 |
| `dependent_fields` | K=1, two coupled Gaussian fields, blocks `((0,1),(2,))` | #231, #234 |
| `group_weights` | 2 components, 3 groups with different weights | #232, #234 |
| `anomalies` | 2 components with a few extreme rows | #232 |
| `redundant_field` | K=3 plus a field independent of the component | #232 |

Every generator takes `seed` (reported as `Case.seed`; the same seed gives the
same case). Categorical values and counts are built so held-out rows never hold
a value unseen in training (TD-32); counts are capped at 20 for that reason.

## Metrics

- **Held-out LL:** mean log-likelihood per held-out record
  (`dmx.utils.scores.heldout_log_likelihood`).
- **ARI:** adjusted Rand index of the argmax posterior component against the
  planted component, on training records.
- **Structure recovery:** defined in
  [evaluation-rubric.md](evaluation-rubric.md#structure-recovery)
  (decision D23).

## Running

```bash
poetry run pytest tests/agent_bench                       # fast subset (CI)
poetry run python -m tests.agent_bench.run_suite          # one seed, small
poetry run python -m tests.agent_bench.run_suite --full   # 5 seeds, n_train=1000
```

Methods are registered in `tests.agent_bench.runner.METHODS`: `get_dpm_mixture`
and `structure_search` (#234, default steering, schema inferred from the case; a
first field planted as a group key gets the `group_key` role). The external
baselines (#238) are in `tests/agent_bench/baselines.py`. For `structure_search`, `k_hat` is the largest mixture in the
chosen structure, and the field blocks are the blocks of a `Blocks` node (one
block holding every field when the structure does not split). The ARI is NaN when
the chosen model has no single latent class (independent blocks, or `Keyed`).
Results of the full run: [synthetic_suite/results.md](synthetic_suite/results.md).

## First reading (get_dpm_mixture, 5 seeds)

It recovers K and the clusters on `planted_k` and `redundant_field`, but
overshoots K on `wrong_family` (6 to 7 components for a planted 2) and
`dependent_fields` (7 to 8 for a planted 1), where one flexible mixture stands in
for a missing family or dependence. These are the gaps diagnostics and search
(#230 to #234) should close.

## Reading with `structure_search` (5 seeds, n_train 1000)

Mean over the five seeds of held-out LL, structure score, and exact K:

| Case | get_dpm_mixture | structure_search |
|---|---|---|
| `planted_k` | -5.594, 1.00, 1.0 | -5.574, 1.00, 1.0 |
| `wrong_family` | -3.859, 0.00, 0.0 | -3.666, 1.00, 1.0 |
| `dependent_fields` | -2.812, 0.00, 0.0 | -2.678, 1.00, 1.0 |
| `group_weights` | -3.792, 0.60, 0.2 | -2.690, 1.00, 1.0 |
| `anomalies` | -3.081, 0.30, 0.0 | -3.088, 0.40, 0.0 |
| `redundant_field` | -4.726, 0.93, 0.8 | -4.721, 1.00, 1.0 |

The search has the higher held-out LL on 25 of 30 runs. The `group_weights` gain
is the keyed structure. The `wrong_family` gain is mostly the schema: inference
already gives the positive field `LogGaussian`, so the suite does not start from
the wrong family (the swap is tested in `tests/search/test_beam.py`). On `planted_k`,
`dependent_fields`, `anomalies` and `redundant_field` the two are close. On
`dependent_fields` the search fits the block as one full-covariance Gaussian
(`GaussianBlock`, #367, D32), K=1 on all five seeds; before that node it used 7
components for the pair. On `anomalies` it keeps a third component for the
outliers, as the DPM does. This is a first reading
on these six in-house cases. It is not the search claim, which also needs the external
baselines (#238).

## External baselines (#238)

Install the benchmark-only packages and regenerate the comparison with one command:

```bash
pip install -r _benchmarks/requirements-baselines.txt
poetry run python -m tests.agent_bench.report          # 5 seeds, n_train=1000
poetry run python -m tests.agent_bench.report --fast   # one seed, small
```

It writes [synthetic_suite/baselines.md](synthetic_suite/baselines.md) and
`baselines.csv`. The baselines are `onehot_gmm` and `onehot_bgmm` (sklearn on
standardized one-hot data, with a change-of-variables correction for held-out LL)
and `stepmix`; the report explains how their numbers are made comparable (D31).

Reading (5 seeds): `structure_search` has the best held-out LL in 19 of 30 runs and
wins 4 of 6 cases, so the claim is supported under the definition in the rubric. It
beats both sklearn baselines in all 30 runs, `get_dpm_mixture` in 23 and StepMix in
21. The two cases it loses: `dependent_fields`, where StepMix's full-covariance
Gaussian fits the coupled pair with one component and the search needs 7 (#367);
and `anomalies`, a tie within 0.01 nats. On `planted_k` and `redundant_field` the
margins over StepMix are 0.03 and 0.005 nats, which is close. These are in-house
cases, and the sklearn rows are approximate.
