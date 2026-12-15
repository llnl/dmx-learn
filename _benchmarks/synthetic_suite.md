# Synthetic Ground-Truth Suite (#237)

Cases with planted structure, so a method's answer can be scored against the
truth. Code is in `tests/agent_bench/`; the epic plan is
`harness/exec-plans/active/diagnostics-search.md`.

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

Methods are registered in `tests.agent_bench.runner.METHODS`. Today that is
`get_dpm_mixture`; #234 adds the search driver and #238 the external baselines.
Results of the full run: [synthetic_suite/results.md](synthetic_suite/results.md).

## First reading (get_dpm_mixture, 5 seeds)

It recovers K and the clusters on `planted_k` and `redundant_field`, but
overshoots K on `wrong_family` (6 to 7 components for a planted 2) and
`dependent_fields` (7 to 8 for a planted 1), where one flexible mixture stands in
for a missing family or dependence. These are the gaps diagnostics and search
(#230 to #234) should close.
