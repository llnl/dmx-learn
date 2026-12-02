# Playbook: choosing K and trusting clusters

Use this when the user wants clusters, or when a mixture is the primary model.
The tools score; you decide. Evidence for the restart and pseudo-count advice is
in [`init-suffstats-pseudocounts.md`](../../../../_references/init-suffstats-pseudocounts.md).
Rules DM-04 to DM-07 in `harness/knowledge/diagnostic_moves.json` are
**proposed**, not validated: they come from the roadmap and no benchmark has
tested them yet (the synthetic suite is #237). Present them as heuristics.

## 1. Fit a small grid on one split

1. Fit the baseline once: `fit_model(structure="composite")`.
2. Fit `structure="mixture"` for a short grid of `k`, for example 2, 3, 4, 6, 8.
   Give every fit the **same** `dataset_id`, `schema_id`, and `split_seed`.
   Otherwise `compare_models` reports that the models are not comparable.
3. `compare_models` on the baseline and the whole grid.

## 2. Read the leaderboard

- Held-out log-likelihood per observation is the main criterion (the `auto`
  sort uses it when every model has one). Prefer the smallest `k` whose
  held-out score is close to the best, not the numerically largest `k`.
- BIC and ICL use only training rows and penalize parameters. ICL also penalizes
  overlapping components. If held-out score keeps rising but ICL peaks earlier,
  the extra components overlap; say so.
- If the mixture does not beat the composite baseline on held-out score, there
  is no evidence of latent structure in these fields. Report that
  (DM-07, proposed).
- Fits with `validation_fraction=0` have no held-out score. Say you are
  comparing by BIC only.

## 3. Check the chosen model

Run `cluster_summary` on the finalist, then:

| Signal | Reading |
|---|---|
| A component with weight under about 1/k of an even share, or a very small `hard_count` | Probably too many components (DM-04, proposed). Try a smaller `k` or a DPM. |
| `soft_count` much larger than `hard_count` for a component | Its rows are shared with other components; it overlaps. |
| Low `mean_confidence` for all components | Weak clusters (DM-06 and DM-07, proposed). Do not tell a cluster story. |
| Weights change a lot between seeds | A local optimum. Increase `restarts` (DM-10, documented). |

Then `embed`. Clean separation by component supports the fit. A single blob
colored in patches does not.

## 4. Check stability

Refit the finalist with another `seed` and the same `split_seed`. If the
held-out score and the sorted component weights agree, the solution is stable.
There is no tool that matches components between two fits, so do not claim
matched labels; compare the weights and scores only.

## 5. What to say

Give `k`, the weights, the held-out gain over the baseline, and which checks
passed. A cluster is "trusted" only if it survives the weight, confidence, and
stability checks. If unsure, say which check failed.

If `k` stays hard to choose, see [`playbook-dpm.md`](playbook-dpm.md).
