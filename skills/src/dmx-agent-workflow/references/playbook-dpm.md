# Playbook: when to go Bayesian (DPM)

`structure="dpm"` in `fit_model`, and `auto_model`, fit a truncated
Dirichlet-process mixture with `dmx.bstats`. The fit infers how many components
are active, up to the `k` (or `max_components`) you allow. Background:
[`model-routing.md`](../../dmx-local-modeling/references/model-routing.md),
section on Bayesian, variational, and DPM routing.

## Use a DPM when

- The number of components is unknown and a grid over `k` is unclear
  (DM-05, proposed).
- The data are heterogeneous records. The composite keeps the field semantics
  and the DPM infers the component count; this is the repo's main Bayesian
  route (SS-15).
- A near-empty or duplicate component in a `mixture` fit says `k` was too large.
- The user explicitly wants priors or variational inference.

## Stay with a plain mixture when

- `k` is known or fixed by the question.
- You need the `embed` or `cluster_summary` of exactly `k` components.
- The schema has a `set` field, or you need a Gamma for a positive field (see
  below).

## How to run it

1. `fit_model(structure="dpm", k=20)` (20 is a generous upper bound) on the same
   `dataset_id`, `schema_id`, and `split_seed` as the baseline. Or `auto_model`
   for a first pass; it infers the estimators and prunes the result.
2. Read `scores.k`: for a DPM it is the effective number of components, not the
   bound you passed. BIC, AIC, and ICL use that effective number.
3. `cluster_summary` lists only components with weight at least `0.5 / n`.
   `n_truncated` is the original number. Report both.
4. Compare to the baseline and a plain mixture with `compare_models`.

## Limits to state

- Two Bayesian families cannot be DPM components: Gamma and the Bernoulli set
  family (TD-28). For a DPM, the tool builds an Exponential in place of Gamma
  for positive fields, and rejects a schema with a `set` field. Say which
  substitution happened, or use `structure="mixture"` for such a schema.
- If a category appears only in the validation rows, a DPM is registered with no
  held-out score and a warning. Fix it as for `fit_model` (see the workflow
  skill, *Known limits*).
- A DPM is not a guarantee of the right K. It depends on the prior and the
  truncation; check the weights and stability as in
  [`playbook-choosing-k.md`](playbook-choosing-k.md).
