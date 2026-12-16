# Playbook: detecting missing dependence

A model that treats fields as independent given the component misses any
dependence between fields that the component does not explain. `residual_dependence`
measures it: the mutual information (MI) between two fields in the data, against
the MI the fitted model implies when you sample from it. Their difference is the
**gap**. A gap well above the noise floor means the model leaves structure on
the table.

## Run it

1. Fit the model you want to check with `fit_model` (a `composite` or a
   `mixture`) or take the model from `run_structure_search`. Other structures,
   and DPMs, are not read yet: the tool says so.
2. `residual_dependence(model_id)`. Keep the returned `seed`.
3. Read `pairs`. A pair is **flagged** only when its gap is above its own noise
   floor and above `min_gap`. The floor comes from sampling the model several
   times, so a small gap under the floor is noise, not a finding. The heatmap
   (`plot_path`) shows the gap for every pair, with `*` on the flagged ones.

## Read it

- **Nothing flagged:** the model reproduces the pairwise dependence the data
  show. Say that, with the number of pairs checked. Do not go looking for more.
- **One pair flagged in a `composite`:** the fields are dependent and the model
  has no latent variable to carry it. A `mixture` may absorb it. Fit one and
  run the tool again: if the gap goes away, the mixture explained it.
- **Pairs flagged after a `mixture`:** a few latent classes do not explain it.
  Raise `k` (`playbook-choosing-k.md`), or let the search try a split of the
  fields into dependent groups with `run_structure_search`. Its `split_blocks`
  and `tree_edge` moves are driven by exactly these flags (see
  [`playbook-search-report.md`](playbook-search-report.md)).
- **A flagged pair that includes a set, sequence, or text field:** the tool
  reduces those fields to their size, so it sees dependence on *how many* items
  there are, not on *which* items. Say that limit; a clean result for such a
  field is weak evidence.

## Limits to state

- MI is computed on discretized values: continuous fields are binned,
  categorical fields with many values are pooled. A weak dependence inside a bin
  is invisible.
- It is pairwise. Dependence among three fields that shows in no single pair is
  not found.
- The model is sampled with the seed shown, so the same seed gives the same gaps.
  A different seed moves a borderline pair across the floor; rerun with a second
  seed before you report a borderline flag.
