# Playbook: steering the search

The search is deterministic code. You choose its arguments, it obeys them, and
the report says what it did. Steering means narrowing or widening the search to
answer the user's question, not tuning until the number looks good.

## Start with the defaults

`run_structure_search(dataset_id, schema_id)` starts from the independence model
and a few mixtures, asks the diagnostics what is wrong, and applies up to 40
candidate fits. Run it once, read the report
([`playbook-search-report.md`](playbook-search-report.md)), then steer only for a
stated reason.

## What each argument is for

| Argument | Use it when |
|---|---|
| `forbid` (move kinds: `swap_family`, `change_k`, `tree_edge`, `split_blocks`, `keyed_sharing`, `drop_field`) | The user rules a move out ("keep every field in the model": forbid `drop_field`), or you want to isolate the effect of one move. |
| `fixed_families` (field to family) | The user knows a field's family and does not want it swapped. The field is set to that family at every root and never swapped. |
| `k_min`, `k_max` | The user has a range for the number of components. Do not widen it to chase a score. |
| `max_fits`, `max_depth`, `beam_width` | Budget. `max_fits` is a deterministic cap and gives the same result every run. |
| `time_budget` (seconds) | A wall-clock cap. It can cut the search at a different place on each run, so a result under a time budget is not reproducible. Prefer `max_fits`. |
| `objective` | Held-out log-likelihood (the default) unless the user asks for an information criterion; say that the criterion is then not a held-out check. |
| `k_folds`, `max_its` | Fewer for a quick look on a big table. |

Field names are the ones from `propose_schema`. At the `aliased` privacy level
pass the tokens you were shown.

## Look before you search

`propose_moves(model_id)` lists what the diagnostics would try for a model
you already fitted, each with its trigger, and applies nothing. `diagnose_model`
gives the evidence behind them. Use them to explain *why* before you spend a
search, or to answer "what is wrong with this model" without one.

## Repeat and compare

- Every run reports its `seed`. Passing the same seed and arguments gives the
  same report. Change only one thing between two runs you intend to compare.
- Searches score by cross-validation on all rows, while `fit_model` scores on a
  held-out split, so `compare_models` flags a searched model and a `fit_model`
  model as not comparable. Do not rank them on one leaderboard. The report
  already holds its own baselines: the roots of the lineage (the independence
  model and the first mixtures) are scored the same way as the winner.
- Keyed sharing (one set of components, group-specific weights) is a search move
  when a field has the `group_key` role. The tools cannot set keys by hand yet
  (see [`playbook-keys.md`](playbook-keys.md)).

## Do not

- Do not rerun with new seeds until a result you like appears and report only
  that one. If you try several seeds, report all of them.
- Do not forbid a move because its result surprised you.
- Do not describe a candidate that the report marks within 1 se of the top as
  clearly better than the winner, or clearly worse.
