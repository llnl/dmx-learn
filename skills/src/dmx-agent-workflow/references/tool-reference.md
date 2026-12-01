# dmx-mcp tool reference

All thirteen tools of the `dmx-mcp` server. Arguments marked `*` are required.
Every result passes through the privacy filter and carries a `privacy` entry.
Ids (`dataset_id`, `schema_id`, `model_id`) come from earlier results; never
invent one. The long form is `docs/agent.rst` in the repository.

## Server

| Tool | Use |
|---|---|
| `ping()` | Check that the server answers. |
| `version()` | Report the dmx-learn and server versions. |

## Data

| Tool | Arguments | Returns and notes |
|---|---|---|
| `load_table(path*, name)` | CSV, TSV, or parquet under an allowed data root | `dataset_id`, `n_rows`, `n_columns`, column names. No reader options. |
| `profile_table(dataset_id*, schema_id)` | pass `schema_id` for roles and sensitivity | Per column: missing rate, distinct count, numeric summaries, category counts (only for at most 20 distinct values and not `sensitive` or `id`). |
| `propose_schema(dataset_id*)` | | Stored schema: `schema_id` and, per field, `role`, `default_family`, `candidates`, `reason`, `missing_rate`. |
| `update_schema(schema_id*, edits*)` | each edit names a `field` and any of `role`, `family`, `candidates`, `sensitive`, `optional`, `ignore`, `drop` | A **new** `schema_id` with `parent_schema_id`. All edits apply or none. |

## Fit

| Tool | Arguments | Returns and notes |
|---|---|---|
| `fit_model(dataset_id*, schema_id*, structure, k, restarts, max_its, delta, init_p, seed, split_seed, validation_fraction, parent_id, notes)` | `structure` is `composite` (default), `mixture` (needs `k` of at least 2; use `composite` for one component), or `dpm` (at most `k` components). `restarts` defaults to 3, `validation_fraction` to 0.2 | `model_id`, `seed`, `split_seed`, `scores` (`heldout_ll_per_obs`, `train_ll_per_obs`, `bic`, `aic`, `icl`, `k`, `num_params`, `n_train`, `n_val`), a progress summary, warnings. Never the model's text. |
| `auto_model(dataset_id*, schema_id, max_components, max_its, pseudo_count, mix_threshold_count, seed, split_seed, validation_fraction, parent_id, notes)` | `max_components` defaults to 20. Without `schema_id` a schema is inferred and stored | A registered pruned DPM, with the same kind of result as `fit_model`. |
| `compare_models(model_ids*, sort_by)` | `sort_by` is `auto`, `heldout_ll_per_obs`, `bic`, `aic`, `icl`, or `k` | Leaderboard from stored scores. Nothing is refitted. `comparable` is false, with a warning, if the models differ in dataset, schema, training size, or split. |

## Explore

| Tool | Arguments | Returns and notes |
|---|---|---|
| `embed(model_id*, method, representation, max_points, max_its, seed)` | `mixture` or `dpm` models. `method` is `humap` (default) or `htsne` | `points` (`row`, `x`, `y`, `component`), a PNG, its saved path, `representation` (what was used), and `fallback`. The default is Fisher features; if a family has no Fisher score the tool uses UMAP on the posterior and reports why in `fallback`. Colors by component only. |
| `cluster_summary(model_id*)` | `mixture` or `dpm` models | Per component: `weight`, `soft_count`, `hard_count`, `mean_confidence`. For a DPM only components with weight at least `0.5 / n` are listed, with `source_component` and `n_truncated`. Also a PNG. |
| `search_depth(model_id*, query_field*, target_field*, direction, n_queries, n_candidates, seed)` | `direction` is `both` (default) or one direction | Ranking depth of the true target among candidates, `normalized_depth` (0 perfect, 0.5 chance), and `better_direction`. |

## Export

| Tool | Arguments | Returns and notes |
|---|---|---|
| `export_code(model_id*, filename)` | models from `fit_model` or `auto_model` only | `code` (tokens at the `aliased` level), the saved path, and the `expected` log-likelihoods the script prints. |

## Seeds

`fit_model`, `auto_model`, `embed`, and `search_depth` take a `seed`. If you omit
it, the tool draws one and reports it. Record it. Fits that should be compared
must share `split_seed` (it defaults to the fit seed, so pass the same
`split_seed` explicitly when the fit seeds differ).
