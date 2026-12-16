# dmx-mcp tool reference

All seventeen tools of the `dmx-mcp` server. Arguments marked `*` are required.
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

## Diagnose and search

| Tool | Arguments | Returns and notes |
|---|---|---|
| `run_structure_search(dataset_id*, schema_id*, forbid, fixed_families, k_min, k_max, objective, beam_width, max_depth, max_fits, time_budget, k_folds, max_its, ci_level, max_rows, seed, parent_id, notes)` | Deterministic beam search over structures. `forbid` takes move kinds (`swap_family`, `change_k`, `tree_edge`, `split_blocks`, `keyed_sharing`, `drop_field`). `max_fits` defaults to 40, `k_folds` to 3. `max_fits` is a reproducible budget; `time_budget` is not | `report_id`, `model_id`, `schema_id` (the winning schema; a family swap changes it), `seed`, `structure`, `fits`, `stopped_by`, `comparable`, `warnings`, `scores`, `report` (leaderboard with intervals, lineage, `path`, `rationale`), and `markdown`. Registers the report, the schema and the model. Scores are cross-validated on all rows, not on a `fit_model` split |
| `diagnose_model(model_id*, k_folds, n_samples, group_field, seed)` | `composite` and `mixture` models from `fit_model`, and searched models of those shapes | `fields` (per field: `current_ll` and `best_ll` are single-field fits, `model_ll` is the field inside the fitted structure, `suggest`, gain; in a mixture a suggestion that rests only on the single-field fits is a hint, so compare with `model_ll` and let the search score decide), `suggestions`, and for a mixture `components` (weights, near-duplicate pairs, `empty`, `irrelevant` fields, posterior entropy, group-weight divergence with `group_field`) |
| `propose_moves(model_id*, forbid, fixed_families, k_min, k_max, max_its, seed)` | Same models. Applies and fits nothing | `moves` (kind, description, resulting `structure`, `trigger` with the diagnostic and its numbers), `skipped` with reasons, and `applied` (always false) |
| `residual_dependence(model_id*, reps, min_gap, seed)` | Same models | `pairs` (empirical MI, model MI, `gap`, `floor`, `flagged`; every flagged pair and the largest others), `n_flagged`, `reduction` (how each field was discretized), a heatmap PNG and its path |

Other structures (blocks, keyed, tree) and DPMs are refused with a message that
names the supported shapes.

## Export

| Tool | Arguments | Returns and notes |
|---|---|---|
| `export_code(model_id*, filename)` | models from `fit_model`, `auto_model` or `run_structure_search` (the winner, not the search; refused if it was refit after a subsampled search) | `code` (tokens at the `aliased` level), the saved path, and the `expected` log-likelihoods the script prints. |

## Seeds

`fit_model`, `auto_model`, `embed`, `search_depth`, `run_structure_search`, `diagnose_model`, `propose_moves`, and `residual_dependence` take a `seed`. If you omit
it, the tool draws one and reports it. Record it. Fits that should be compared
must share `split_seed` (it defaults to the fit seed, so pass the same
`split_seed` explicitly when the fit seeds differ).
