---
name: dmx-agent-workflow
description: Tool-driven modeling workflow for the `dmx-mcp` server. Use when the dmx tools (`load_table`, `profile_table`, `propose_schema`, `fit_model`, `compare_models`, `run_structure_search`, and the rest) are available. Covers intake, profiling, schema negotiation, a baseline plus a primary model, diagnostics, explanation, and code export, with the privacy rules and known limits of each step. For writing dmx code by hand, use `dmx-local-modeling`.
---

# Dmx Agent Workflow

`dmx-mcp` gives you deterministic tools. The tools run the fits and compute the
numbers. You choose the structure, the number of components, and the next step,
and you explain the result. Do not write estimator code for something a tool
already does, and do not guess a number a tool can return.

The full tool list, with arguments and results, is in
[`references/tool-reference.md`](references/tool-reference.md).

## Before you start

1. Call `ping` and `version`. If the dmx tools are not listed, the server is
   not attached. Stop and say so; switch to
   [`dmx-local-modeling`](../dmx-local-modeling/SKILL.md) only if the user wants
   code instead.
2. Ask which table to model, and for what purpose (clusters, anomalies,
   retrieval, a reusable model). If the purpose is open, the default is one
   reusable model of the whole record, not a task-specific one.
3. Stay local. Spark and MPI scale-out has no tool yet. If the table is far
   beyond about 100k rows by 50 fields, say that interactive search will be
   slow; do not improvise a distributed workflow.

## What you can see (privacy)

The server enforces the privacy level in the tool layer. A prompt cannot change
it. Work within what the level shows:

- `summaries` (default): column names and aggregates. A field's values appear
  only if it has at most 20 distinct values and no stored schema marks it
  `sensitive` or `id`. There are no raw rows and no sample rows.
- `aliased`: you see tokens (`col_3`, `cat_17`) instead of names and category
  values. Pass the tokens back as field names; the server maps them. Never try
  to guess the real names behind tokens.
- `full`: only the user can opt in, at server start. Do not ask for it to make
  your own job easier.

Two limits you must say out loud when they matter:

- Numbers are never redacted. The mean, extremes, and quantiles of a numeric
  field you flagged `sensitive` are still shared.
- The filter protects the values of a low-cardinality field only after a stored
  schema marks it `sensitive` (or `id`). `propose_schema` flags `id` fields but
  not `sensitive` ones. If a field could identify or describe a person, flag it
  with `update_schema` **before** you call `profile_table` or any model tool.

## Workflow

Each step names the tool and what to decide from its result. Keep moving: one
baseline and one primary model are the default, not a wide search.

### 1. Intake

Use [`dmx-expert-orchestrator`](../dmx-expert-orchestrator/SKILL.md) for the
questions (what one record is, groups, labels, downstream task, scale). Then
`load_table(path)`. It reads only inside the allowed data roots; a refused path
is a server setting, not something to work around. Keep the returned
`dataset_id`.

### 2. Profile

`profile_table(dataset_id)` first without a schema is fine for a first look,
but pass `schema_id` once you have one so the profile knows roles and
sensitivity. Read, per column: missing rate, distinct count, summaries, and
value counts where allowed. These facts decide the schema: high missing rate
means an optional field, a distinct count near the row count means an id,
list-like columns mean sets or sequences.

### 3. Schema negotiation

1. `propose_schema(dataset_id)` returns a role, a default family, candidate
   families, and a **reason** for every column. Read the reasons.
2. Show the user the roles that matter and ask about the doubtful ones. Do not
   silently accept a role you cannot justify from the profile.
3. `update_schema(schema_id, edits)` applies edits all together or not at all
   and returns a **new** `schema_id`. Use the new id from then on. Typical
   edits: `sensitive: true`, `ignore: true` for ids and free text you will not
   model, `role` or `family` changes, `optional: true`.
4. Ignore or re-role every high-cardinality field before you fit. A string
   field with many distinct values that stays a categorical will have
   categories that appear only in the validation rows, and that breaks the
   held-out score (see *Known limits*).

For which family fits which role, see
[`references/playbook-field-families.md`](references/playbook-field-families.md).

### 4. Baseline and primary model

Fit two models on the same `dataset_id`, `schema_id`, and `split_seed`, so
`compare_models` can compare them:

- Baseline: `fit_model(structure="composite")`. One independent distribution
  per field, no latent structure.
- Primary: `fit_model(structure="mixture", k=...)` for a chosen `k`, or
  `fit_model(structure="dpm", k=20)` when `k` is unknown, or
  `auto_model` for a first pass that infers estimators and fits a pruned DPM.

Record every returned `seed`. A fit can be repeated by passing it back. For `k`,
read [`references/playbook-choosing-k.md`](references/playbook-choosing-k.md).
For when to prefer a DPM, read
[`references/playbook-dpm.md`](references/playbook-dpm.md).

### 5. Diagnostics

- `compare_models(model_ids)` ranks held-out log-likelihood per observation,
  BIC, AIC, and ICL. If `comparable` is false, fix the cause named in the
  warnings before you believe the ranking.
- `cluster_summary(model_id)`: component weights, soft and hard counts, and mean
  confidence. Empty or tiny components, and low confidence everywhere, are the
  main warning signs.
- `embed(model_id)`: a 2-D picture colored by component, from Fisher features
  by default (posterior features if a family has no Fisher score; check
  `fallback`). Use it to see overlap, not as proof of clusters.
- `search_depth(model_id, query_field, target_field)`: only when the task is
  retrieval between two fields. It conditions on every other field of the row,
  not only `query_field`, so say "given the other fields", and expect the same
  forward ranks for different query fields.

Whether to trust the clusters is a judgment from several of these together; the
playbook says how.

#### Structure search and model diagnostics

When one mixture is not enough, or the user asks what is wrong with a model or
for the best structure, the search tools act on the diagnostics. They are
deterministic: you pick the arguments and explain the result.

- `diagnose_model(model_id)`: per-field family evidence, and for a mixture its
  empty or duplicate components and irrelevant fields.
- `residual_dependence(model_id)`: pairs of fields whose dependence the model
  misses. See
  [`references/playbook-missing-dependence.md`](references/playbook-missing-dependence.md).
- `propose_moves(model_id)`: what the diagnostics would change, with the numbers
  behind each move. It applies nothing.
- `run_structure_search(dataset_id, schema_id)`: runs the search from those
  moves and registers a report, the winning schema, and the winning model. Read
  the report with
  [`references/playbook-search-report.md`](references/playbook-search-report.md)
  and narrow it with
  [`references/playbook-steering-search.md`](references/playbook-steering-search.md).

Diagnose first when the user asked "what is wrong"; search when they asked for a
better model. A search is several fits in one call.

### 6. Explain

Report in plain language, with numbers from the tools:

- the schema you used and any field you ignored or re-roled, and why;
- baseline against primary: held-out log-likelihood per observation and which is
  better, and the BIC/ICL agreement or disagreement;
- the number of components and their weights, and whether they look real;
- seeds and `split_seed`, so the result can be repeated;
- the limits that apply (below). Do not oversell a cluster story the
  diagnostics do not support. "The data show no strong cluster structure" is a
  valid answer.

Never quote the model's text or print category values beyond what a tool result
shows. At `aliased` level, describe components by tokens and numbers.

### 7. Export

`export_code(model_id)` writes a standalone script that refits a model from
`fit_model`, `auto_model` or `run_structure_search` (the winning structure, not
the search; a winner refit after a subsampled search is refused) and prints its
log-likelihoods, which match the registered scores on the same machine and
package versions. Offer it whenever the
user wants a result they can rerun or extend. Models registered by hand cannot
be exported.

## Known limits (say them when they apply)

- **Unseen categories break the default split.** A category that appears only in
  the validation rows has zero probability, so the held-out score is not finite.
  `fit_model` stops with an error naming the fields; a DPM is registered without
  a held-out score and a warning. Fix by ignoring or re-roling those fields with
  `update_schema`, choosing another `split_seed`, or `validation_fraction=0`
  (then compare by BIC, and say that you have no held-out check).
- **Keys are not available through the tools.** `fit_model` has no `keys`
  argument. See
  [`references/playbook-keys.md`](references/playbook-keys.md) for what to do.
- **Searched models are read by few tools.** `diagnose_model`,
  `propose_moves`, and `residual_dependence` handle `composite` and `mixture`
  structures; a search winner with blocks, keys, or a tree is registered and
  can be compared and exported, but not diagnosed.
- **Fits run to completion in one call**, with no streamed progress or cancel.
  Start with fewer `restarts` and a smaller `max_its` on big tables.
- **`compare_models` ranks stored scores only.** It cannot rescore on new data
  or run k-fold.
- **`embed` colors only by component**, and `search_depth` scores joint density
  over a random pool.
- **`load_table` has no reader options.** A file that needs a separator,
  header, or missing-value setting must be fixed before loading.
- **Plots need matplotlib.** Without the `[viz]` extra the tool says which
  extra to install.

## Output expectations

- State the modeling problem in dmx terms and the schema you settled on.
- Name one baseline and one primary model, with their ids and seeds.
- Give held-out numbers per observation, not only totals.
- Say what you could not check and why.
- End by offering `export_code`.
