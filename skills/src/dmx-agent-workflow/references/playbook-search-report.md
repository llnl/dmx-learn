# Playbook: reading a search report

`run_structure_search` returns the report in two forms: `report` (JSON) and
`markdown`. The same report is stored in the session (`report_id`). Read it in
this order, and report what it says, not what you would like it to say.

## 1. `warnings` and `comparable`

If `comparable` is false the scores must not be ranked against each other, and
`warnings` says why (for example, candidates scored on different data). Say so
first and stop reading the ranking as a ranking.

## 2. The leaderboard

Each row is a final candidate with its structure, its score (held-out
log-likelihood per row, higher is better, by cross-validation unless
`objective` says otherwise), the standard error across folds, a confidence
interval, and the parameter count.

- A row marked **within 1 se of top** is not distinguishable from the winner.
  When several are, prefer the one with fewer parameters, and say that the data
  do not separate them.
- The interval comes from a few folds (`k_folds`, default 3). It is a rough
  guide, not a test. Do not claim significance from it.
- The score is on the rows the search used. If `subsampled` is true the search
  ran on a subsample and the top candidates were refit on all rows; say which.

## 3. The lineage

Every candidate except a root came from a **move** applied to a parent, and each
move carries the **diagnostic that proposed it** with its numbers: a swapped
family (`swap_family`, from per-field fit), a changed K (`change_k`), a block
split or tree edge (`split_blocks`, `tree_edge`, from residual dependence),
sharing across groups (`keyed_sharing`), or a field moved out of the mixture
(`drop_field`, from component health). `delta` is the score change against the
parent. A move that proposed well but did not improve the score is still in the
lineage: say so. It is evidence, not noise.

Follow `path` from a root to the selected candidate and narrate that chain: what
was wrong, what the search changed, what that bought.

A swap that `diagnose_model` or `propose_moves` suggests, and that the search
tried and scored worse, is a result: the whole-model score beats the suggestion.
`diagnose_model` compares families fitted to a field alone, which in a mixture
can look far better than the field does inside its component. Check `model_ll`
(the field inside the structure) before you call a family wrong.

## 4. `rationale`

These lines are the search's own statement of why the winner was selected. Quote
them and add your reading; do not replace them.

## 5. What to tell the user

- The structure, in words: how many components, which fields were moved out and
  why, which families were swapped.
- The score against the baseline (the root `Composite` or the first mixture),
  with the interval.
- The `seed`, so the search can be repeated, and how many candidates were fitted
  (`fits`) and why it stopped (`stopped_by`).
- The limits. The winning model is registered (`model_id`) with its schema
  (`schema_id`). `diagnose_model` and `residual_dependence` read it only when its
  structure is a `Composite` or a mixture of one; for a model with blocks
  they say so. `export_code` writes the winning structure as a script that refits it with the
  same seeds (not a search); it refuses a winner refit after a subsampled search.
