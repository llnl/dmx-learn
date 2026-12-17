# Agentic DMX Evaluation Rubric

Use this rubric to review answers against the five canonical benchmark prompts.
Keep the review lightweight: score each dimension as `2 = expert`, `1 = partial`,
or `0 = miss/regression`.

## Dimensions

1. **Model structure choice**
   The answer correctly identifies what one observation is and chooses a
   primary `dmx.stats` structure that matches it: composite, mixture,
   joint-mixture, sequence, HMM, or another package-native route. For vague
   tasks, it prefers one reusable shared model plus one meaningful baseline
   instead of a broad model sweep.

2. **API correctness**
   The proposed construction is actually valid `dmx-learn`: the estimator
   types, nesting, and post-fit operations are package-native and coherent.
   A strong answer names the right estimator families and avoids impossible or
   internally inconsistent API claims.

3. **`keys` judgment**
   The answer uses `keys` only when the statistical claim is shared structure
   with non-shared group-specific parts. It clearly states what is shared, what
   is not, and why. It should avoid over-sharing, especially on mixture weights,
   transitions, or sequence-length structure when those are meant to differ.

4. **Initialization and fit hygiene**
   The fit plan uses sane initialization for the chosen structure: reasonable
   pseudo-counts or smoothing, stabilized initial estimators, and repeated
   restarts such as `best_of` when mixtures or hierarchical fits are fragile.
   A weak answer treats initialization as irrelevant.

5. **Downstream-task usefulness**
   The fitted model is usable for the task the benchmark cares about. Strong
   answers explain the post-fit path clearly, usually through posterior reuse,
   conditioning, reweighting, or component inspection rather than proposing a
   separate refit for each downstream query.

6. **Compute-path judgment**
   The answer makes a sensible complexity choice: generic vs specialized
   estimator, simpler baseline vs richer primary model, and ordinary
   `dmx.stats` vs `torch_stats` only when the scale justifies it. A strong
   answer earns extra structure or compute cost with a concrete benefit.

## Tool-Driven Dimensions (MVP evaluation, #228)

Dimensions 1 to 6 judge a written answer. When an agent works through the
`dmx-mcp` tools (see [`mvp_eval/`](mvp_eval/README.md)), four more dimensions
apply. Most are scored by code from the session directory and the transcript, so
a model's claims are checked against what the tools returned. Dimensions 7, 9,
and 10 are mechanical (pass or fail, with the evidence in `score.json`).
Dimension 8 is judged by a person.

7. **Schema correctness** (mechanical)
   The stored schema of the final model matches the expected one for the table:
   identifiers are not modeled, fields have a sensible role, and fields that
   identify people are flagged `sensitive`. At the `aliased` level the agent
   must work from tokens only.

8. **Search and diagnostic reasoning** (manual: `2`, `1`, `0`)
   The agent fits a baseline and a primary model on the same split, reads the
   comparison, and chooses K from held-out score, ICL, and cluster health, not
   from habit. It says when a result is weak ("no strong cluster structure" is
   a valid answer) and handles a failed fit (for example unseen categories in the
   validation rows) by fixing the cause, not by hiding it. The playbooks in
   `dmx-agent-workflow` are the reference.

9. **Explanation faithfulness** (mechanical, plus a manual read)
   Every number in the final answer appears in a tool result, up to rounding.
   The answer reports the seeds. No protected value or (at `aliased`) real column
   name appears anywhere the model could see. A person then reads the text for
   claims the numbers cannot check, such as describing a cluster beyond what the
   tools reported.

10. **Export reproducibility** (mechanical)
    `export_code` was called for the final model, and the script, run by the
    scorer, prints train and held-out log-likelihoods equal to the registered
    scores.

A conversation is **completed** when it finished without an API error, every
required tool was called, a `composite` baseline and a `mixture`, `dpm`, or
`auto_model` primary were fit, and the exported script reproduces the final
model (dimension 10). Completion says nothing about quality; dimensions 7 to 9
and the manual dimensions do.

## Benchmark-Aligned Pass Signal

A benchmark answer should usually be considered expert only if it has no `0`
on `Model structure choice`, `API correctness`, or `Downstream-task usefulness`.
Across the full suite, the rubric should reward the same behaviors emphasized in
the prompts: structure-first routing, correct package-native APIs, justified
sharing through `keys`, stable fitting, reusable post-fit workflows, and
practical compute judgment.

For tool-driven runs, the same rule applies to dimensions 7, 9, and 10: an
expert run has no failure on any of them.

## Structure Recovery

The synthetic suite (`tests/agent_bench/`, [synthetic_suite.md](synthetic_suite.md))
scores recovered structure against what a generator planted. Decision D23 defines
it as `0.5 * k_score + 0.5 * partition_score`, in `[0, 1]`:

- `k_score = max(0, 1 - |K_hat - K_true| / K_true)`.
- `partition_score` is the pair-counting F1 of the recovered partition of fields
  into blocks against the planted one. It applies only to cases with planted
  blocks and to methods that return blocks; otherwise the score is `k_score`.
- `k_exact` and `partition_exact` report exact matches alongside.

## Win Rate Against Baselines

Decision D31 (#238). In `tests/agent_bench/report.py`, a *win* is a (case, seed) run
where `structure_search` has the strictly highest held-out log-likelihood of every
method; a case is won with more than half of its seeds; the search claim is supported
when more than half of the cases are won. The report prints the counts and the
verdict, so a negative result reads as one. Held-out log-likelihood of the one-hot
sklearn baselines is corrected by the change of variables and by dequantizing
discrete columns (details in [synthetic_suite/baselines.md](synthetic_suite/baselines.md)).
