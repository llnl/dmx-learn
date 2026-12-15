# Run sheet: bring your own CSV to `dmx chat`

A 10 to 12 minute demo. Plan, risks, and open decisions:
[`harness/exec-plans/completed/byo-csv-demo.md`](../../harness/exec-plans/completed/byo-csv-demo.md).
Fallback that needs no model: [`notebooks/dmx_agent_byo_csv.ipynb`](../../notebooks/dmx_agent_byo_csv.ipynb).

**Pitch:** "Point dmx at a messy CSV you've never cleaned. Get an exact,
explainable latent-variable model, plus the plain Python that reproduces it. The
LLM steers, the tools compute every number, and it never sees your rows."

## Before you start

- [ ] Install the extra: `poetry install -E agent` (or `pip install "dmx-learn[agent]"`).
- [ ] Regenerate nothing: `data/helpdesk/helpdesk.csv` is committed and a test
      checks it against `examples/agent_demo/make_helpdesk.py` (seed 2026).
- [ ] Use a **fresh session directory** for each run, so ids such as `m_0001`
      match this sheet: `--session-dir /tmp/dmx_demo_$(date +%s)`.
- [ ] Pin the model and write it here: `________` (DM3: the strongest Claude
      model available; the 1.2 evaluation used Haiku 5.5).
- [ ] Keep two terminals open (act 7 uses the second) and `answer_key.csv`
      ready to show (act 6).
- [ ] Do not mention keys (not in the tools) or `dpm` (see "Known limits").

## The table

2500 synthetic tickets, 14 columns, four planted ticket types
(`password_lockout` 35%, `vpn_outage` 25%, `hardware_failure` 20%,
`software_install` 20%). The true type is **not** in `helpdesk.csv`. It is in
`answer_key.csv` (`ticket_id,true_type`).

Roles that `propose_schema` should show:

| Column | Role | Family | Reason shown |
|---|---|---|---|
| `ticket_id` | id | Ignored | integers with 2500 distinct values in 2500 rows (ratio 1.00 >= 0.9) |
| `user_name` | id | Ignored | strings with 2500 distinct values in 2500 rows (ratio 1.00 >= 0.9) |
| `opened_at` | datetime | Gaussian | strings that parse as datetimes |
| `priority` | categorical | Categorical | strings with 4 distinct values |
| `escalated` | binary | Categorical | two distinct string values |
| `reopen_count` | count | Poisson | non-negative integers with 19 distinct values |
| `resolution_hours` | positive_continuous | LogGaussian | all values > 0 and skewed (skew 2.88) |
| `csat_delta` | continuous | Gaussian | real-valued numbers |
| `tags` | set | BernoulliSet | strings delimited by '\|', items without repeats inside a value |
| `steps` | sequence | MarkovChain | strings delimited by ',', items with repeats inside a value |
| `description` | text_bag | Multinomial | free text with 10.5 words per value on average |
| `department` | categorical, optional | Categorical | strings with 6 distinct values (30.6% missing) |
| `site` | ignored | Ignored | constant: a single distinct value |
| `legacy_code` | ignored | Ignored | every value is missing |

## Acts

| Act | Time | Do or type | What should appear | Talking point |
|---|---|---|---|---|
| 1. Hook | 0:30 | `head -5 data/helpdesk/helpdesk.csv` | Dates, pipes, commas, free text, blanks, all in one table | "Normally this means one-hot encoding, tokenizers, and a feature pipeline." |
| 2. Launch | 1:00 | `dmx chat data/helpdesk/helpdesk.csv --client claude --session-dir /tmp/dmx_demo_1` | The client starts, loads the table with `load_table`, and profiles it on its own | `dmx chat` is only a launcher. The tools are `dmx-mcp`, so any MCP client works, including local models (untested in 1.2). |
| 3. Schema proposal | 3:00 | automatic, or: "Propose a schema and show me the reasons." | The roles table above, with a reason per column | **Centerpiece.** Walk the traps it caught: two IDs (one is a string), a constant, an all-missing column, set vs sequence (pipes vs commas with repeats), text bag, skew sending `resolution_hours` to LogGaussian, missing values making `department` optional. No one-hot anywhere. |
| 4. Negotiate | 2:00 | "user_name is sensitive." Then: "Model opened_at by day of week instead of as a timestamp." Optional: "Use Gamma for resolution_hours." | `update_schema` returns a new `schema_id` with `parent_schema_id`. Re-profiling `user_name` reports `values_omitted: field is sensitive or an ID` (it is already an ID, so the flag matters most for the aliased level and for exports). A `Categorical` family on `opened_at` switches it to day of week | Atomic edits, schemas named by content hash, the user stays in charge. |
| 5. Fit and compare | 2:00 | "Fit a baseline and a mixture. Try a few K and compare them on held-out data." | A composite and mixtures at several K; `compare_models` with `comparable: true`. The held-out score per row improves up to K=4 and is flat after (see below) | Every fit reports its seed. Same split, so the comparison is fair. |
| 6. Explain | 2:00 | "What are the clusters?" Then open `data/helpdesk/answer_key.csv` | `cluster_summary`: four components with weights near 0.35 / 0.25 / 0.20 / 0.20 and mean confidence near 1.0 | The four planted types come back with no labels. Optionally one `embed` image (about 4 s); point to the Fisher demo for the rest. |
| 7. Export and reproduce | 1:00 | "Export the code for the best model." Then, in the second terminal: `python /tmp/dmx_demo_1/exports/fit_m_000N.py` | The printed `heldout_ll` equals the score the agent quoted | "Every number came from code, not from the LLM." |
| 8. Privacy and audit | 1:00 | `tail -3 /tmp/dmx_demo_1/experiment_log.jsonl`. Optional: relaunch with `--privacy aliased` and a new `--session-dir` | One JSON line per tool call. At `aliased` the model sees `col_N` tokens | Privacy is enforced in the tool layer, not in a prompt. |

## Numbers to expect (seed 1, `split_seed` 1, defaults)

Measured on the generator's default output with the schema after the act 4
edits (`user_name` sensitive, `opened_at` by day of week). Treat them as a
guide; the model may choose other seeds.

| Model | Held-out log-likelihood per row |
|---|---|
| composite (baseline) | -72.79 |
| mixture K=2 | -66.79 |
| mixture K=3 | -63.43 |
| mixture K=4 | -60.80 |
| mixture K=5 | -60.84 |

K=4 and K=5 are within 0.04, so a model may reasonably pick either; the
scripted conversation accepts K in 4 to 5. The adjusted Rand index of the K=4
mixture against `answer_key.csv` is 1.0 (a test requires more than 0.8). Fit
times: under 2 s up to K=4, about 10 s at K=5 and 12 s at K=6.

## Known limits that show up in this demo

- **`dpm` and `auto_model` do not work on this table.** `tags` is a `set`
  field, and `dmx.bstats` has no set family, so a Dirichlet-process mixture
  stops with an error that names the field. Ask for `composite` and `mixture`,
  not a DPM. (`Gamma` on `resolution_hours` also rules out a DPM.)
- **The tools do not return component parameters.** `cluster_summary` gives
  weights, counts, and confidence, so the agent cannot describe what makes a
  cluster "vpn" or "hardware" from tool output alone. To show the content, use
  the answer key (act 6), or the exported script on your own terminal, which
  prints nothing but scores, though `run()` returns the fitted model:
  `python -c "import fit_m_000N as f; print(f.run()[0])"` from the exports directory.
  That output is long (about 30 000 characters for K=4), so show a slice.
- **Unseen values break the held-out score.** The dataset's vocabularies are
  closed and every item is frequent, so the default split is finite. Do not
  change the `split_seed` or add rows without rerunning
  `tests/examples/test_agent_demo.py`.
- **A `RuntimeWarning: divide by zero encountered in log`** from
  `src/dmx/stats/markovchain.py` prints during fits. It comes from a zero
  transition probability in the `steps` chain; its cause is not investigated,
  and the scores are finite.
- **`comparable` is false** if the baseline and the mixtures are fitted under
  different schemas. Make the act 4 edits first, then fit everything.

## Fallbacks

1. The model misbehaves: restart in a new `--session-dir` and type the user
   turns from `_benchmarks/mvp_eval/conversations.json` (`helpdesk`), which are
   known to work with the tools.
2. No network or no model: run `notebooks/dmx_agent_byo_csv.ipynb` top to
   bottom. It is the same chain through `dmx.agent.Session`.
3. Re-run the scripted conversation to rehearse:
   `poetry run python _benchmarks/mvp_eval/run_eval.py --conversation helpdesk`
   (needs the `claude` CLI; not yet run, see W6).
