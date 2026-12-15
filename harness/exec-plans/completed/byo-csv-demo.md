---
status: completed
kind: exec-plan
epic: untracked
issues: []
completed: 2026-12-15
updated: 2026-12-15
---

# Release demo: bring your own CSV to `dmx chat`

**Status:** Completed 2026-12-15. W1 to W5 were built, tested, and merged for
the 1.2.0 release. W6: the owner ran `dmx chat` live on `data/helpdesk` and it
worked end to end. No recorded backup was kept. W7 (Titanic) was not done and is
dropped.

**Goal:** a 10–12 minute release demo of dmx-learn as an agent and MCP server.
A user brings a messy CSV to `dmx chat`. The agent profiles it, proposes a
schema with reasons, negotiates edits, fits and compares models, explains the
clusters, and exports a script that reproduces the scores exactly. The demo
shows off the schema inference work in `dmx.tabular` (Epic 3, #211) and the
agent tools (Epic 4, #218; record in
`harness/exec-plans/completed/agent-mvp.md`).

**Out of scope:** Fisher embeddings and humap. They have a separate demo. Show
at most one `embed` image and point to that demo for the rest.

**Pitch:** "Point dmx at a messy CSV you've never cleaned. Get an exact,
explainable latent-variable model, plus the plain Python that reproduces it.
The LLM steers, the tools compute every number (D2), and it never sees your
rows (D8)."

---

## 1. Background to read first

| What | Where |
|---|---|
| Tools, privacy levels, `Session`, limits in 1.2 | `docs/agent.rst` |
| `dmx chat` and `dmx-mcp` options | `docs/cli.rst` |
| Inference rules and every threshold (`InferenceConfig`) | module docstring of `src/dmx/tabular/infer.py` |
| Roles and allowed families per role | `_ROLE_FAMILIES` in `src/dmx/tabular/schema.py` |
| How a column becomes record values (datetime parts, delimiters) | `src/dmx/tabular/records.py` |
| The existing `Session` walkthrough to copy the shape of | `notebooks/dmx_agent_session.ipynb` and its tests in `tests/agent/test_session.py` |
| Scripted conversations and their scorer | `_benchmarks/mvp_eval/README.md`, `conversations.json`, `results.md` |

`propose_schema` already gives on-screen-ready reasons. Examples from the test
corpus (`tests/tabular/corpus/`):

```text
row_id   id           Ignored       integers with 200 distinct values in 200 rows (ratio 1.00 >= 0.9)
source   ignored      Ignored       constant: a single distinct value
empty    ignored      Ignored       every value is missing
comment  text_bag     Multinomial   free text with 8.5 words per value on average
tags     set          BernoulliSet  strings delimited by '|', items without repeats inside a value
path     sequence     MarkovChain   strings delimited by ',', items with repeats inside a value
day      datetime     Gaussian      strings that parse as datetimes
```

---

## 2. Work items

| # | Item | Owner | Status |
|---|---|---|---|
| W1 | Seeded generator and dataset (§3) | untracked | done |
| W2 | Check inference and a fit on the dataset (§4) | untracked | done |
| W3 | Run sheet with exact prompts and talking points (§5) | untracked | done |
| W4 | `Session` notebook version of the demo, with a test (§6) | untracked | done |
| W5 | Scripted conversation in `_benchmarks/mvp_eval/` (§6) | untracked | done |
| W6 | Rehearsal runs and a recorded backup (§7) | untracked | done (live run; no recording) |
| W7 | Optional second act on a real public CSV (§8) | untracked | dropped |

Suggested branch: `byo-csv-demo`. W1 and W2 come first. W3 to W5 can follow in
any order once the dataset is fixed.

---

## 3. W1: the helpdesk tickets dataset

### Why synthetic

- **Planted truth:** we know the clusters, so the reveal at the end pays off.
- **Every role in one table**, with deliberate traps for the inference rules.
- **No licensing or PII issues.**
- **Deterministic:** a fixed seed gives the same file, so rehearsals repeat.

### Files

- `examples/agent_demo/make_helpdesk.py`: the generator. It takes `--seed`
  (default 2026) and `--n-rows` (default 2500), reports the seed (golden rule
  4), and writes the two files below.
- `data/helpdesk/helpdesk.csv`: the demo table. It does **not** contain the
  true ticket type.
- `data/helpdesk/answer_key.csv`: `ticket_id,true_type`, for the reveal and
  for tests.

### Planted clusters

Four ticket types, with weights of about 0.35 / 0.25 / 0.20 / 0.20. Each type
differs on several columns at once, so a mixture can recover it:

| Type | tags drawn mostly from | steps pattern | resolution_hours | text vocabulary | opened_at day of week | escalated |
|---|---|---|---|---|---|---|
| `password_lockout` | password, mfa, account | short: triage,reset,verify | short (median ~0.5 h) | locked, password, reset, login, mfa | any day | rarely |
| `vpn_outage` | vpn, network, remote | triage,assign,diagnose,fix,verify, sometimes a fix loop | medium (~4 h) | vpn, connect, drop, remote, tunnel | weekdays | often |
| `hardware_failure` | hardware, laptop, replace | triage,assign,order,replace,verify | long (~48 h) | screen, battery, broken, laptop, replace | peaks on Monday | sometimes |
| `software_install` | software, license, install | triage,approve,install,verify | medium (~8 h) | install, license, request, update, version | midweek | rarely |

### Columns, and the rule each one must trigger

Each column is chosen to hit one rule in `src/dmx/tabular/infer.py`. The
thresholds below are the `InferenceConfig` defaults; W2 checks that every
column lands on its expected role.

| Column | Values | Expected role and family | Rule it shows, and the constraint the generator must meet |
|---|---|---|---|
| `ticket_id` | unique integers starting at 100000 | `id`, Ignored | ID ratio is at least 0.9 |
| `user_name` | e.g. `j.smith42`, nearly unique | `id`, Ignored | Distinct/rows must be at least 0.9, so it is an ID and not a huge categorical. On stage the user also marks it `sensitive`, so it gets redacted |
| `opened_at` | `YYYY-MM-DD HH:MM` over ~6 months | `datetime`, Gaussian (timestamp) | Year-first date strings. Day of week carries signal (see the clusters), which sets up the schema edit in act 4 |
| `priority` | `low`, `medium`, `high`, `critical` | `categorical`, Categorical | Small string vocabulary |
| `escalated` | `yes`, `no` | `binary`, Categorical | Two distinct strings |
| `reopen_count` | Poisson-like integers | `count`, Poisson | Needs **more than 10 distinct values** across the file, or it becomes `categorical` (`categorical_max_cardinality=10`). Use a type mean big enough to reach ~15 distinct values |
| `resolution_hours` | log-normal floats, all > 0 | `positive_continuous`, LogGaussian | Absolute skew at least 1.0, all values positive, not all whole numbers |
| `csat_delta` | floats, some negative | `continuous`, Gaussian | Negative real values |
| `tags` | `vpn\|remote\|network` | `set`, BernoulliSet | `\|`-delimited, no repeated item inside a value (at least 95% of rows) |
| `steps` | `triage,assign,fix,verify,fix` | `sequence`, MarkovChain | `,`-delimited, no spaces, and repeats inside values in more than 5% of rows (the fix loops) |
| `description` | short free text, 6–15 words | `text_bag`, Multinomial | Mean of at least 5 whitespace tokens per value |
| `department` | ~6 strings, ~30% missing | `categorical`, optional | Missing values make the field optional |
| `site` | a single constant value | `ignored` | Constant column |
| `legacy_code` | all empty | `ignored` | All-missing column |

### Constraints that keep the held-out score finite

Any category, tag, step, or word that appears only in the validation rows has
zero probability, so the held-out score is not finite (`docs/agent.rst`,
"Limits in 1.2"). The generator must:

- use **closed, small vocabularies**: about 4 priorities, 6 departments, 15
  tags, 8 step names, and about 150 description words;
- make every item frequent: each one should appear in at least ~20 rows;
- keep `user_name` an ID, so it is ignored and never modeled as a categorical.

---

## 4. W2: check the dataset before building on it

Add a test, for example `tests/examples/test_agent_demo.py` or next to the
corpus tests in `tests/tabular/`. It should:

1. Run the generator with the default seed into `tmp_path`, then check it
   matches the committed `data/helpdesk/helpdesk.csv` byte for byte. This
   catches drift.
2. Assert that `dmx.tabular.infer_schema` gives the expected role for every
   column (the table in §3).
3. Through `Session`: `load_table`, `propose_schema`, mark `user_name`
   sensitive, fit `composite` and `mixture` with `k=4`, `seed=1`. Assert the
   held-out score is finite and the mixture beats the composite on held-out
   log-likelihood per row.
4. Check recovery against `answer_key.csv`: the adjusted Rand index of the most
   probable component vs `true_type` is above a threshold such as 0.8, on the
   rows the mixture saw. Tune the generator until this passes with margin.

Then run `poetry run black`, `isort`, `mypy`, `pylint`, and `pydocstyle` on the
new Python files, as `AGENTS.md` requires.

---

## 5. W3: run sheet (`examples/agent_demo/RUN_SHEET.md`)

Lay out each act with the exact user turn to type, what should appear, and the
talking point. Draft:

| Act | Time | Do or type | Show | Talking point |
|---|---|---|---|---|
| 1. Hook | 0:30 | `head -5 data/helpdesk/helpdesk.csv` | Mixed types, pipes, commas, free text, dates, blanks | "Normally this means one-hot encoding, tokenizers, and a feature pipeline." |
| 2. Launch | 1:00 | `dmx chat data/helpdesk/helpdesk.csv --client claude` | The client starts, then loads and profiles the table on its own | `dmx chat` is only a launcher. The tools are `dmx-mcp`, so any MCP client works, including local models. |
| 3. Schema proposal | 3:00 | (automatic, or) "Propose a schema and show me the reasons." | Roles table with reasons and families | **Centerpiece.** Walk through each trap it caught: ID, constant, all-missing, set vs sequence, text bag, skew going to LogGaussian, missing values making a field optional. No one-hot anywhere. |
| 4. Negotiate | 2:00 | "user_name is sensitive." then "Model opened_at by day of week instead of as a timestamp." then optionally "Use Gamma for resolution_hours." | `update_schema` returns a new `schema_id` linked to its parent. Re-profiling shows `user_name` redacted. Setting a `Categorical` family on a datetime switches it to day of week (`records.py`) | Atomic edits, schemas named by content hash, the user stays in charge. |
| 5. Fit and compare | 2:00 | "Fit a baseline and a mixture. Try a few K and compare them on held-out data." | A composite, mixtures at several K (or a DPM), and the `compare_models` leaderboard | Every fit reports its seed. The same split means the comparison is fair. |
| 6. Explain | 2:00 | "What are the clusters?" | `cluster_summary` and the agent's description of each component. Then open `answer_key.csv` and compare | The four planted types come back with no labels. Optionally show one `embed` image and point to the Fisher demo. |
| 7. Export and reproduce | 1:00 | "Export the code for the best model." Then, in a second terminal: `python .dmx/exports/<file>.py` | The printed `heldout_ll` equals the stored score exactly | "Every number came from code, not from the LLM." |
| 8. Privacy and audit | 1:00 | `tail .dmx/experiment_log.jsonl`. Optionally relaunch with `--privacy aliased` in a fresh session directory | One JSON line per tool call. At `aliased` the model sees `col_N` tokens | Privacy is enforced in the tool layer, not in a prompt. |

Use a fresh `--session-dir` for each run, so ids like `m_0001` match the run
sheet.

---

## 6. W4 and W5: versions that run without a live demo

- **W4, notebook:** `notebooks/dmx_agent_byo_csv.ipynb` runs the same chain
  through `dmx.agent.Session`, with no LLM: load, profile, propose, the
  schema edits from act 4, fits, compare, cluster summary vs the answer key,
  export. It is the fallback if the live model misbehaves. Add tests like the
  two notebook tests in `tests/agent/test_session.py`, so it cannot rot.
- **W5, scripted conversation:** add a fourth conversation to
  `_benchmarks/mvp_eval/conversations.json` that uses the run sheet's user
  turns on `data/helpdesk/helpdesk.csv`. The existing scorer then checks each
  rehearsal for schema correctness, whether the export reproduces its scores,
  leaks of protected values, and numbers that did not come from a tool. Follow
  the format of the existing entries and `_benchmarks/mvp_eval/README.md`.

---

## 7. W6: rehearsal and backup

- Rehearse with the model you will demo with, and pin it. The 1.2 evaluation
  used Claude Haiku 5.5 (`_benchmarks/mvp_eval/results.md`); a larger model
  may explain better on stage.
- Run W5 a few times, and fix the generator or the prompts until it passes
  every run.
- Record one clean run (asciinema or a screen recording) and keep its session
  directory as the backup.

### Risks and how to avoid them

| Risk (from `docs/agent.rst`, "Limits in 1.2") | Mitigation |
|---|---|
| A value seen only in validation rows makes the held-out score infinite | Closed, frequent vocabularies (§3). Rehearse with a fixed `split_seed` |
| The LLM varies between runs | Scripted user turns, a pinned model, a recorded backup, and the W4 notebook |
| Fits block with no progress output | Keep about 2500 rows and modest `restarts` and `max_its`. Time each fit in rehearsal |
| The model over-reads a `comparable=false` leaderboard (TD-46) | Fit the baseline and the mixtures under the same schema, after the act 4 edits |
| `mixture` with `k=1` gets tried | The run sheet asks for a baseline (composite) and K of at least 2 |
| Nested `[time, item]` sequences are not supported (#334) | Not in the dataset |
| Keys are not in the tools | Don't mention them, or mention them as roadmap only |

---

## 8. W7: optional second act on a real CSV

To show the demo isn't rigged, run `dmx chat` on one real public CSV with no
preparation. Titanic is the obvious choice because it has natural traps: `Name`
and `Ticket` (high cardinality), `Cabin` (mostly missing), `Age` (missing
values), and `Fare` (skewed). It is **not tested yet**. Only include it after
a rehearsal shows the full chain completes. Check the dataset's license, and
whether to commit it or download it at demo time.

---

## 9. Open decisions

| Id | Question | Default if no answer |
|---|---|---|
| DM1 | Audience and format: live, recorded, or a conference talk | Live, with the recording as backup |
| DM2 | Domain: helpdesk tickets, or a cyber login/session table for an LLNL audience | Helpdesk tickets. The column plan in §3 carries over to a cyber table one for one |
| DM3 | Which model to demo with | The strongest Claude model available. Record which one in the run sheet |
| DM4 | Whether to include W7 | Only if it rehearses cleanly |

## 10. Decision log

Answers to DM1 to DM4 are still open (defaults apply). Findings from building
W1 to W5:

- **DM5, the generator needed no tuning.** At the default seed (2026) every
  column got its expected role, the K=4 mixture's held-out score is finite, and
  the adjusted Rand index against `answer_key.csv` is 1.0. Nothing was loosened.
- **DM6, no DPM on this table.** `tags` is a `set` field and `dmx.bstats` has no
  set family, so `fit_model(structure="dpm")` stops with an error (and so does
  a `Gamma` family on `resolution_hours`). The run sheet asks for `composite` and
  `mixture` only. Act 5's "or a DPM" is dropped.
- **DM7, K=4 and K=5 are close.** Held-out log-likelihood per row is -60.80 at
  K=4 and -60.84 at K=5 (seed 1), so the scripted conversation accepts K in
  4 to 5 and the notebook test accepts either.
- **DM8, the agent cannot describe cluster content.** `cluster_summary` returns
  weights, counts, and confidence, no component parameters. Act 6 therefore
  relies on the answer key for the reveal. Follow-up for the tool layer, not
  changed here (1.x is additive).
- **DM9, one existing test changed.** `test_the_stored_run_is_complete_and_scored`
  in `tests/harness/test_mvp_eval.py` required stored runs to cover every
  conversation. It now requires them to be a subset, because the `helpdesk` run
  waits for W6.
