# MVP evaluation: agents driving `dmx-mcp`

Three scripted conversations check that a model can use the `dmx-mcp` tools and
the `dmx-agent-workflow` skill end to end (#228). The user turns are fixed, so
every model gets the same three conversations.

| Conversation | Table | Privacy | What it exercises |
|---|---|---|---|
| `search_depth` | `data/search_depth/search_depth_train_data.csv` | `summaries` | identifier handling, baseline and latent-class fit, `search_depth` retrieval |
| `subset_keys` | `data/subset_keys/subset_keys_train.csv` | `summaries` | a sequence field, the unseen-category validation failure (TD-32), K choice, `cluster_summary` |
| `malware` | `data/malware/malware_conditional_train.csv` | `aliased` | token-only column names, flagging `sensitive`, K choice with an expected range, `embed` |

`data/process_sequences` is not used: its field of `[time, process]` pairs is
ignored by schema inference, so no tool can model it (see the follow-up in the
tracker, TD-43).

## Run

Needs the `agent` extra and the `claude` CLI, logged in. Each turn is capped in
USD (`turn_budget_usd` in `conversations.json`; `--budget` overrides it).

```bash
poetry run python _benchmarks/mvp_eval/run_eval.py --model claude-haiku-5-5
poetry run python _benchmarks/mvp_eval/run_eval.py --conversation search_depth
poetry run python _benchmarks/mvp_eval/run_eval.py --score-only \
    _benchmarks/mvp_eval/results/<run>/search_depth    # re-score stored events
```

The model runs in a scratch directory that holds only the repository's
`.claude/skills`. It has no `CLAUDE.md`, no project settings beyond that, only
the `Skill` built-in tool, and the dmx tools. Each conversation starts a fresh
`dmx-mcp` session directory under `results/<run>/<conversation>/session/`
(git-ignored; it holds pickles).

## What is stored

Under `results/<run>/<conversation>/`: `raw_turn_N.jsonl` (the `stream-json`
events), `transcript.json` (normalized), `score.json`, `artifacts/` (exported
scripts and the experiment log). `results/<run>/summary.json` lists all scores.

## Scoring

`evalkit.py` scores each run from the transcript and the session directory
(rubric dimensions 7 to 10 in [`../evaluation-rubric.md`](../evaluation-rubric.md)):

- `completed`, `tools.missing`, `tools.error_rate`;
- `schema`: expected roles, what is modeled, `sensitive` flags, and K in range;
- `export`: the script is run and compared with the registered scores;
- `privacy`: protected values and (aliased) real column names must never appear;
- `faithfulness`: numbers in the final answer must come from tool results.

The `manual` block of `score.json` is for a person to fill in (dimension 8 and
the read of the final answer). `tests/harness/test_mvp_eval.py` checks the scorer
on real tool results with a scripted stand-in for the model, including runs that
should fail.

## Limits

- Only the `claude` CLI is supported. A local open-weight model needs a driver
  for an OpenAI-compatible endpoint (TD-42).
- The `stream-json` parser follows the documented event shape. The tests build
  events in that shape; a live run is the first check against real output
  (TD-44).
