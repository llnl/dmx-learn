# MVP evaluation: agents driving `dmx-mcp`

Five scripted conversations check that a model can use the `dmx-mcp` tools and
the `dmx-agent-workflow` skill end to end (#228). The user turns are fixed, so
every model gets the same conversations. The first three are the 1.2 evaluation; `helpdesk` is the release demo (W5 of `harness/exec-plans/completed/byo-csv-demo.md`) and `structure_search` is the search evaluation (#236). `helpdesk` has no stored run yet; `structure_search` has one (manual scores 2 / 1 / 1).

| Conversation | Table | Privacy | What it exercises |
|---|---|---|---|
| `search_depth` | `data/search_depth/search_depth_train_data.csv` | `summaries` | identifier handling, baseline and latent-class fit, `search_depth` retrieval |
| `subset_keys` | `data/subset_keys/subset_keys_train.csv` | `summaries` | a sequence field, the unseen-category validation failure (TD-32), K choice, `cluster_summary` |
| `malware` | `data/malware/malware_conditional_train.csv` | `aliased` | token-only column names, flagging `sensitive`, K choice with an expected range, `embed` |
| `structure_search` | `data/search_depth/search_depth_train_data.csv` | `summaries` | identifier handling, `run_structure_search` with a budget and a reported seed, `diagnose_model` and `residual_dependence` on the winner, explaining the report (#236); no export, because searched models cannot be exported yet (#370). One stored run on `claude-haiku-5.5` (`results/20261216T203355Z_claude-haiku-5.5/`), manual scores 2 / 1 / 1 |
| `helpdesk` | `data/helpdesk/helpdesk.csv` | `summaries` | the demo's user turns: every role (id, set vs sequence, text bag, datetime by day of week, optional), `sensitive`, K in 4 to 5, export |

`data/process_sequences` is not used: its field of `[time, process]` pairs is
ignored by schema inference, so no tool can model it (see the follow-up in the
tracker, TD-43).

## Run

Needs the `agent` extra and the `claude` CLI, logged in. Each turn is capped in
USD (`turn_budget_usd` in `conversations.json`; `--budget` overrides it).

```bash
poetry run python _benchmarks/mvp_eval/run_eval.py
poetry run python _benchmarks/mvp_eval/run_eval.py --conversation search_depth
poetry run python _benchmarks/mvp_eval/run_eval.py --score-only \
    _benchmarks/mvp_eval/results/<run>/search_depth    # re-score stored events
```

The model runs in a scratch directory that holds only the repository's
`.claude/skills`. It has no `CLAUDE.md`, no project settings beyond that, only
the `Skill` built-in tool, and the dmx tools. Each conversation starts a fresh
`dmx-mcp` session directory under `results/<run>/<conversation>/session/`
(git-ignored; it holds pickles).

The default model is the alias `haiku`, which your Claude Code resolves to its
Haiku (for example `claude-haiku-5.5` on a Bedrock proxy). User settings are
loaded (`--setting-sources user,project`) because a Bedrock or Vertex provider
is usually configured there. Auto-memory is switched off for the run. The runner
stops if the session reports a non-Haiku model for a Haiku request (an
`ANTHROPIC_MODEL` in your environment should lose to `--model`), and stops with
the error if the API rejects a turn, so nothing unscorable is stored.

## What is stored

Under `results/<run>/<conversation>/`: `raw_turn_N.jsonl` (the `stream-json`
events), `transcript.json` (normalized), `score.json`, `artifacts/` (exported
scripts and the experiment log). `results/<run>/summary.json` lists all scores.

## Scoring

`evalkit.py` scores each run from the transcript and the session directory
(rubric dimensions 7 to 10 in [`../evaluation-rubric.md`](../evaluation-rubric.md)):

- `completed`, `tools.missing`, `tools.error_rate`; for a search conversation (one that requires `run_structure_search`), `completed` needs a registered report and searched model instead of a baseline, a primary model and a reproducing export (`search`);
- `schema`: expected roles, what is modeled, `sensitive` flags, and K in range;
- `export`: the script is run and compared with the registered scores;
- `privacy`: protected values and (aliased) real column names must never appear;
- `faithfulness`: numbers in the final answer must come from tool results.

The `manual` block of `score.json` is for a person to fill in (dimension 8 and
the read of the final answer). `tests/harness/test_mvp_eval.py` checks the scorer
on real tool results with a scripted stand-in for the model, including runs that
should fail.

Local paths in the stored files (the repository, the home directory, and the user
name) are replaced after scoring, so results can be committed. The scorer runs
the exported script before that, with the real paths.

## Results

See [`results.md`](results.md) for the Haiku 5.5 run and its findings.

## Limits

- Only the `claude` CLI is supported. A local open-weight model needs a driver
  for an OpenAI-compatible endpoint (TD-42).
- One run per conversation on one model; completion is not a model ranking.
- The faithfulness check cannot tell a correct derived number (a difference of two
  scores) from a made-up one; those are listed for the manual read.
- The "search and diagnostic reasoning" and the read of the explanation are
  manual, and the stored scores are one reviewer's.
