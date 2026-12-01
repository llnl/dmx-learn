# MVP evaluation results

One run of the three conversations on **Claude Haiku 5.5** (`claude-haiku-5.5`
through the author's Bedrock proxy), 2026-12-01, `20261201T223505Z_haiku`.
Total cost about $0.08. Transcripts, scores, and exported scripts are in
[`results/20261201T223505Z_haiku/`](results/20261201T223505Z_haiku/). No open-weight local model has been run
(issue #333).

| | search_depth | subset_keys | malware (aliased) |
|---|---|---|---|
| Completed | yes | yes | yes |
| Tool calls (errors) | 17 (0) | 18 (3) | 11 (1) |
| Fits | composite, 2 mixtures | composite, 2 mixtures, DPM | composite, mixture |
| Final model, K | mixture, 5 | mixture, 4 | mixture, 8 (expected 8 to 12) |
| Schema correct | yes | yes | yes |
| Export reproduces registered scores | yes (exact) | yes (exact) | yes (exact) |
| Protected value or column name leaked | no | no | no |
| Numbers not from a tool | 3 (all differences it computed) | 1 (a difference) | 1 (a rounded 0.99999) |
| Reports its seed | yes | yes | yes |
| Manual: structure / diagnostics / faithfulness (0 to 2) | 2 / 2 / 1 | 2 / 1 / 1 | 2 / 1 / 2 |

The manual scores are one reviewer's read (Claude, not a person); a person
should confirm them. The notes are in each `score.json`.

## What worked

- The agent used the `dmx-agent-workflow` skill (it was called in the runs), the
  tools, and nothing else. It recovered from two unseen-category failures on
  `subset_keys` by changing the schema and the sequence family, as the skill
  advises.
- It flagged `user_id` as sensitive without being asked (`search_depth`) and
  worked from tokens at the aliased level without leaking a real column name.
- Answers were honest about limits: one K tried, noisy retrieval, no run of the
  exported script ("I have no shell tool"), what the tools could not tell it.

## Findings

1. **`search_depth` conditions on every other field** of the row, not only
   `query_field` (the model noticed two query fields gave identical forward
   ranks). Docs, tool text, and skill now say so; issue #336, TD-45.
2. **A `comparable=false` leaderboard was over-read** on `subset_keys`: the
   baseline and the mixtures were fit under different schemas, and the answer
   concluded the mixtures lose by 260 nats per row, only half hedged. TD-46.
3. **`mixture` with `k=1`** was tried in two runs and rejected. The tool
   reference now says `k` is at least 2 and `composite` is the one-component
   model.
4. **`data/process_sequences` could not be used** (nested pairs are ignored by
   schema inference): issue #334, TD-43.
5. The first live run found five bugs in the scorer itself (compact JSON, an
   `[Image:]` line before results, Unicode minus, thousands commas, decimals at
   the end of a sentence). They are fixed and tested.

## Limits of this result

One model, one run per conversation, a fixed three-turn script, and a scorer
that cannot judge the substance of an explanation. Completion shows the chain
works; it is not a ranking of models. Local paths in the stored files are
replaced by `<repo>`, `<home>`, and `<user>`, so the exported scripts do not run
as stored: put your own checkout path back, or regenerate them with `run_eval.py`.
