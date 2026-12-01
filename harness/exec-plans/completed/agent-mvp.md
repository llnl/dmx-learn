---
status: completed
kind: exec-plan
epic: "#218"
plan: harness/exec-plans/active/expert-agent.md
issues_file: harness/exec-plans/active/expert-agent-issues.md
completed: 2026-12-01
follow_ups: ["#330", "#333", "#334", "#336", "#337", "#338"]
updated: 2026-12-01
---

# Epic 4: Agent MVP (`dmx-mcp` vertical slice), completed record

Epic #218, release 1.2. The plan and the decision log are in the roadmap
(`harness/exec-plans/active/expert-agent.md`, sections 8 and 11, decisions D12
to D22). This file is what was delivered and what is left, so nobody has to
reconstruct it from pull requests.

## Outcome

A user can install `dmx-learn[agent]`, run `dmx chat my_table.csv`, and talk to a
model that profiles the table, agrees a typed schema, fits a baseline and a
latent-variable model, compares and explains them, and exports a script that
reproduces the fit. The same thirteen tools run from Python with
`dmx.agent.Session`. The model never sees raw rows unless the user opts in.

An evaluation of three scripted conversations on Claude Haiku 5.5 completed all
three, with exported scripts that reproduce the registered scores exactly. **No
open-weight local model has been run**: that half of #228's first acceptance
criterion moved to #337.

## What shipped, by issue

| Issue | Pull request | Delivered |
|---|---|---|
| #219 | #323 | `dmx.agent` tool registry, the `dmx-mcp` stdio server, `ping` and `version` |
| #220 | #324 | `SessionStore`: dataset, schema, and model registry, lineage, append-only experiment log |
| #221 | #325 | Tiered privacy (`summaries`, `aliased`, `full`) in one output filter, and the alias map (D12) |
| #222 | #326 | `load_table`, `profile_table`, `propose_schema`, `update_schema` (D13) |
| #223 | #327 | `fit_model`, `auto_model`, `compare_models` with seeded, held-out scoring (D14) |
| #224 | #328 | `embed`, `cluster_summary`, `search_depth` with a PNG and its path (D15) |
| #225 | #329 | `export_code`, a standalone script that matches the registered scores (D16) |
| #226 | #331 | One source for skills (`skills/src/`) with generated Claude and Codex copies, `dmx-agent-workflow` and four playbooks, and a test that skills name only existing tools (D17) |
| #227 | #332 | `dmx chat`, `dmx.agent.Session`, a notebook that runs the whole chain, and the Fisher-by-default `embed` (D18, D19) |
| #228 | #335 | The evaluation kit and the Haiku 5.5 results (D20) |
| close-out | this change | User docs, the `agent` extra fixed to include `umap-learn` (D21), and this record (D22) |

## Where to read

- Users: `docs/cli.rst` (`dmx chat`, `dmx-mcp`), `docs/agent.rst` (tools,
  privacy, skills, `Session`, limits), and the README demo.
- Skills: `skills/src/` (source), `skills/dist/AGENTS.md` (generated, for people
  who use dmx-learn). The root `AGENTS.md` is the contributor map.
- Evaluation: `_benchmarks/mvp_eval/` (`results.md` has the findings) and
  dimensions 7 to 10 of `_benchmarks/evaluation-rubric.md`.
- Release notes: `CHANGELOG.md`, "Unreleased (1.2)".

## What the evaluation found

- The first live run found five bugs in the scorer that the stand-in tests had
  hidden (compact JSON, an image line before results, a Unicode minus, thousands
  commas, decimals ending a sentence). Fixed and tested.
- `search_depth` conditions on every other field of the row, not only
  `query_field` (the model noticed). Documented; behavior unchanged (#336).
- A leaderboard marked not comparable was over-read once (TD-46).
- Closing the epic found a release blocker that no test could: `dmx-mcp` could
  not start from `pip install "dmx-learn[agent]"`, because the `embed` tool needs
  `umap-learn` and the extra did not include it. The development environment has
  every extra, so tests passed. The extra now includes it, and
  `tests/agent/test_extras.py` hides the other optional packages and builds a
  session.

## Open follow-ups

| Item | Owner |
|---|---|
| Expose parameter-sharing keys in the fit tools (TD-36) | #330 |
| Run the evaluation with an open-weight local model (TD-42); #333 is the earlier, shorter issue for the same goal | #337, #333 |
| Model nested `[time, item]` sequence fields (TD-43) | #334 |
| `search_depth` conditioning (TD-45) | #336 |
| Verify `dmx chat` against live Claude Code, Codex, and mcphost sessions (TD-39) | #338 |
| Skills are not shipped in the wheel (TD-40), the notebook test runs in-process (TD-41), and the other debt rows TD-29 to TD-35, TD-37, TD-38, TD-44 to TD-47 | the tracker |

## Next

The next unblocked work is in the roadmap's Progress table (Epic 5 diagnostics
and search, Epic 6 queries and explore, Epic 7 distributed).
