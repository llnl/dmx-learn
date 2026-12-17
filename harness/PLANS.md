# Plans

Plans are versioned files in this repository. An agent should never need a
chat log, a GitHub comment, or someone's memory to know what's being built,
why, and what's left.

## Index

### Active

| Plan | What it covers | Epics |
|---|---|---|
| [`expert-agent.md`](exec-plans/active/expert-agent.md) | Product roadmap: tabular → agent MVP → search → search hardening → explore → distributed → 1.3.0 release (D37). Decision log D1–D37. Epics #211, #218 and #229 are complete; open: #386 #239 #249 #255 #260 | #386 #239 #249 #255 #260 |
| [`expert-agent-issues.md`](exec-plans/active/expert-agent-issues.md) | Issue specs used to create the epics above (local "Issue N" numbers) | same |
| [`harness-engineering.md`](exec-plans/active/harness-engineering.md) | This harness: plans, debt, quality, CI checks, knowledge rules (H1–H10) | untracked |

### Completed

| Plan | Outcome | Epic |
|---|---|---|
| [`humap-fisher.md`](exec-plans/completed/humap-fisher.md) | Fisher-geometry `humap(representation="fisher")`, closed 2026-11-04. Follow-ups #312–#319 | #276 |
| [`humap-fisher-issues.md`](exec-plans/completed/humap-fisher-issues.md) | Issue specs for #277–#292 | #276 |
| [`agent-mvp.md`](exec-plans/completed/agent-mvp.md) | Agent MVP: `dmx-mcp`, `dmx chat`, `Session`, skills, and the Haiku 5.5 evaluation, closed 2026-12-01. Follow-ups #330 #333 #334 #336 #337 #338 | #218 |
| [`diagnostics-search.md`](exec-plans/completed/diagnostics-search.md) | Diagnostics and structure search: `dmx.search`, the beam search, `SearchReport`, the four search tools, and the external baselines, closed 2026-12-16. search claim supported (20 of 30 runs, 4 of 6 cases). Follow-ups #359 #360 #362 #363 #365 #376 | #229 |
| [`byo-csv-demo.md`](exec-plans/completed/byo-csv-demo.md) | Release demo: bring your own CSV to `dmx chat` (synthetic helpdesk dataset, run sheet, notebook, scripted eval), closed 2026-12-15 | untracked |

Also in `harness/`: [`exec-plans/tech-debt-tracker.md`](exec-plans/tech-debt-tracker.md)
(known debt, one row each, owned by an issue), [`QUALITY_SCORE.md`](QUALITY_SCORE.md)
(grades per package and layer), and
[`GOLDEN_PRINCIPLES.md`](GOLDEN_PRINCIPLES.md) (rules with checks).

[`agents/`](agents/README.md) holds the task specs for the recurring agents that
keep these files current (doc gardener, debt and quality refresher, plan sync).
Each spec has front matter with `kind: agent-spec`.

`generated/issue-map.md` maps each spec's local `Issue N` headings to GitHub
issue numbers. Regenerate it with `python harness/gen_issue_map.py` (needs
`gh`); `--check` fails if it is stale.

Epics 1 (#200), 2 (#205), and 3 (#211) were planned and delivered inside
`expert-agent.md`. Their record is that file's Progress table. Epic 4 (#218) has
its own record, `exec-plans/completed/agent-mvp.md`; the roadmap stays active
because Epics 5 to 9 are still open.

## Kinds of plan

- **Ephemeral plan:** a small change (one PR, under a day). The PR
  description is the plan, so no file is needed.
- **Exec plan:** multi-PR work. It goes in `exec-plans/active/` and records
  steps, progress, and decisions as they happen.
- **Roadmap:** multi-epic product direction with a decision log. It also
  lives in `exec-plans/active/`.
- **Issue spec:** an input file for the issue-creation script
  (`create_github_issue_plan.py`, which is not tracked in this repo). It sits
  next to its plan, with the same name plus `-issues`.

## Rules

1. Each plan starts with YAML front matter:
   ```yaml
   ---
   status: active | completed
   kind: roadmap | exec-plan | issue-spec | tracker | quality | principles | agent-spec
   epic: "#NNN" | untracked      # or epics: [...] for a roadmap
   updated: YYYY-MM-DD
   ---
   ```
2. Each work item names its owner as `#NNN`, or `untracked` if no issue
   exists yet.
3. A decision that changes scope or an API gets a numbered entry (D-, F-, or
   H-) in the plan's decision log, in the same PR that acts on it.
4. When an epic issue closes, the closing PR does three things: it updates the
   plan's progress table, sets `status: completed`, and runs `git mv` to move
   the plan (and its `-issues` file) into `exec-plans/completed/`.
5. Bump `updated:` whenever you edit a plan. An active plan more than 60 days
   old should be reviewed (`harness/lint_plans.py` checks this in CI).
6. Refer to a plan by its repo-root path, for example
   `harness/exec-plans/active/expert-agent.md`, so references stay greppable
   after moves.
