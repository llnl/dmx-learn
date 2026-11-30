---
status: active
kind: agent-spec
epic: untracked
updated: 2026-11-30
---

# Plan sync

**Purpose.** Keep plan status, the roadmap's Progress table, and plan locations
in step with GitHub, so no agent reads a plan that says the opposite of the
tracker.

**Schedule.** Weekdays. Follow `harness/agents/README.md` for the rules every
harness agent follows.

## Steps

1. Get the mismatches:

   ```bash
   python harness/check_issue_refs.py --json
   ```

   If it reports nothing, stop. Open no pull request.
2. For each `epic_closed` finding, in the roadmap
   `harness/exec-plans/active/expert-agent.md`:
   - set the epic's Progress row to `Complete (YYYY-MM-DD)`, using the issue's
     `closedAt` date from `gh issue view N --json closedAt`;
   - fill "Delivered" from the epic's closed child issues
     (`gh issue view N --json body` lists them), one clause per issue, citing
     `#NNN`. Describe only what the closed issues say;
   - move the epic from `epics` to `completed_epics` in the front matter.
3. If no epic is left in `epics`, finish the plan: set `status: completed`, add
   `completed: YYYY-MM-DD`, then `git mv` the plan and its `-issues` file to
   `harness/exec-plans/completed/`. Update the tables in `harness/PLANS.md` and the
   links in `AGENTS.md`. Search for the old path and fix every reference:

   ```bash
   git grep -n 'exec-plans/active/<name>.md'
   ```

4. For each Progress row whose "Open: #..." list names an issue that has since
   closed, remove it from the list. Leave "Next unblocked" to a human, but note
   in the pull request body when it may be stale.
5. For `epic_open` and `progress_mismatch` findings, change nothing. Report
   them under "Needs a human".
6. Regenerate the issue map and run every check in the README:

   ```bash
   python harness/gen_issue_map.py
   ```

## May change

`harness/exec-plans/` (status, front matter, Progress table, file locations),
`harness/PLANS.md`, the plan links in `AGENTS.md`, and
`harness/generated/issue-map.md`.

## Must not change

The text of a plan's decisions or goals; the tracker and quality score (the
refresher owns them); anything outside the paths above.

## Pull request body

```
harness: plan sync YYYY-MM-DD

Completed epics: <#NNN, date>
Plans moved: <old path -> new path>
Open lists updated: <epics>
Needs a human: <epic_open, progress_mismatch findings; possibly stale "Next unblocked">
Checks: all pass
```
