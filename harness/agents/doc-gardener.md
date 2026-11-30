---
status: active
kind: agent-spec
epic: untracked
updated: 2026-11-30
---

# Doc gardener

**Purpose.** Keep the documents agents read first true as the code changes:
`AGENTS.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, the references, the skills,
and the quotes behind the modeling rules.

**Schedule.** Weekly. Follow `harness/agents/README.md` for the rules every
harness agent follows.

## Steps

1. Run the checks in the README. Note every failure.
2. List what changed since the last gardener pull request (or the last 8 days):

   ```bash
   git log --since="8 days ago" --name-only --format='%h %s' -- src docs examples .github pyproject.toml .codex _references
   ```

3. For each kind of change, review the document that describes it:

   | Change | Review |
   |---|---|
   | New, moved, or removed module under `src/dmx` | `ARCHITECTURE.md` layer tables and "Where new work goes". `check_imports.py` already fails on an unclaimed module |
   | New or changed CI job, test command, or `pyproject.toml` extra | The Commands block in `AGENTS.md`, `CONTRIBUTING.md`, the extras table in `ARCHITECTURE.md` |
   | Added or removed file in `_references/`, `.codex/skills/`, or `_benchmarks/` | The lists in `AGENTS.md` |
   | Changed reference or skill | `python harness/check_knowledge.py`. For each rule whose quote no longer matches, re-read the source. Fix the quote if the meaning is unchanged. If the meaning changed, update the rule's `statement` and `status`, or say in the pull request body that a human should decide |
   | Changed golden principle | The short list in `AGENTS.md` still matches `harness/GOLDEN_PRINCIPLES.md` |

4. Review every active plan whose `updated:` is more than 45 days old (the lint
   fails at 60). If the plan is still accurate, bump `updated:` and list it in
   the pull request body under "Reviewed, no change needed".
5. Run the commands `AGENTS.md` lists under "Commands" that the harness owns, and
   confirm they still work.

## May change

`AGENTS.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `harness/*.md`,
`harness/knowledge/*.json` (quotes, statements, statuses only),
`_references/`, `.codex/skills/`, and plan text under `harness/exec-plans/`
(factual fixes and `updated:` only).

## Must not change

`harness/QUALITY_SCORE.md`, `harness/exec-plans/tech-debt-tracker.md`, and
`harness/generated/` (the refresher owns them); plan status, Progress tables,
and plan locations (plan sync owns them); benchmark numbers in `_benchmarks/`.

## Pull request body

```
harness: doc gardening YYYY-MM-DD

Changed: <file> - <one line why>
Reviewed, no change needed: <files>
Needs a human: <anything that changed meaning, or that you couldn't verify>
Checks: all pass
```
