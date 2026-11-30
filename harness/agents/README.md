# Harness agents

Three recurring agents keep the harness honest, as OpenAI's harness-engineering
write-up describes: small, regular fix-up pull requests instead of occasional
big cleanups. Each agent has a task spec in this folder. The specs say what the
agent checks, what it may change, and what it must never touch. They don't
depend on any runtime. Any coding agent that can run shell commands and `gh`
can follow them.

| Agent | Spec | Default schedule | Owns |
|---|---|---|---|
| Doc gardener | [`doc-gardener.md`](doc-gardener.md) | weekly | agent-facing docs, references, skills, modeling-rule quotes |
| Debt and quality refresher | [`debt-quality-refresher.md`](debt-quality-refresher.md) | weekly | generated files, debt tracker, quality score |
| Plan sync | [`plan-sync.md`](plan-sync.md) | weekdays | plan status, Progress table, moving finished plans |

The deterministic work is done by scripts, not by the agent's judgment. The
agent reads their output, makes the mechanical fix, and opens a pull request:

| Script | Tells the agent |
|---|---|
| `python harness/check_issue_refs.py --json` | which plans, debt rows, and Progress rows disagree with GitHub, and how to fix each |
| `poetry run python harness/gen_capability_matrix.py` | regenerates the capability matrix |
| `python harness/gen_issue_map.py` | regenerates the spec-to-issue map |
| `python harness/check_knowledge.py` | which modeling rules quote a source that changed |
| `python harness/lint_plans.py`, `check_links.py`, `check_imports.py` | plan, link, and layering problems |

## Rules every agent follows

1. **Read first:** `AGENTS.md`, `harness/PLANS.md`, `harness/GOLDEN_PRINCIPLES.md`,
   then your own spec.
2. **One small pull request per run.** Branch `harness/<agent>-YYYY-MM-DD`
   from the default branch, title prefixed `harness:`. If a pull request from
   the same agent is still open, update it instead of opening another. If the
   change would touch more than about ten files, stop and report instead.
3. **A human merges.** Never merge, never push to the default branch, never
   enable auto-merge.
4. **Stay in your lane.** Change only the paths your spec allows. Never edit
   `src/`, `tests/`, `.github/`, `pyproject.toml`, or `poetry.lock`.
5. **GitHub is read-only.** Use `gh issue view` and `gh issue list`. Never edit
   issue bodies, labels, or comments, and never open issues. If something needs
   an issue, say so in the pull request body.
6. **Never weaken a check.** Don't edit a check script, a threshold, or an
   allowlist to make a check pass. If a check fails and you can't fix the cause
   within your allowed paths, report it and open no pull request.
7. **Be honest.** Bump a file's `updated:` date only if you reviewed it, and
   list the files you reviewed without changing in the pull request body. Never
   invent an evidence quote. Never move a quality grade by judgment.
8. **Verify before you open the pull request.** All of these must pass:

   ```bash
   python harness/lint_plans.py
   python harness/check_links.py
   python harness/check_imports.py
   python harness/check_knowledge.py
   poetry run python harness/gen_capability_matrix.py --check
   python harness/gen_issue_map.py --check
   python harness/check_issue_refs.py
   poetry run pytest tests/harness
   ```

9. **Finish with a summary:** the pull request URL or "no changes needed", what
   you checked, and anything you found but did not fix.

## How they run today

They run as **Claude Code scheduled tasks on the maintainer's machine**, created
2026-11-30. The task definitions live outside the repo, in
`~/.claude/scheduled-tasks/<task id>/SKILL.md`, and each one is a short prompt
that sets up a fresh git worktree of `origin/main`, then says to follow the
spec in this folder.

| Task id | Spec | Cron (local time) | State |
|---|---|---|---|
| `harness-doc-gardener` | [`doc-gardener.md`](doc-gardener.md) | `13 7 * * 1` (Mondays) | enabled |
| `harness-debt-quality-refresher` | [`debt-quality-refresher.md`](debt-quality-refresher.md) | `23 7 * * 2` (Tuesdays) | paused |
| `harness-plan-sync` | [`plan-sync.md`](plan-sync.md) | `43 7 * * 1-5` (weekdays) | paused |

Things to know:

- **They do nothing until the harness is on `origin/main`.** Each run first
  checks that its spec exists there and stops if it doesn't, so an enabled task
  can't do harm before the branch that holds `harness/` is merged.
- **They only run while the Claude desktop app is open.** A missed run happens
  at the next launch.
- **The first real run will ask for tool approvals** (`git push`, `gh pr
  create`). After the harness is merged, open the task in the app and choose
  "Run now" once to approve them. Approvals are then stored on the task.
- **Roll out one at a time.** Enable the next task after you have reviewed two
  or three pull requests from the one before. The command is
  `update_scheduled_task` with `enabled: true`, or the toggle in the app's
  Scheduled section.
- **The prompts repeat the safety rules.** If you change a spec's paths or rules,
  update the task prompts to match.
- To use GitHub Actions instead, you would need a model API key as a repository
  secret and write permission for contents and pull requests. Nothing is set up
  for that.

The weekly `harness.yml` run is the safety net. It fails when the issue map or
issue references drift, which is the signal the agents act on.
