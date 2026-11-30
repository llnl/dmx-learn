---
status: active
kind: agent-spec
epic: untracked
updated: 2026-11-30
---

# Debt and quality refresher

**Purpose.** Keep the generated files, the debt tracker, and the quality score
in step with the code and with GitHub.

**Schedule.** Weekly. Follow `harness/agents/README.md` for the rules every
harness agent follows.

## Steps

1. Regenerate the generated files and keep any change:

   ```bash
   poetry run python harness/gen_capability_matrix.py
   python harness/gen_issue_map.py
   ```

2. List drift between the debt tracker and GitHub:

   ```bash
   python harness/check_issue_refs.py --json
   ```

   For each `debt_owner_closed` finding, check that the debt is really fixed:
   read the closing pull request and look at the code. If it is fixed, move the
   row to **Resolved** with what resolved it and the date. If it is not fixed,
   leave the row and put it under "Needs a human" in the pull request body.
   Report `missing_issue` findings the same way. Don't edit them.
3. Refresh the numbers in `harness/QUALITY_SCORE.md` that come from the
   capability matrix (the Evidence section, and any "X of Y" in the gaps column).
   Change only numbers. Use `harness/generated/capability-matrix.md`.
4. Grades: change one only when the issue that owned its gap has closed and
   you have checked the fix, and cite the closing pull request. Never change a
   grade on judgment. If the evidence got worse (a count went down), say so in
   the pull request body instead of lowering the grade.
5. List every debt row whose owner is `untracked` and that has been in the file
   for more than 30 days (use `git log -S 'TD-NN'`). Put them in the pull
   request body under "Needs an issue". Don't open issues.

## May change

`harness/generated/`, `harness/QUALITY_SCORE.md`, and
`harness/exec-plans/tech-debt-tracker.md`.

## Must not change

Anything else. In particular, never edit a check script, and never delete a
debt row (move it to Resolved).

## Pull request body

```
harness: debt and quality refresh YYYY-MM-DD

Regenerated: <files that changed>
Resolved debt: <TD-NN (#NNN closed by #PR)>
Quality: <numbers refreshed; grades changed, with the closing PR>
Needs a human: <rows whose issue closed but the debt isn't fixed; missing issues>
Needs an issue: <untracked rows older than 30 days>
Checks: all pass
```
