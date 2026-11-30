"""Tests for the harness checkers (`lint_plans.py` and `check_links.py`)."""

import datetime
from pathlib import Path

import pytest

from harness import check_links, lint_plans

REPO = Path(__file__).resolve().parents[2]
TODAY = datetime.date(2026, 11, 30)

PLAN = """---
status: active
kind: exec-plan
epic: untracked
updated: 2026-11-30
---

# A plan
"""

TRACKER = """---
status: active
kind: tracker
epic: untracked
updated: 2026-11-30
---

## Open

| ID | Area | Debt | Impact | Issue | Size | Grade |
|---|---|---|---|---|---|---|
| TD-01 | a | b | c | #12 (bug) | S | utils |
| TD-02 | a | b | c | #12, #13 | M | stats |
| TD-03 | a | b | c | untracked | L | all |

## Resolved

| ID | Debt | Resolved by |
|---|---|---|
| TD-04 | d | e |
"""


def write(root: Path, rel: str, text: str) -> None:
    """Write ``text`` to ``root / rel``, creating parent directories."""
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_repo(root: Path) -> None:
    """Create a minimal valid harness tree under ``root``."""
    write(root, "harness/exec-plans/active/plan.md", PLAN)
    write(root, "harness/exec-plans/tech-debt-tracker.md", TRACKER)


def messages(root: Path) -> str:
    """Return all lint errors for ``root`` joined into one string."""
    return "\n".join(lint_plans.lint(root, TODAY))


def test_minimal_repo_is_clean(tmp_path: Path) -> None:
    make_repo(tmp_path)
    assert not lint_plans.lint(tmp_path, TODAY)


def test_missing_front_matter(tmp_path: Path) -> None:
    make_repo(tmp_path)
    write(tmp_path, "harness/exec-plans/active/plan.md", "# no front matter\n")
    assert "missing front matter" in messages(tmp_path)


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("status: active", "status: done", "status 'done'"),
        ("kind: exec-plan", "kind: memo", "kind 'memo'"),
        ("epic: untracked", "epic: 12", "not '#NNN' or 'untracked'"),
        ("epic: untracked", "owner: x", "needs 'epic' or 'epics'"),
        ("updated: 2026-11-30", "updated: 30/11/2026", "not YYYY-MM-DD"),
        ("updated: 2026-11-30", "updated: 2027-01-01", "in the future"),
        ("status: active", "status: completed", "under active/"),
    ],
)
def test_front_matter_errors(tmp_path: Path, old: str, new: str, expected: str) -> None:
    make_repo(tmp_path)
    write(tmp_path, "harness/exec-plans/active/plan.md", PLAN.replace(old, new))
    assert expected in messages(tmp_path)


def test_stale_active_plan_fails_but_completed_is_exempt(tmp_path: Path) -> None:
    make_repo(tmp_path)
    old = PLAN.replace("2026-11-30", "2026-01-01")
    write(tmp_path, "harness/exec-plans/active/plan.md", old)
    assert "days ago" in messages(tmp_path)
    done = old.replace("status: active", "status: completed")
    write(tmp_path, "harness/exec-plans/completed/plan.md", done)
    (tmp_path / "harness/exec-plans/active/plan.md").unlink()
    assert not lint_plans.lint(tmp_path, TODAY)


def test_front_matter_path_must_exist(tmp_path: Path) -> None:
    make_repo(tmp_path)
    plan = PLAN.replace("epic: untracked", "epic: untracked\nplan: nope/missing.md")
    write(tmp_path, "harness/exec-plans/active/plan.md", plan)
    assert "does not exist" in messages(tmp_path)


def test_tracker_row_errors(tmp_path: Path) -> None:
    make_repo(tmp_path)
    bad = TRACKER.replace("| #12 (bug) | S |", "| soon | S |")
    bad = bad.replace("| M | stats |", "| XL | stats |")
    write(tmp_path, "harness/exec-plans/tech-debt-tracker.md", bad)
    text = messages(tmp_path)
    assert "TD-01: owner 'soon'" in text
    assert "TD-02: size 'XL'" in text


def test_unknown_td_reference(tmp_path: Path) -> None:
    make_repo(tmp_path)
    write(tmp_path, "harness/QUALITY_SCORE.md", PLAN.replace("exec-plan", "quality"))
    with (tmp_path / "harness/QUALITY_SCORE.md").open("a", encoding="utf-8") as out:
        out.write("See TD-04 and TD-99.\n")
    text = messages(tmp_path)
    assert "unknown TD-99" in text
    assert "unknown TD-04" not in text


def test_issue_spec_local_references(tmp_path: Path) -> None:
    make_repo(tmp_path)
    spec = PLAN.replace("exec-plan", "issue-spec") + (
        "## Issue 1\n\nDepends on: Issue 2.\n\n--start-issue 1\n"
    )
    write(tmp_path, "harness/exec-plans/active/spec.md", spec)
    text = messages(tmp_path)
    assert "local 'Issue N' reference" in text
    assert text.count("local 'Issue N'") == 1


def test_real_repo_plan_lint_is_clean() -> None:
    assert not lint_plans.lint(REPO, TODAY)


def test_link_errors(tmp_path: Path) -> None:
    write(tmp_path, "docs/a.md", "# Title\n\n## Sub Section\n")
    write(
        tmp_path,
        "AGENTS.md",
        "[ok](docs/a.md) [anchor](docs/a.md#sub-section) [ext](https://x.org/y)\n"
        "[bad](docs/missing.md) [badanchor](docs/a.md#nope)\n"
        "```\n[fenced](docs/gone.md)\n```\n",
    )
    errors = check_links.check_document(tmp_path / "AGENTS.md", tmp_path)
    assert len(errors) == 2
    assert "docs/missing.md" in errors[0]
    assert "no heading '#nope'" in errors[1]


def test_import_line(tmp_path: Path) -> None:
    write(tmp_path, "CLAUDE.md", "@AGENTS.md\n")
    assert check_links.check_document(tmp_path / "CLAUDE.md", tmp_path)
    write(tmp_path, "AGENTS.md", "# Agents\n")
    assert not check_links.check_document(tmp_path / "CLAUDE.md", tmp_path)


def test_backticked_paths_are_checked_in_agent_docs_only(tmp_path: Path) -> None:
    write(tmp_path, "docs/real.rst", "x\n")
    text = "`docs/real.rst` `docs/gone.rst` `docs/*.rst` `src/dmx/` \n"
    write(tmp_path, "AGENTS.md", text)
    write(tmp_path, "_references/ref.md", text)
    checked = check_links.check_document(tmp_path / "AGENTS.md", tmp_path)
    assert [e for e in checked if "docs/gone.rst" in e]
    assert len(checked) == 2  # docs/gone.rst and src/dmx/
    assert not check_links.check_document(tmp_path / "_references/ref.md", tmp_path)


def test_real_repo_links_are_clean() -> None:
    errors: list[str] = []
    for path in check_links.documents(REPO):
        errors += check_links.check_document(path, REPO)
    assert not errors
