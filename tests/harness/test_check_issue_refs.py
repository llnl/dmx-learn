"""Tests for the issue-state checks in ``harness/check_issue_refs.py``."""

from pathlib import Path

from harness import check_issue_refs

REPO = Path(__file__).resolve().parents[2]
OPEN, CLOSED = "OPEN", "CLOSED"

ROADMAP = """---
status: active
kind: roadmap
epics: ["#10", "#11"]
completed_epics: ["#9"]
updated: 2026-11-30
---

### Progress

| Epic | Issue | Status | Delivered |
|---|---|---|---|
| One | #9 | Complete | done |
| Two | #10 | Not started | todo |
| Three | #11 | In progress | wip |

---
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
| TD-01 | a | b | c | #20, #21 | S | x |
| TD-02 | a | b | c | untracked | S | x |

## Resolved

| ID | Debt | Resolved by |
|---|---|---|
"""


def write(root: Path, rel: str, text: str) -> None:
    """Write ``text`` to ``root / rel``."""
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_repo(root: Path, roadmap: str = ROADMAP) -> None:
    """Create a small harness tree."""
    write(root, check_issue_refs.PROGRESS_PLAN, roadmap)
    write(root, check_issue_refs.TRACKER, TRACKER)


def kinds(root: Path, states: dict[int, str]) -> list[str]:
    """Return the finding kinds for ``states``."""
    return [f.kind for f in check_issue_refs.find_findings(root, states)]


GOOD = {9: CLOSED, 10: OPEN, 11: OPEN, 20: OPEN, 21: CLOSED}


def test_consistent_repo_has_no_findings(tmp_path: Path) -> None:
    make_repo(tmp_path)
    assert not kinds(tmp_path, GOOD)


def test_missing_issue_is_reported_everywhere_it_appears(tmp_path: Path) -> None:
    make_repo(tmp_path)
    found = check_issue_refs.find_findings(tmp_path, {10: OPEN, 11: OPEN, 20: OPEN})
    where = {f.where for f in found if f.kind == "missing_issue"}
    assert any("completed_epics" in w for w in where)
    assert any("Progress" in w for w in where)
    assert any("TD-01" in w for w in where)


def test_closed_epic_in_an_active_roadmap_says_how_to_move_it(tmp_path: Path) -> None:
    make_repo(tmp_path)
    found = check_issue_refs.find_findings(tmp_path, {**GOOD, 10: CLOSED})
    closed = [f for f in found if f.kind == "epic_closed"]
    assert len(closed) == 1
    assert "completed_epics" in closed[0].fix
    assert "git mv" not in closed[0].fix


def test_all_epics_closed_says_to_complete_the_plan(tmp_path: Path) -> None:
    make_repo(tmp_path)
    found = check_issue_refs.find_findings(tmp_path, {**GOOD, 10: CLOSED, 11: CLOSED})
    closed = [f for f in found if f.kind == "epic_closed"]
    assert len(closed) == 2
    assert all("git mv" in f.fix for f in closed)


def test_completed_epic_that_is_open_is_flagged(tmp_path: Path) -> None:
    make_repo(tmp_path)
    assert "epic_open" in kinds(tmp_path, {**GOOD, 9: OPEN})


def test_completed_plan_with_an_open_epic(tmp_path: Path) -> None:
    make_repo(tmp_path)
    plan = ROADMAP.replace("status: active", "status: completed")
    plan = plan.replace('epics: ["#10", "#11"]', 'epic: "#10"')
    write(tmp_path, "harness/exec-plans/completed/done.md", plan)
    found = check_issue_refs.find_findings(tmp_path, GOOD)
    assert any(f.kind == "epic_open" and "completed/done.md" in f.where for f in found)


def test_progress_status_must_match_state(tmp_path: Path) -> None:
    make_repo(tmp_path)
    found = check_issue_refs.find_findings(tmp_path, {**GOOD, 9: OPEN, 10: CLOSED})
    texts = [f.message for f in found if f.kind == "progress_mismatch"]
    assert any("marked Complete but #9 is open" in t for t in texts)
    assert any("marked Not started but #10 is closed" in t for t in texts)
    # "In progress" is free text and is never judged
    assert not any("Three" in t for t in texts)


def test_debt_row_is_flagged_only_when_every_owner_is_closed(tmp_path: Path) -> None:
    make_repo(tmp_path)
    assert "debt_owner_closed" not in kinds(tmp_path, GOOD)
    found = check_issue_refs.find_findings(tmp_path, {**GOOD, 20: CLOSED})
    flagged = [f for f in found if f.kind == "debt_owner_closed"]
    assert len(flagged) == 1
    assert "TD-01" in flagged[0].message
    assert "Resolved" in flagged[0].fix


def test_issue_specs_get_only_the_existence_check(tmp_path: Path) -> None:
    make_repo(tmp_path)
    spec = ROADMAP.replace("kind: roadmap", "kind: issue-spec")
    write(tmp_path, "harness/exec-plans/active/spec.md", spec)
    assert not kinds(tmp_path, {**GOOD, 9: CLOSED})
    assert "missing_issue" in kinds(tmp_path, {10: OPEN, 11: OPEN, 20: OPEN, 21: OPEN})


def test_real_repo_is_consistent_with_a_synthetic_state() -> None:
    """Every issue the repo cites parses, and cited epics resolve."""
    cited: set[int] = set()
    for path in check_issue_refs.discover(REPO):
        text = path.read_text(encoding="utf-8")
        cited |= {int(n) for n in check_issue_refs.ISSUE_RE.findall(text)}
    open_everything = dict.fromkeys(cited, OPEN)
    found = check_issue_refs.find_findings(REPO, open_everything)
    assert not [f for f in found if f.kind == "missing_issue"]
