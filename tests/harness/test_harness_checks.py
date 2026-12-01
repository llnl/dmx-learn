"""Tests for the harness checkers (`lint_plans.py` and `check_links.py`)."""

import datetime
import re
from pathlib import Path
from typing import Any

import pytest

from harness import check_links, gen_capability_matrix, lint_plans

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
    # Use the real date: plans are edited with real `updated:` dates.
    assert not lint_plans.lint(REPO, max(TODAY, datetime.date.today()))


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


FISHER_DOC = REPO / "docs" / "utils" / "fisher_embedding.rst"
FISHER_ROW = re.compile(r"\* - .+\n\s+- ``(\w+)``\n\s+- (yes|-)\n\s+- (yes|-)")


class _Base:
    def shared(self) -> None:
        """Defined on the root."""


class _Mixin:
    def extra(self) -> None:
        """Defined on a non-root base."""


class _Family(_Mixin, _Base):
    def own(self) -> None:
        """Defined on the class."""


def test_implements_ignores_the_root_module() -> None:
    root = _Base.__module__
    # _Base lives in this module too, so treat another module as the root.
    assert gen_capability_matrix.implements(_Family, "own", "elsewhere")
    assert gen_capability_matrix.implements(_Family, "extra", "elsewhere")
    assert not gen_capability_matrix.implements(_Family, "missing", "elsewhere")
    assert not gen_capability_matrix.implements(_Family, "own", root)


@pytest.fixture(name="matrix", scope="module")
def fixture_matrix() -> dict[str, Any]:
    pytest.importorskip("torch")
    return gen_capability_matrix.build()


def test_capability_matrix_is_current(matrix: dict[str, Any]) -> None:
    stale = [
        path.relative_to(REPO).as_posix()
        for path, render in gen_capability_matrix.outputs().items()
        if not path.exists() or path.read_text(encoding="utf-8") != render(matrix)
    ]
    assert not stale, (
        f"{stale} out of date; run "
        "`poetry run python harness/gen_capability_matrix.py`"
    )


def test_capability_matrix_rows_are_complete(matrix: dict[str, Any]) -> None:
    needed = {"family", "module", "estimator", *gen_capability_matrix.CAPABILITIES}
    for backend, rows in matrix["families"].items():
        assert rows, backend
        names = [row["family"] for row in rows]
        assert len(names) == len(set(names)), f"duplicate family in {backend}"
        for row in rows:
            assert needed <= set(row), row["family"]


def test_fisher_docs_table_is_covered_by_the_matrix(matrix: dict[str, Any]) -> None:
    """Every family the docs list as supported defines ``seq_fisher_score``."""
    defined = {
        backend: {r["family"] for r in matrix["families"][backend] if r["fisher"]}
        for backend in ("stats", "bstats")
    }
    rows = FISHER_ROW.findall(FISHER_DOC.read_text(encoding="utf-8"))
    assert rows
    for name, in_stats, in_bstats in rows:
        assert in_stats == "-" or name in defined["stats"], name
        assert in_bstats == "-" or name in defined["bstats"], name


# Known protocol gaps (TD-22). Remove an entry when the gap is fixed; a new
# family may not be added here.
BSTATS_ACCUMULATOR_GAPS = {
    "CategoricalDistribution",
    "DirichletDistribution",
    "GammaDistribution",
}


def test_every_family_has_the_core_protocol(matrix: dict[str, Any]) -> None:
    """GP-01: sampler, estimator, and a complete accumulator (plus num_params)."""
    problems: list[str] = []
    for backend, rows in matrix["families"].items():
        for row in rows:
            name = f"{backend}.{row['family']}"
            if row["estimator"] is None:
                continue  # prior-only family
            if not row["sampler"]:
                problems.append(f"{name}: no sampler")
            if row["num_params"] is False:
                problems.append(f"{name}: no num_params")
            gap_allowed = (
                backend == "bstats" and row["family"] in BSTATS_ACCUMULATOR_GAPS
            )
            if not row["accumulator"] and not gap_allowed:
                missing = row["accumulator_missing"]
                problems.append(f"{name}: accumulator lacks {missing}")
    assert not problems, "\n".join(problems)


def test_known_accumulator_gaps_are_still_gaps(matrix: dict[str, Any]) -> None:
    """Fail when a listed gap is fixed, so the list shrinks."""
    gaps = {
        row["family"]
        for row in matrix["families"]["bstats"]
        if row["accumulator"] is False
    }
    assert gaps == BSTATS_ACCUMULATOR_GAPS


def test_agent_specs_are_linted_but_their_readme_is_not(tmp_path: Path) -> None:
    make_repo(tmp_path)
    write(tmp_path, "harness/agents/README.md", "# no front matter needed\n")
    write(
        tmp_path, "harness/agents/gardener.md", PLAN.replace("exec-plan", "agent-spec")
    )
    assert not lint_plans.lint(tmp_path, TODAY)
    write(tmp_path, "harness/agents/gardener.md", "# missing front matter\n")
    assert "agents/gardener.md: missing front matter" in messages(tmp_path)


def test_real_agent_specs_exist_and_are_valid() -> None:
    specs = [p for p in lint_plans.discover(REPO) if p.parent.name == "agents"]
    assert {p.name for p in specs} == {
        "doc-gardener.md",
        "debt-quality-refresher.md",
        "plan-sync.md",
    }
