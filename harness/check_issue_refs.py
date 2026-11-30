#!/usr/bin/env python3
"""Check that the issues named in plans, the debt tracker, and the Progress table
still match their state on GitHub.

Findings (each says how to fix it):

* ``missing_issue``: a cited ``#NNN`` is not an issue in the repository;
* ``epic_closed``: an active roadmap or plan lists an epic that is closed (move
  it to ``completed_epics``, or move the whole plan to ``completed/`` when none
  are left);
* ``epic_open``: a completed plan's epic is open, or a ``completed_epics`` entry
  is open;
* ``debt_owner_closed``: every issue owning an open debt row is closed (move the
  row to Resolved);
* ``progress_mismatch``: a Progress row says ``Complete`` for an open issue, or
  ``Not started`` for a closed one.

``issue-spec`` plans only get the existence check, because they list epics that
are already closed on purpose. The state comes from ``gh issue list``, so the
check needs the ``gh`` CLI and network access. It runs weekly in CI, not on
every pull request.

Usage (from the repository root, standard library only)::

    python harness/check_issue_refs.py
    python harness/check_issue_refs.py --json     # findings as JSON for agents
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.lint_plans import (  # noqa: E402  pylint: disable=wrong-import-position
    TRACKER,
    discover,
    parse_front_matter,
)

REPO = "llnl/dmx-learn"
ROOT = Path(__file__).resolve().parent.parent
ISSUE_RE = re.compile(r"#(\d+)")
PROGRESS_PLAN = "harness/exec-plans/active/expert-agent.md"
STATE_KEYS = ("epic", "epics", "completed_epics", "issues", "follow_ups")


@dataclass(frozen=True)
class Finding:
    """One mismatch between the repo and GitHub, with the fix to make."""

    kind: str
    where: str
    message: str
    fix: str


def numbers(value: Any) -> list[int]:
    """Return the issue numbers in a front-matter value (string or list)."""
    items = value if isinstance(value, list) else [value]
    return [int(m) for item in items for m in ISSUE_RE.findall(str(item))]


def fetch_states() -> dict[int, str]:
    """Return ``{issue number: OPEN or CLOSED}`` for every issue in the repo."""
    out = subprocess.run(
        [
            "gh",
            "issue",
            "list",
            "--repo",
            REPO,
            "--state",
            "all",
            "--limit",
            "2000",
            "--json",
            "number,state",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {item["number"]: item["state"] for item in json.loads(out)}


def check_plan(path: Path, root: Path, states: dict[int, str]) -> list[Finding]:
    """Check one plan's front matter against issue states."""
    rel = path.relative_to(root).as_posix()
    meta = parse_front_matter(path.read_text(encoding="utf-8")) or {}
    findings: list[Finding] = []
    for key in STATE_KEYS:
        for number in numbers(meta.get(key, [])):
            if number not in states:
                findings.append(
                    Finding(
                        "missing_issue",
                        f"{rel} {key}",
                        f"#{number} is not an issue in {REPO}",
                        "Fix the number, or open the issue.",
                    )
                )
    if meta.get("kind") not in {"roadmap", "exec-plan"}:
        return findings

    epics = numbers(meta.get("epics", meta.get("epic", [])))
    known = [n for n in epics if n in states]
    for number in numbers(meta.get("completed_epics", [])):
        if states.get(number) == "OPEN":
            findings.append(
                Finding(
                    "epic_open",
                    f"{rel} completed_epics",
                    f"#{number} is listed as completed but is open",
                    "Move it back to `epics`, or reopen the discussion on GitHub.",
                )
            )
    if meta.get("status") == "active":
        closed = [n for n in known if states[n] == "CLOSED"]
        for number in closed:
            left = [n for n in known if states[n] == "OPEN"]
            fix = (
                f"Move #{number} from `epics` to `completed_epics` and add its "
                "row to the Progress table."
                if left
                else "Every epic is closed: set `status: completed`, add "
                "`completed: YYYY-MM-DD`, and `git mv` the plan (and its "
                "`-issues` file) to harness/exec-plans/completed/. Update "
                "harness/PLANS.md and AGENTS.md."
            )
            findings.append(
                Finding("epic_closed", f"{rel} epics", f"#{number} is closed", fix)
            )
    elif meta.get("status") == "completed":
        for number in known:
            if states[number] == "OPEN":
                findings.append(
                    Finding(
                        "epic_open",
                        f"{rel} epic",
                        f"#{number} is open but the plan is completed",
                        "Move the plan back to harness/exec-plans/active/ and set "
                        "`status: active`, or close the issue.",
                    )
                )
    return findings


def table_rows(text: str, start: str) -> list[list[str]]:
    """Return the cells of the table rows between a heading and the next rule."""
    section = text.split(start, maxsplit=1)[1].split("\n---", maxsplit=1)[0]
    rows: list[list[str]] = []
    for line in section.splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def check_progress(root: Path, states: dict[int, str]) -> list[Finding]:
    """Check the Progress table of the roadmap against issue states."""
    path = root / PROGRESS_PLAN
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    if "### Progress" not in text:
        return []
    findings: list[Finding] = []
    for cells in table_rows(text, "### Progress"):
        if len(cells) < 3 or not re.fullmatch(r"#\d+", cells[1]):
            continue
        number, status = int(cells[1][1:]), cells[2].lower()
        state = states.get(number)
        if state is None:
            findings.append(
                Finding(
                    "missing_issue",
                    f"{PROGRESS_PLAN} Progress",
                    f"#{number} ({cells[0]}) is not an issue in {REPO}",
                    "Fix the number.",
                )
            )
        elif status.startswith("complete") and state == "OPEN":
            findings.append(
                Finding(
                    "progress_mismatch",
                    f"{PROGRESS_PLAN} Progress",
                    f"{cells[0]}: marked Complete but #{number} is open",
                    "Reopen the discussion, or change the status.",
                )
            )
        elif status.startswith("not started") and state == "CLOSED":
            findings.append(
                Finding(
                    "progress_mismatch",
                    f"{PROGRESS_PLAN} Progress",
                    f"{cells[0]}: marked Not started but #{number} is closed",
                    "Mark it Complete with a date and list what was delivered.",
                )
            )
    return findings


def check_tracker(root: Path, states: dict[int, str]) -> list[Finding]:
    """Check the open debt rows against their owning issues."""
    path = root / TRACKER
    if not path.exists():
        return []
    open_section = path.read_text(encoding="utf-8").split("## Resolved")[0]
    findings: list[Finding] = []
    for line in open_section.splitlines():
        if not line.startswith("| TD-"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 7:
            continue
        owners = numbers(cells[4])
        for number in owners:
            if number not in states:
                findings.append(
                    Finding(
                        "missing_issue",
                        f"{TRACKER} {cells[0]}",
                        f"#{number} is not an issue in {REPO}",
                        "Fix the number.",
                    )
                )
        known = [n for n in owners if n in states]
        if known and all(states[n] == "CLOSED" for n in known):
            closed = ", ".join(f"#{n}" for n in known)
            findings.append(
                Finding(
                    "debt_owner_closed",
                    f"{TRACKER} {cells[0]}",
                    f"every owner of {cells[0]} is closed ({closed})",
                    f"Verify the debt is fixed, then move {cells[0]} to Resolved "
                    "with the closing PR and date. If it isn't fixed, open a "
                    "new issue and update the owner.",
                )
            )
    return findings


def find_findings(root: Path, states: dict[int, str]) -> list[Finding]:
    """Run every check against ``states`` and return the findings."""
    findings: list[Finding] = []
    for path in discover(root):
        findings += check_plan(path, root, states)
    findings += check_progress(root, states)
    findings += check_tracker(root, states)
    return findings


def main() -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument("--json", action="store_true", help="print findings as JSON")
    args = parser.parse_args()
    findings = find_findings(args.root.resolve(), fetch_states())
    if args.json:
        print(json.dumps([asdict(f) for f in findings], indent=2))
    else:
        for f in findings:
            print(
                f"{f.where}: [{f.kind}] {f.message}\n    fix: {f.fix}", file=sys.stderr
            )
    if findings:
        if not args.json:
            print(f"{len(findings)} issue reference finding(s)", file=sys.stderr)
        return 1
    if not args.json:
        print("issue references: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
