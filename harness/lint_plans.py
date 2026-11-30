#!/usr/bin/env python3
"""Lint the harness plans, debt tracker, and other agent-facing documents.

Checks (see ``harness/PLANS.md`` for the rules they enforce):

* every plan, the debt tracker, ``QUALITY_SCORE.md``, ``GOLDEN_PRINCIPLES.md``
  and each agent spec under ``harness/agents/`` has YAML front matter with a valid ``status``, ``kind``, owner, and
  ``updated`` date;
* ``status`` matches the directory (``active/`` or ``completed/``);
* an active document has been updated within ``MAX_AGE_DAYS`` days;
* paths named in front matter exist;
* every open debt row has a size and an owner (``#NNN`` or ``untracked``);
* every ``TD-NN`` cited anywhere in the harness exists in the tracker;
* issue specs contain no local ``Issue N`` references outside headings.

Usage (from the repository root, standard library only)::

    python harness/lint_plans.py
    python harness/lint_plans.py --today 2026-12-31
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MAX_AGE_DAYS = 60
KINDS = {
    "roadmap",
    "exec-plan",
    "issue-spec",
    "tracker",
    "quality",
    "principles",
    "agent-spec",
}
STATUSES = {"active", "completed"}
OWNER_RE = re.compile(r"^#\d+$")
OWNER_CELL_RE = re.compile(r"^(untracked|#\d+( \([^)]+\))?)$")
TD_ID_RE = re.compile(r"^TD-\d{2}$")
TD_REF_RE = re.compile(r"\bTD-\d{2}\b")
LOCAL_REF_RE = re.compile(r"\bIssues? \d+")
HEADING_RE = re.compile(r"^## Issue \d+")
PATH_KEYS = ("plan", "issues_file")
TRACKER = "harness/exec-plans/tech-debt-tracker.md"


def parse_front_matter(text: str) -> dict[str, Any] | None:
    """Return the front matter as a dict, or None when the file has none.

    Only flat ``key: value`` lines are supported. A value that starts with
    ``[`` is parsed as JSON, and surrounding quotes are removed.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    data: dict[str, Any] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            return data
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise ValueError(f"front matter line without ':': {line!r}")
        value = value.strip()
        if value.startswith("["):
            data[key.strip()] = json.loads(value)
        elif len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            data[key.strip()] = value[1:-1]
        else:
            data[key.strip()] = value
    raise ValueError("front matter is not closed with '---'")


def discover(root: Path) -> list[Path]:
    """Return the documents that must carry front matter."""
    found = sorted((root / "harness" / "exec-plans").rglob("*.md"))
    for name in ("QUALITY_SCORE.md", "GOLDEN_PRINCIPLES.md"):
        path = root / "harness" / name
        if path.exists():
            found.append(path)
    agents = root / "harness" / "agents"
    found += [p for p in sorted(agents.glob("*.md")) if p.name != "README.md"]
    return found


def check_owner(meta: dict[str, Any]) -> list[str]:
    """Check that the document names an owner epic or ``untracked``."""
    errors: list[str] = []
    if "epic" in meta:
        value = meta["epic"]
        if value != "untracked" and not OWNER_RE.match(str(value)):
            errors.append(f"epic {value!r} is not '#NNN' or 'untracked'")
    elif "epics" in meta:
        epics = meta["epics"]
        if not isinstance(epics, list) or not epics:
            errors.append("epics must be a non-empty list")
        else:
            errors += [
                f"epics entry {e!r} is not '#NNN'"
                for e in epics
                if not OWNER_RE.match(str(e))
            ]
    else:
        errors.append("front matter needs 'epic' or 'epics'")
    for key in ("issues", "completed_epics", "follow_ups"):
        for entry in meta.get(key, []):
            if not OWNER_RE.match(str(entry)):
                errors.append(f"{key} entry {entry!r} is not '#NNN'")
    return errors


def check_document(path: Path, root: Path, today: datetime.date) -> list[str]:
    """Return the front matter problems of one document."""
    rel = path.relative_to(root).as_posix()
    try:
        meta = parse_front_matter(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"{rel}: {exc}"]
    if meta is None:
        return [f"{rel}: missing front matter (see harness/PLANS.md)"]

    errors: list[str] = []
    status = meta.get("status")
    if status not in STATUSES:
        errors.append(f"status {status!r} must be one of {sorted(STATUSES)}")
    if meta.get("kind") not in KINDS:
        errors.append(f"kind {meta.get('kind')!r} must be one of {sorted(KINDS)}")
    errors += check_owner(meta)

    parts = path.relative_to(root).parts
    for directory in ("active", "completed"):
        if directory in parts and status in STATUSES and status != directory:
            errors.append(f"status {status!r} but the file is under {directory}/")
    for key in PATH_KEYS:
        if key in meta and not (root / meta[key]).exists():
            errors.append(f"{key} {meta[key]!r} does not exist")

    try:
        updated = datetime.date.fromisoformat(str(meta.get("updated")))
    except ValueError:
        errors.append(f"updated {meta.get('updated')!r} is not YYYY-MM-DD")
    else:
        age = (today - updated).days
        if age < 0:
            errors.append(f"updated {updated} is in the future")
        elif status == "active" and age > MAX_AGE_DAYS:
            errors.append(
                f"active document last updated {updated} ({age} days ago, limit "
                f"{MAX_AGE_DAYS}). Review it and bump 'updated:' or complete it"
            )
    if meta.get("kind") == "issue-spec":
        errors += check_spec_refs(path.read_text(encoding="utf-8"))
    return [f"{rel}: {e}" for e in errors]


def check_spec_refs(text: str) -> list[str]:
    """Flag local ``Issue N`` references outside ``## Issue N`` headings."""
    errors: list[str] = []
    in_front_matter = False
    for number, line in enumerate(text.splitlines(), start=1):
        if number == 1 and line.strip() == "---":
            in_front_matter = True
        elif in_front_matter:
            in_front_matter = line.strip() != "---"
        elif not HEADING_RE.match(line) and LOCAL_REF_RE.search(line):
            errors.append(
                f"line {number}: local 'Issue N' reference; use '#NNN' "
                "(python harness/gen_issue_map.py --rewrite FILE)"
            )
    return errors


def tracker_ids(text: str) -> set[str]:
    """Return every ``TD-NN`` defined as the first cell of a tracker row."""
    ids: set[str] = set()
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and cells and TD_ID_RE.match(cells[0]):
            ids.add(cells[0])
    return ids


def check_tracker(text: str) -> list[str]:
    """Check the open rows of the debt tracker."""
    errors: list[str] = []
    seen: set[str] = set()
    open_section = text.split("## Resolved", maxsplit=1)[0]
    for line in open_section.splitlines():
        if not line.startswith("| TD-"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        ident = cells[0]
        if not TD_ID_RE.match(ident):
            errors.append(f"{ident!r} is not a TD-NN id")
        if ident in seen:
            errors.append(f"{ident}: duplicate id")
        seen.add(ident)
        if len(cells) != 7:
            errors.append(f"{ident}: expected 7 columns, found {len(cells)}")
            continue
        issue = cells[4]
        owners = [part.strip() for part in issue.split(", ")]
        if not all(OWNER_CELL_RE.match(part) for part in owners):
            errors.append(f"{ident}: owner {issue!r} must be '#NNN' or 'untracked'")
        if cells[5] not in {"S", "M", "L"}:
            errors.append(f"{ident}: size {cells[5]!r} must be S, M or L")
        if not cells[6]:
            errors.append(f"{ident}: missing grade")
    if not seen:
        errors.append("no open debt rows found")
    return [f"{TRACKER}: {e}" for e in errors]


def check_td_references(root: Path, known: set[str]) -> list[str]:
    """Check that every cited ``TD-NN`` is defined in the tracker."""
    errors: list[str] = []
    paths = [root / "AGENTS.md", *(root / "harness").rglob("*.md")]
    for path in paths:
        if not path.exists() or "generated" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for ident in sorted(set(TD_REF_RE.findall(text)) - known):
            errors.append(f"{path.relative_to(root).as_posix()}: unknown {ident}")
    return errors


def lint(root: Path, today: datetime.date) -> list[str]:
    """Run every check and return the error messages."""
    errors: list[str] = []
    for path in discover(root):
        errors += check_document(path, root, today)
    tracker = root / TRACKER
    if not tracker.exists():
        return errors + [f"{TRACKER}: missing"]
    text = tracker.read_text(encoding="utf-8")
    errors += check_tracker(text)
    errors += check_td_references(root, tracker_ids(text))
    return errors


def main() -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument(
        "--today",
        type=datetime.date.fromisoformat,
        default=datetime.date.today(),
        help="date used for the staleness check (YYYY-MM-DD)",
    )
    args = parser.parse_args()
    errors = lint(args.root.resolve(), args.today)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print(f"{len(errors)} plan lint error(s)", file=sys.stderr)
        return 1
    print("plan lint: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
