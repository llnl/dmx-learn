#!/usr/bin/env python3
"""Check links and repo paths in the agent-facing documents.

For ``AGENTS.md``, ``ARCHITECTURE.md``, ``CLAUDE.md``, ``harness/**/*.md``,
``_benchmarks/*.md`` and ``_references/*.md`` it verifies that:

* every relative Markdown link points to an existing file or directory, and,
  for Markdown targets, to an existing heading when it has a ``#fragment``;
* every ``@path`` import line (as in ``CLAUDE.md``) points to an existing file;
* in the documents agents read first (``AGENTS.md``, ``ARCHITECTURE.md`` and
  the top of ``harness/``), every backticked repo path such as
  ``harness/PLANS.md`` exists.

External ``http(s)`` links are not fetched. Fenced code blocks are ignored.

Usage (from the repository root, standard library only)::

    python harness/check_links.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
LINK_RE = re.compile(r"\[[^\]]*\]\((?P<target>[^)\s]+)(?:\s+\"[^\"]*\")?\)")
IMPORT_RE = re.compile(r"^@(?P<target>\S+)\s*$")
CODE_RE = re.compile(r"`(?P<token>[^`\n]+)`")
HEADING_RE = re.compile(r"^#{1,6}\s+(?P<title>.+?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
PATH_ROOTS = (
    "harness/",
    "docs/",
    "_references/",
    "_benchmarks/",
    ".codex/",
    ".claude/",
    "skills/",
    ".github/",
    "src/",
    "tests/",
    "examples/",
    "scripts/",
    "notebooks/",
    "data/",
)
PATH_SUFFIXES = (".md", ".rst", ".py", ".yml", ".txt", ".ipynb", "/")
SKIP_CHARS = set("*<>{}$ ")
PATH_CHECKED = ("AGENTS.md", "ARCHITECTURE.md")


def documents(root: Path) -> list[Path]:
    """Return the Markdown files to check."""
    found = [root / name for name in ("AGENTS.md", "ARCHITECTURE.md", "CLAUDE.md")]
    found += sorted((root / "harness").rglob("*.md"))
    for folder in ("_benchmarks", "_references"):
        found += sorted((root / folder).glob("*.md"))
    return [path for path in found if path.exists()]


def strip_fences(text: str) -> list[tuple[int, str]]:
    """Return ``(line number, line)`` pairs outside fenced code blocks."""
    kept: list[tuple[int, str]] = []
    fenced = False
    for number, line in enumerate(text.splitlines(), start=1):
        if FENCE_RE.match(line):
            fenced = not fenced
        elif not fenced:
            kept.append((number, line))
    return kept


def slugify(title: str) -> str:
    """Return the GitHub anchor slug of a heading."""
    title = re.sub(r"`|\*|_(?=\S)|\[|\]|\([^)]*\)", lambda m: "", title.lower())
    title = re.sub(r"[^\w\- ]", "", title)
    return title.strip().replace(" ", "-")


def anchors(path: Path) -> set[str]:
    """Return the heading anchors of a Markdown file, with GitHub's -N suffixes."""
    counts: dict[str, int] = {}
    found: set[str] = set()
    for _, line in strip_fences(path.read_text(encoding="utf-8")):
        match = HEADING_RE.match(line)
        if not match:
            continue
        slug = slugify(match["title"])
        found.add(slug if slug not in counts else f"{slug}-{counts[slug]}")
        counts[slug] = counts.get(slug, 0) + 1
    return found


def check_link(source: Path, target: str, root: Path) -> str | None:
    """Return an error message for a broken relative link, else None."""
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
        return None
    path_part, _, fragment = target.partition("#")
    if not path_part:
        resolved = source
    else:
        base = root if path_part.startswith("/") else source.parent
        resolved = (base / unquote(path_part).lstrip("/")).resolve()
        if not resolved.exists():
            return f"broken link {target!r}"
    if fragment and resolved.suffix == ".md" and resolved.is_file():
        if unquote(fragment).lower() not in anchors(resolved):
            return f"link {target!r}: no heading '#{fragment}' in {resolved.name}"
    return None


def is_repo_path(token: str) -> bool:
    """Return True when a backticked token looks like a checkable repo path."""
    return (
        token.startswith(PATH_ROOTS)
        and token.endswith(PATH_SUFFIXES)
        and not SKIP_CHARS & set(token)
    )


def check_document(path: Path, root: Path) -> list[str]:
    """Return the link problems of one document."""
    rel = path.relative_to(root).as_posix()
    check_paths = rel in PATH_CHECKED or (
        path.parent == root / "harness" and rel.endswith(".md")
    )
    errors: list[str] = []
    for number, line in strip_fences(path.read_text(encoding="utf-8")):
        imported = IMPORT_RE.match(line)
        if imported and not (root / imported["target"]).exists():
            errors.append(f"{rel}:{number}: import {imported['target']!r} not found")
        for match in LINK_RE.finditer(line):
            error = check_link(path, match["target"], root)
            if error:
                errors.append(f"{rel}:{number}: {error}")
        if check_paths:
            for match in CODE_RE.finditer(line):
                token = match["token"]
                if is_repo_path(token) and not (root / token).exists():
                    errors.append(f"{rel}:{number}: path `{token}` does not exist")
    return errors


def main() -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    args = parser.parse_args()
    root = args.root.resolve()
    errors: list[str] = []
    for path in documents(root):
        errors += check_document(path, root)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print(f"{len(errors)} link error(s)", file=sys.stderr)
        return 1
    print("link check: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
