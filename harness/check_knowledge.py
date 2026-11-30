#!/usr/bin/env python3
"""Validate the modeling-rule files under ``harness/knowledge/``.

The three files hold curated modeling knowledge as data (see
``harness/knowledge/README.md``):

* ``role_families.json``: field role -> candidate distribution families;
* ``diagnostic_moves.json``: diagnostic signal -> search move;
* ``shape_structures.json``: data shape -> model structure.

Every rule must cite evidence, and the evidence is checked mechanically:

* the cited file exists under an allowed folder and contains the quoted text
  (whitespace is collapsed, so quotes may span wrapped lines), so a rule whose
  source was edited or deleted fails until someone re-reads it;
* every family named by a rule exists in the capability matrix for its backend
  (``harness/generated/capability-matrix.json``);
* every role, diagnostic, move and structure a rule uses is declared in the
  file's vocabulary, and every declared entry is used;
* ``proposed`` rules say which issue will validate them, and ``validated``
  rules cite a benchmark under ``_benchmarks/``.

Usage (from the repository root, standard library only)::

    python harness/check_knowledge.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MATRIX = "harness/generated/capability-matrix.json"
STATUSES = {"documented", "proposed", "validated"}
BACKENDS = {"stats", "bstats", "torch_stats"}
EVIDENCE_FOLDERS = (
    "_references/",
    "_benchmarks/",
    ".codex/skills/",
    "harness/exec-plans/",
    "docs/",
)
ISSUE_RE = re.compile(r"^#\d+$")
COMMON_KEYS = {"id", "statement", "status", "evidence", "validate_in", "issues"}

# file -> (id prefix, vocabulary key, extra rule keys, required rule keys)
FILES: dict[str, dict[str, Any]] = {
    "role_families": {
        "prefix": "RF",
        "vocab": ["roles"],
        "extra": {"role", "family", "rank", "when"},
        "required": {"role", "family", "rank"},
    },
    "diagnostic_moves": {
        "prefix": "DM",
        "vocab": ["diagnostics", "moves"],
        "extra": {"diagnostic", "move"},
        "required": {"diagnostic", "move"},
    },
    "shape_structures": {
        "prefix": "SS",
        "vocab": ["structures"],
        "extra": {"when", "prefer", "families", "backend", "avoid", "baseline"},
        "required": {"when", "prefer", "families"},
    },
}


def normalize(text: str) -> str:
    """Collapse all whitespace so quotes can span wrapped lines."""
    return " ".join(text.split())


class Checker:
    """Validate the knowledge files under one repository root."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.errors: list[str] = []
        self.texts: dict[str, str | None] = {}
        self.matrix: dict[str, set[str]] = {}

    def error(self, where: str, message: str) -> None:
        """Record one problem."""
        self.errors.append(f"{where}: {message}")

    def load_matrix(self) -> None:
        """Load the family names per backend from the capability matrix."""
        path = self.root / MATRIX
        if not path.exists():
            self.error(MATRIX, "missing; run harness/gen_capability_matrix.py")
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        self.matrix = {
            backend: {row["family"] for row in rows}
            for backend, rows in data["families"].items()
        }

    def text_of(self, rel: str) -> str | None:
        """Return the normalized text of a repo file, or None if missing."""
        if rel not in self.texts:
            path = self.root / rel
            ok = path.is_file() and not Path(rel).is_absolute() and ".." not in rel
            self.texts[rel] = normalize(path.read_text("utf-8")) if ok else None
        return self.texts[rel]

    def check_evidence(self, where: str, rule: dict[str, Any]) -> None:
        """Check that each evidence quote is present in its cited file."""
        evidence = rule.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            self.error(where, "needs at least one evidence entry")
            return
        folders: list[str] = []
        for entry in evidence:
            if not (
                isinstance(entry, dict)
                and set(entry) == {"path", "quote"}
                and all(isinstance(v, str) and v for v in entry.values())
            ):
                self.error(where, "evidence entries need non-empty 'path' and 'quote'")
                continue
            path = entry["path"]
            folders.append(path)
            if not path.startswith(EVIDENCE_FOLDERS):
                self.error(
                    where, f"evidence path {path!r} is outside the allowed folders"
                )
                continue
            text = self.text_of(path)
            if text is None:
                self.error(where, f"evidence file {path!r} does not exist")
            elif normalize(entry["quote"]) not in text:
                self.error(
                    where,
                    f"quote not found in {path}: {entry['quote']!r}. The source "
                    "changed; re-read it and update the rule or its quote",
                )
        if rule.get("status") == "validated" and not any(
            f.startswith("_benchmarks/") for f in folders
        ):
            self.error(where, "'validated' rules must cite a file under _benchmarks/")

    def check_common(
        self, where: str, rule: dict[str, Any], spec: dict[str, Any]
    ) -> None:
        """Check the fields every rule has."""
        allowed = COMMON_KEYS | spec["extra"]
        for key in sorted(set(rule) - allowed):
            self.error(where, f"unknown key {key!r}")
        for key in sorted((spec["required"] | {"statement", "status"}) - set(rule)):
            self.error(where, f"missing key {key!r}")
        if not isinstance(rule.get("statement"), str) or not rule.get("statement"):
            self.error(where, "statement must be a non-empty string")
        status = rule.get("status")
        if status not in STATUSES:
            self.error(where, f"status {status!r} must be one of {sorted(STATUSES)}")
        for key in ("validate_in", "issues"):
            for issue in rule.get(key, []):
                if not ISSUE_RE.match(str(issue)):
                    self.error(where, f"{key} entry {issue!r} is not '#NNN'")
        if status == "proposed" and not rule.get("validate_in"):
            self.error(
                where, "'proposed' rules need validate_in (the issue that tests them)"
            )
        self.check_evidence(where, rule)

    def check_families(
        self, where: str, rule: dict[str, Any], names: list[str]
    ) -> None:
        """Check family names against the capability matrix."""
        backend = rule.get("backend", "stats")
        if backend not in BACKENDS:
            self.error(where, f"backend {backend!r} must be one of {sorted(BACKENDS)}")
            return
        for name in names:
            if name not in self.matrix.get(backend, set()):
                self.error(
                    where, f"family {name!r} is not in the {backend} capability matrix"
                )

    def vocabulary(
        self, name: str, data: dict[str, Any], key: str
    ) -> dict[str, dict[str, Any]]:
        """Return one vocabulary section as id -> entry, checking its shape."""
        found: dict[str, dict[str, Any]] = {}
        for entry in data.get(key, []):
            ident = entry.get("id") if isinstance(entry, dict) else None
            where = f"{name}.json {key}[{ident}]"
            if not isinstance(ident, str) or not ident:
                self.error(where, "entries need a string 'id'")
            elif ident in found:
                self.error(where, "duplicate id")
            else:
                found[ident] = entry
            if isinstance(entry, dict):
                if not entry.get("description"):
                    self.error(where, "missing description")
                issue = entry.get("issue")
                if issue is not None and not ISSUE_RE.match(str(issue)):
                    self.error(where, f"issue {issue!r} is not '#NNN' or null")
        if not found:
            self.error(f"{name}.json", f"vocabulary {key!r} is empty")
        return found

    def check_file(self, name: str) -> int:
        """Validate one knowledge file and return its rule count."""
        spec = FILES[name]
        rel = f"harness/knowledge/{name}.json"
        path = self.root / rel
        if not path.exists():
            self.error(rel, "missing")
            return 0
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            self.error(rel, f"invalid JSON: {exc}")
            return 0
        if data.get("schema_version") != 1:
            self.error(rel, "schema_version must be 1")
        vocab = {key: self.vocabulary(name, data, key) for key in spec["vocab"]}
        rules = data.get("rules", [])
        if not rules:
            self.error(rel, "no rules")
        seen: set[str] = set()
        used: dict[str, set[str]] = {key: set() for key in spec["vocab"]}
        pairs: set[tuple[str, ...]] = set()
        for rule in rules:
            ident = str(rule.get("id"))
            where = f"{name}.json {ident}"
            if not re.fullmatch(rf"{spec['prefix']}-\d{{2}}", ident):
                self.error(where, f"id must look like {spec['prefix']}-NN")
            if ident in seen:
                self.error(where, "duplicate id")
            seen.add(ident)
            self.check_common(where, rule, spec)
            self.check_rule(name, where, rule, vocab, used, pairs)
        for key, entries in vocab.items():
            for ident in sorted(set(entries) - used[key]):
                if entries[ident].get("gap"):
                    continue  # a role with no rule says why in 'gap'
                self.error(
                    f"{name}.json {key}[{ident}]", "declared but used by no rule"
                )
        return len(rules)

    def use(
        self,
        where: str,
        vocab: dict[str, dict[str, dict[str, Any]]],
        used: dict[str, set[str]],
        key: str,
        ident: Any,
    ) -> None:
        """Check that a rule uses a declared vocabulary entry and mark it used."""
        if ident not in vocab[key]:
            self.error(where, f"{ident!r} is not declared in {key}")
        else:
            used[key].add(ident)

    def check_rule(
        self,
        name: str,
        where: str,
        rule: dict[str, Any],
        vocab: dict[str, dict[str, dict[str, Any]]],
        used: dict[str, set[str]],
        pairs: set[tuple[str, ...]],
    ) -> None:
        """Check the fields specific to one kind of rule file."""
        if name == "role_families":
            self.use(where, vocab, used, "roles", rule.get("role"))
            self.check_families(where, rule, [rule.get("family", "")])
            if rule.get("rank") not in {"default", "candidate"}:
                self.error(where, "rank must be 'default' or 'candidate'")
            pair = (str(rule.get("role")), str(rule.get("family")))
            if pair in pairs:
                self.error(where, f"duplicate role/family pair {pair}")
            pairs.add(pair)
        elif name == "diagnostic_moves":
            self.use(where, vocab, used, "diagnostics", rule.get("diagnostic"))
            self.use(where, vocab, used, "moves", rule.get("move"))
            pair = (str(rule.get("diagnostic")), str(rule.get("move")))
            if pair in pairs:
                self.error(where, f"duplicate diagnostic/move pair {pair}")
            pairs.add(pair)
        else:
            when = rule.get("when")
            if not (
                isinstance(when, list)
                and when
                and all(isinstance(w, str) for w in when)
            ):
                self.error(where, "when must be a non-empty list of strings")
            for key in ("prefer", "baseline"):
                for ident in rule.get(key, []):
                    self.use(where, vocab, used, "structures", ident)
            families = rule.get("families", [])
            self.check_families(where, rule, families)
            if not rule.get("prefer") and not families:
                self.error(where, "needs prefer or families")

    def check_roles(self) -> None:
        """Check role-level invariants: one default, and gaps are stated."""
        path = self.root / "harness/knowledge/role_families.json"
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        defaults: dict[str, int] = {}
        covered: set[str] = set()
        for rule in data.get("rules", []):
            covered.add(rule.get("role"))
            if rule.get("rank") == "default":
                defaults[rule["role"]] = defaults.get(rule["role"], 0) + 1
        for role, count in defaults.items():
            if count > 1:
                self.error(f"role_families.json roles[{role}]", "more than one default")
        for entry in data.get("roles", []):
            where = f"role_families.json roles[{entry.get('id')}]"
            if entry.get("treatment") not in {"family", "structure", "excluded"}:
                self.error(where, "treatment must be family, structure, or excluded")
            if not isinstance(entry.get("in_issue_212"), bool):
                self.error(where, "in_issue_212 must be true or false")
            if entry.get("id") not in covered and not entry.get("gap"):
                self.error(where, "has no rule and no 'gap' note")

    def run(self) -> tuple[int, list[str]]:
        """Run every check and return ``(rule count, errors)``."""
        self.load_matrix()
        total = sum(self.check_file(name) for name in FILES)
        self.check_roles()
        return total, self.errors


def main() -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    args = parser.parse_args()
    total, errors = Checker(args.root.resolve()).run()
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print(f"{len(errors)} knowledge error(s)", file=sys.stderr)
        return 1
    print(f"knowledge: ok ({total} rules)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
