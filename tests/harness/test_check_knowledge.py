"""Tests for the knowledge-rule validator in ``harness/check_knowledge.py``."""

import copy
import json
from pathlib import Path
from typing import Any, Callable

from harness import check_knowledge

REPO = Path(__file__).resolve().parents[2]
SOURCE = "_references/note.md"
SOURCE_TEXT = "Use a mixture when the data are\nheterogeneous and grouped.\n"
QUOTE = "Use a mixture when the data are heterogeneous"


def evidence(quote: str = QUOTE) -> list[dict[str, str]]:
    """Return one valid evidence entry."""
    return [{"path": SOURCE, "quote": quote}]


BASE: dict[str, dict[str, Any]] = {
    "role_families": {
        "schema_version": 1,
        "roles": [
            {
                "id": "continuous",
                "description": "d",
                "in_issue_212": True,
                "treatment": "family",
            },
            {
                "id": "datetime",
                "description": "d",
                "in_issue_212": True,
                "treatment": "excluded",
                "gap": "no family yet",
            },
        ],
        "rules": [
            {
                "id": "RF-01",
                "role": "continuous",
                "family": "GaussianDistribution",
                "rank": "default",
                "statement": "s",
                "status": "documented",
                "evidence": evidence(),
            }
        ],
    },
    "diagnostic_moves": {
        "schema_version": 1,
        "diagnostics": [{"id": "d1", "description": "d", "issue": "#230"}],
        "moves": [{"id": "m1", "description": "d", "issue": None}],
        "rules": [
            {
                "id": "DM-01",
                "diagnostic": "d1",
                "move": "m1",
                "statement": "s",
                "status": "proposed",
                "validate_in": ["#237"],
                "evidence": evidence(),
            }
        ],
    },
    "shape_structures": {
        "schema_version": 1,
        "structures": [
            {"id": "mixture_k", "description": "d", "issue": "#233"},
            {"id": "composite", "description": "d", "issue": "#233"},
        ],
        "rules": [
            {
                "id": "SS-01",
                "when": ["heterogeneous records"],
                "prefer": ["mixture_k"],
                "baseline": ["composite"],
                "families": ["MixtureDistribution"],
                "statement": "s",
                "status": "documented",
                "evidence": evidence(),
            }
        ],
    },
}
MATRIX = {
    "families": {
        "stats": [
            {"family": "GaussianDistribution"},
            {"family": "MixtureDistribution"},
        ],
        "bstats": [{"family": "MixtureDistribution"}],
    }
}


def build(
    root: Path, edit: Callable[[dict[str, dict[str, Any]]], None] | None = None
) -> None:
    """Write the base knowledge tree under ``root``, after applying ``edit``."""
    files = copy.deepcopy(BASE)
    if edit:
        edit(files)
    (root / "harness/generated").mkdir(parents=True)
    (root / "harness/generated/capability-matrix.json").write_text(json.dumps(MATRIX))
    (root / "_references").mkdir()
    (root / SOURCE).write_text(SOURCE_TEXT, encoding="utf-8")
    (root / "harness/knowledge").mkdir()
    for name, data in files.items():
        (root / f"harness/knowledge/{name}.json").write_text(json.dumps(data))


def problems(root: Path) -> str:
    """Return all validator errors for ``root`` as one string."""
    return "\n".join(check_knowledge.Checker(root).run()[1])


def test_valid_tree_passes(tmp_path: Path) -> None:
    build(tmp_path)
    total, errors = check_knowledge.Checker(tmp_path).run()
    assert not errors
    assert total == 3


def test_quote_may_span_wrapped_lines_but_must_exist(tmp_path: Path) -> None:
    def edit(files: dict[str, dict[str, Any]]) -> None:
        files["role_families"]["rules"][0]["evidence"] = evidence("not in the source")

    build(tmp_path, edit)
    text = problems(tmp_path)
    assert "quote not found in _references/note.md" in text
    assert "The source changed" in text


def test_evidence_path_problems(tmp_path: Path) -> None:
    def edit(files: dict[str, dict[str, Any]]) -> None:
        rules = files["role_families"]["rules"]
        rules[0]["evidence"] = [
            {"path": "_references/missing.md", "quote": "x"},
            {"path": "src/dmx/stats/gaussian.py", "quote": "x"},
        ]

    build(tmp_path, edit)
    text = problems(tmp_path)
    assert "does not exist" in text
    assert "outside the allowed folders" in text


def test_family_must_be_in_the_capability_matrix(tmp_path: Path) -> None:
    def edit(files: dict[str, dict[str, Any]]) -> None:
        files["role_families"]["rules"][0]["family"] = "NoSuchDistribution"
        files["shape_structures"]["rules"][0]["backend"] = "bstats"
        files["shape_structures"]["rules"][0]["families"] = ["GaussianDistribution"]

    build(tmp_path, edit)
    text = problems(tmp_path)
    assert "'NoSuchDistribution' is not in the stats capability matrix" in text
    assert "'GaussianDistribution' is not in the bstats capability matrix" in text


def test_vocabulary_must_be_declared_and_used(tmp_path: Path) -> None:
    def edit(files: dict[str, dict[str, Any]]) -> None:
        files["diagnostic_moves"]["rules"][0]["move"] = "undeclared"
        files["shape_structures"]["structures"].append(
            {"id": "orphan", "description": "d", "issue": None}
        )

    build(tmp_path, edit)
    text = problems(tmp_path)
    assert "'undeclared' is not declared in moves" in text
    assert "moves[m1]: declared but used by no rule" in text
    assert "structures[orphan]: declared but used by no rule" in text


def test_role_without_rule_needs_a_gap(tmp_path: Path) -> None:
    def edit(files: dict[str, dict[str, Any]]) -> None:
        del files["role_families"]["roles"][1]["gap"]

    build(tmp_path, edit)
    assert "roles[datetime]" in problems(tmp_path)


def test_status_rules(tmp_path: Path) -> None:
    def edit(files: dict[str, dict[str, Any]]) -> None:
        del files["diagnostic_moves"]["rules"][0]["validate_in"]
        files["role_families"]["rules"][0]["status"] = "validated"
        files["shape_structures"]["rules"][0]["status"] = "guess"

    build(tmp_path, edit)
    text = problems(tmp_path)
    assert "'proposed' rules need validate_in" in text
    assert "'validated' rules must cite a file under _benchmarks/" in text
    assert "status 'guess' must be one of" in text


def test_ids_keys_and_duplicates(tmp_path: Path) -> None:
    def edit(files: dict[str, dict[str, Any]]) -> None:
        rules = files["role_families"]["rules"]
        second = copy.deepcopy(rules[0])
        second["typo_key"] = 1
        rules.append(second)
        rules[0]["id"] = "XX-1"
        files["role_families"]["rules"][0]["rank"] = "best"

    build(tmp_path, edit)
    text = problems(tmp_path)
    assert "id must look like RF-NN" in text
    assert "unknown key 'typo_key'" in text
    assert "duplicate role/family pair" in text
    assert "rank must be 'default' or 'candidate'" in text


def test_one_default_per_role(tmp_path: Path) -> None:
    def edit(files: dict[str, dict[str, Any]]) -> None:
        rules = files["role_families"]["rules"]
        second = copy.deepcopy(rules[0])
        second["id"] = "RF-02"
        second["family"] = "MixtureDistribution"
        rules.append(second)

    build(tmp_path, edit)
    assert "more than one default" in problems(tmp_path)


def test_invalid_json_and_missing_matrix(tmp_path: Path) -> None:
    build(tmp_path)
    (tmp_path / "harness/knowledge/shape_structures.json").write_text("{nope")
    (tmp_path / "harness/generated/capability-matrix.json").unlink()
    text = problems(tmp_path)
    assert "invalid JSON" in text
    assert "capability-matrix.json: missing" in text


def test_real_knowledge_files_are_valid() -> None:
    total, errors = check_knowledge.Checker(REPO).run()
    assert not errors
    assert total > 30


def test_real_rules_cover_the_roles_of_issue_212() -> None:
    path = REPO / "harness/knowledge/role_families.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    roles = {r["id"] for r in data["roles"] if r["in_issue_212"]}
    expected = {
        "continuous", "positive-continuous", "count", "binary", "categorical",
        "high-cardinality-id", "text-bag", "text-sequence", "set",
        "ordered-sequence", "datetime", "ignored", "group-key", "label",
        "sensitive-flag",
    }  # fmt: skip
    assert roles == expected
