"""Schema-inference corpus (#217): 10 tables with hand-written expected schemas.

Each ``tests/tabular/corpus/<name>.csv`` has a ``<name>.schema.json`` with the
expected role and ``optional`` flag per column (and the delimiter for
delimited strings). ``corpus/build_corpus.py`` regenerates all files.
"""

import json
from pathlib import Path

import pytest

from dmx.tabular import Schema, infer_schema, load_table

CORPUS = Path(__file__).parent / "corpus"
NAMES = sorted(p.name[: -len(".schema.json")] for p in CORPUS.glob("*.schema.json"))


def test_corpus_has_ten_tables() -> None:
    assert len(NAMES) == 10
    assert all((CORPUS / f"{n}.csv").is_file() for n in NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_inference_matches_expected_schema(name: str) -> None:
    expected = json.loads((CORPUS / f"{name}.schema.json").read_text())
    table = load_table(CORPUS / f"{name}.csv")
    inferred = infer_schema(table.df)

    assert list(inferred.names) == [f["name"] for f in expected["fields"]]
    for want in expected["fields"]:
        got = inferred[want["name"]]
        assert (got.role.value, got.optional) == (
            want["role"],
            want["optional"],
        ), f"{name}.{want['name']}: {got.options.get('reason')}"
        if "delimiter" in want.get("options", {}):
            assert got.options["delimiter"] == want["options"]["delimiter"]


@pytest.mark.parametrize("name", NAMES)
def test_group_key_is_assigned_not_inferred(name: str) -> None:
    expected = json.loads((CORPUS / f"{name}.schema.json").read_text())
    key = expected["group_key"]
    if key is None:
        pytest.skip("no group key")
    table = load_table(CORPUS / f"{name}.csv")
    schema = infer_schema(table.df)
    assert schema[key].role.value != "group_key"
    schema.set_role(key, "group_key")
    assert Schema.from_json(schema.to_json()) == schema
