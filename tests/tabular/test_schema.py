"""Tests for ``dmx.tabular.schema`` (#212)."""

import json
from typing import Any

import pytest

from dmx.tabular import (
    SCHEMA_VERSION,
    FieldSpec,
    Role,
    Schema,
    SchemaError,
    allowed_families,
)


def _spec_for(role: Role) -> FieldSpec:
    fams = allowed_families(role)
    return FieldSpec(
        name=f"f_{role.value}",
        role=role,
        family=fams[0] if fams else None,
        candidates=fams,
        optional=True,
        options={"note": "x", "n": [1, 2]},
        sensitive=True,
    )


@pytest.mark.parametrize("role", list(Role))
def test_json_round_trip_every_role(role: Any) -> None:
    schema = Schema([_spec_for(role), FieldSpec("other", Role.CATEGORICAL)])
    again = Schema.from_json(schema.to_json())
    assert again == schema
    assert again[f"f_{role.value}"].role is role
    assert Schema.from_json(schema.to_json(indent=None)) == schema


def test_all_spec_roles_exist() -> None:
    expected = {
        "continuous", "positive_continuous", "count", "binary", "categorical",
        "id", "text_bag", "text_sequence", "set", "sequence", "datetime",
        "ignored", "group_key", "label",
    }  # fmt: skip
    assert {r.value for r in Role} == expected


def test_json_has_version() -> None:
    assert json.loads(Schema().to_json())["version"] == SCHEMA_VERSION


def test_string_role_is_converted() -> None:
    assert FieldSpec("a", "count").role is Role.COUNT  # type: ignore[arg-type]


def test_invalid_role() -> None:
    with pytest.raises(SchemaError, match="Unknown role 'nope'"):
        FieldSpec("a", "nope")  # type: ignore[arg-type]


def test_invalid_family_for_role() -> None:
    with pytest.raises(SchemaError, match="not valid for role 'text_bag'"):
        FieldSpec("a", Role.TEXT_BAG, family="Gaussian")
    with pytest.raises(SchemaError, match="Allowed families"):
        FieldSpec("a", Role.COUNT, family="Gaussian")


def test_invalid_candidate() -> None:
    with pytest.raises(SchemaError, match="candidate 'Poisson'"):
        FieldSpec("a", Role.CONTINUOUS, candidates=("Gaussian", "Poisson"))


def test_group_key_is_carried_not_modeled() -> None:
    assert allowed_families(Role.GROUP_KEY) == ("Ignored",)
    with pytest.raises(SchemaError, match="not valid for role 'group_key'"):
        FieldSpec("g", Role.GROUP_KEY, family="Categorical")


def test_bad_field_inputs() -> None:
    with pytest.raises(SchemaError, match="non-empty"):
        FieldSpec("", Role.COUNT)
    with pytest.raises(SchemaError, match="not the string"):
        FieldSpec("a", Role.COUNT, candidates="Poisson")  # type: ignore[arg-type]
    with pytest.raises(SchemaError, match="duplicate"):
        FieldSpec("a", Role.COUNT, candidates=("Poisson", "Poisson"))
    with pytest.raises(SchemaError, match="JSON-serializable"):
        FieldSpec("a", Role.COUNT, options={"x": object()})


def test_duplicate_names_rejected() -> None:
    with pytest.raises(SchemaError, match="Duplicate"):
        Schema([FieldSpec("a", Role.COUNT), FieldSpec("a", Role.BINARY)])


def test_from_json_errors() -> None:
    with pytest.raises(SchemaError, match="not valid JSON"):
        Schema.from_json("{")
    with pytest.raises(SchemaError, match="'version'"):
        Schema.from_json("{}")
    with pytest.raises(SchemaError, match="Unsupported schema version 99"):
        Schema.from_json('{"version": 99, "fields": []}')
    with pytest.raises(SchemaError, match="'fields' list"):
        Schema.from_json('{"version": 1}')
    with pytest.raises(SchemaError, match="missing required"):
        Schema.from_json('{"version": 1, "fields": [{"name": "a"}]}')
    with pytest.raises(SchemaError, match="unknown keys"):
        Schema.from_json(
            '{"version": 1, "fields": [{"name": "a", "role": "count", "x": 1}]}'
        )
    bad = (
        '{"version": 1, "fields": '
        '[{"name": "a", "role": "count", "family": "Gaussian"}]}'
    )
    with pytest.raises(SchemaError, match="not valid for role"):
        Schema.from_json(bad)


def test_edit_helpers() -> None:
    schema = Schema(
        [
            FieldSpec("zip", Role.POSITIVE_CONTINUOUS, family="Gamma",
                      candidates=("Gamma", "Exponential")),
            FieldSpec("n", Role.COUNT),
        ]
    )  # fmt: skip
    # "treat zip code as an ID, not a number": incompatible family is cleared.
    schema.set_role("zip", "id")
    assert schema["zip"].role is Role.ID
    assert schema["zip"].family is None
    assert schema["zip"].candidates == ()
    schema.set_family("n", "Poisson").set_candidates("n", ["Poisson", "Geometric"])
    assert schema["n"].family == "Poisson"
    assert schema["n"].candidates == ("Poisson", "Geometric")
    schema.set_family("n", None)
    assert schema["n"].family is None
    schema.ignore("n")
    assert schema["n"].role is Role.IGNORED
    schema.drop("zip")
    assert schema.names == ("n",)
    assert len(schema) == 1 and "n" in schema and "zip" not in schema


def test_set_role_keeps_valid_family() -> None:
    schema = Schema([FieldSpec("a", Role.POSITIVE_CONTINUOUS, family="Gamma")])
    schema.set_role("a", Role.POSITIVE_CONTINUOUS)
    assert schema["a"].family == "Gamma"
    schema.set_role("a", Role.CONTINUOUS)
    assert schema["a"].family is None


def test_failed_edit_leaves_schema_unchanged() -> None:
    schema = Schema([FieldSpec("a", Role.COUNT, family="Poisson")])
    before = Schema.from_json(schema.to_json())
    with pytest.raises(SchemaError):
        schema.set_family("a", "Gaussian")
    with pytest.raises(SchemaError):
        schema.set_role("a", "nope")
    with pytest.raises(SchemaError, match="No field named 'zzz'"):
        schema.set_role("zzz", "count")
    with pytest.raises(SchemaError):
        schema.drop("zzz")
    assert schema == before


def test_add_and_misc() -> None:
    schema = Schema().add(FieldSpec("a", Role.BINARY))
    assert [f.name for f in schema] == ["a"]
    assert "Schema(" in repr(schema)
    assert schema != 3
    with pytest.raises(SchemaError, match="Expected a FieldSpec"):
        schema.add("a")  # type: ignore[arg-type]
    with pytest.raises(SchemaError):
        allowed_families("nope")


def test_set_sensitive_and_optional_flags() -> None:
    schema = Schema([FieldSpec("a", Role.CATEGORICAL), FieldSpec("b", Role.CONTINUOUS)])
    assert schema.set_sensitive("a") is schema
    assert schema["a"].sensitive and not schema["b"].sensitive
    schema.set_sensitive("a", False).set_optional("b")
    assert not schema["a"].sensitive and schema["b"].optional
    assert schema.names == ("a", "b")
    with pytest.raises(SchemaError):
        schema.set_sensitive("missing")
