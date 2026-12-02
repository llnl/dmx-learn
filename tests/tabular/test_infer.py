"""Tests for ``dmx.tabular.infer`` (#213): one test per heuristic."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from dmx.tabular import InferenceConfig, Role, Schema, SchemaError, infer_schema

N = 200


def _role(series: pd.Series, **cfg: Any) -> Role:
    config = InferenceConfig(**cfg) if cfg else None
    return infer_schema(pd.DataFrame({"x": series}), config)["x"].role


@pytest.fixture(name="rng")
def fixture_rng() -> Any:
    return np.random.RandomState(0)


def test_all_missing_is_ignored() -> None:
    assert _role(pd.Series([None] * 10, dtype=object)) is Role.IGNORED


def test_constant_is_ignored() -> None:
    assert _role(pd.Series([3] * 10)) is Role.IGNORED
    assert _role(pd.Series(["a"] * 10)) is Role.IGNORED


def test_bool_dtype_is_binary() -> None:
    assert _role(pd.Series([True, False] * 10)) is Role.BINARY


def test_two_valued_integers_and_strings_are_binary() -> None:
    assert _role(pd.Series([0, 1] * 10)) is Role.BINARY
    assert _role(pd.Series(["yes", "no"] * 10)) is Role.BINARY


def test_datetime_dtype() -> None:
    s = pd.Series(pd.date_range("2020-01-01", periods=N))
    assert _role(s) is Role.DATETIME


def test_datetime_strings() -> None:
    s = pd.Series(pd.date_range("2020-01-01", periods=N).strftime("%Y-%m-%d"))
    assert _role(s) is Role.DATETIME
    assert _role(s, datetime_min_fraction=1.1) is not Role.DATETIME


def test_integer_id_by_cardinality() -> None:
    assert _role(pd.Series(np.arange(N))) is Role.ID
    assert _role(pd.Series(np.arange(N)), id_unique_ratio=1.1) is not Role.ID


def test_id_needs_min_rows() -> None:
    assert _role(pd.Series(np.arange(10))) is not Role.ID


def test_string_id() -> None:
    assert _role(pd.Series([f"u{i}" for i in range(N)])) is Role.ID


def test_low_cardinality_integers_are_categorical(rng: np.random.RandomState) -> None:
    s = pd.Series(rng.randint(0, 5, N))
    assert _role(s) is Role.CATEGORICAL


def test_wide_nonnegative_integers_are_count(rng: np.random.RandomState) -> None:
    s = pd.Series(rng.poisson(30, N))
    assert _role(s) is Role.COUNT
    assert _role(s, categorical_max_cardinality=1000) is Role.CATEGORICAL


def test_negative_integers_are_continuous(rng: np.random.RandomState) -> None:
    assert _role(pd.Series(rng.randint(-50, 50, N))) is Role.CONTINUOUS


def test_whole_valued_floats_count_as_integers(rng: np.random.RandomState) -> None:
    assert _role(pd.Series(rng.poisson(30, N).astype(float))) is Role.COUNT


def test_skewed_positive_floats(rng: np.random.RandomState) -> None:
    s = pd.Series(rng.lognormal(0, 1.5, N))
    assert _role(s) is Role.POSITIVE_CONTINUOUS
    assert _role(s, skew_threshold=1e6) is Role.CONTINUOUS


def test_symmetric_floats_are_continuous(rng: np.random.RandomState) -> None:
    assert _role(pd.Series(rng.normal(size=N))) is Role.CONTINUOUS
    assert _role(pd.Series(rng.uniform(1, 2, N))) is Role.CONTINUOUS


def test_free_text_is_text_bag() -> None:
    s = pd.Series([f"the quick brown fox {i} jumps over" for i in range(N)])
    assert _role(s) is Role.TEXT_BAG


def test_delimited_set_and_sequence() -> None:
    sets = pd.Series(["a,b", "b,c,d", "a,d", "c,e"] * 10)
    seqs = pd.Series(["a,a,b", "b,b,c", "a,a,a,d", "c,c"] * 10)
    schema = infer_schema(pd.DataFrame({"s": sets, "q": seqs}))
    assert schema["s"].role is Role.SET and schema["s"].options["delimiter"] == ","
    assert schema["q"].role is Role.SEQUENCE
    pipes = pd.Series(["a|b", "b|c|d", "a|d", "c|e"] * 10)
    assert infer_schema(pd.DataFrame({"p": pipes}))["p"].options["delimiter"] == "|"


def test_python_lists_and_sets() -> None:
    lists = pd.Series([[1, 2], [3], [4, 5, 6], [1]] * 5)
    sets = pd.Series([{1, 2}, {3}, {4, 5, 6}, {1}] * 5)
    assert _role(lists) is Role.SEQUENCE
    assert _role(sets) is Role.SET


def test_categorical_strings_and_categorical_dtype(rng: np.random.RandomState) -> None:
    s = pd.Series(rng.choice(list("abcde"), N))
    assert _role(s) is Role.CATEGORICAL
    assert _role(s.astype("category")) is Role.CATEGORICAL


def test_unsupported_objects_are_ignored() -> None:
    assert _role(pd.Series([object(), 1, "a"] * 5)) is Role.IGNORED


def test_missingness_rate_and_optional() -> None:
    s = pd.Series([1.5, np.nan, 2.5, 3.1, np.nan, 0.2, 9.9, 4.4, 5.5, 6.6])
    spec = infer_schema(pd.DataFrame({"x": s}))["x"]
    assert spec.optional and spec.options["missing_rate"] == pytest.approx(0.2)
    full = infer_schema(pd.DataFrame({"x": [1.5, 2.5, 3.5]}))["x"]
    assert not full.optional and full.options["missing_rate"] == 0.0


def test_reasons_present_for_every_field(rng: np.random.RandomState) -> None:
    df = pd.DataFrame(
        {
            "const": [1] * N,
            "flag": rng.randint(0, 2, N).astype(bool),
            "id": np.arange(N),
            "cat": rng.choice(list("abc"), N),
            "cnt": rng.poisson(30, N),
            "pos": rng.lognormal(0, 1.5, N),
            "real": rng.normal(size=N),
            "when": pd.date_range("2020-01-01", periods=N),
            "txt": ["one two three four five six"] * (N - 1) + ["a b c d e f g"],
            "lst": [[1, 2]] * (N - 1) + [[3]],
            "empty": [None] * N,
            "weird": [object()] * N,
        }
    )
    schema = infer_schema(df)
    assert schema.names == tuple(df.columns)
    for spec in schema:
        assert isinstance(spec.options["reason"], str) and spec.options["reason"]
    # Result survives the JSON round-trip.
    assert Schema.from_json(schema.to_json()) == schema


def test_config_is_documented_in_one_place() -> None:
    cfg = InferenceConfig()
    assert cfg.id_unique_ratio == 0.9 and cfg.delimiters[0] == ","


def test_duplicate_column_names_raise() -> None:
    df = pd.DataFrame([[1.5, 2.5]], columns=[1, "1"])
    with pytest.raises(SchemaError, match="Duplicate"):
        infer_schema(df)


def test_empty_frame() -> None:
    assert len(infer_schema(pd.DataFrame())) == 0
    assert _role(pd.Series([], dtype=float)) is Role.IGNORED


def test_integer_columns_record_bounds(rng: np.random.RandomState) -> None:
    df = pd.DataFrame(
        {
            "cnt": rng.poisson(30, N),
            "cat": rng.randint(0, 5, N),
            "flag": rng.randint(0, 2, N),
        }
    )
    schema = infer_schema(df)
    for name in df.columns:
        assert schema[name].options["min_val"] == int(df[name].min())
        assert schema[name].options["max_val"] == int(df[name].max())


def test_list_literal_columns() -> None:
    sets = pd.Series(["['a', 'b']", "['c']", "['a', 'd', 'e']", "['b']"] * 10)
    seqs = pd.Series(["['a', 'a']", "['b', 'c', 'b']", "['a']", "['c', 'c']"] * 10)
    schema = infer_schema(pd.DataFrame({"s": sets, "q": seqs}))
    assert schema["s"].role is Role.SET and schema["s"].options["format"] == "literal"
    assert schema["q"].role is Role.SEQUENCE
    off = InferenceConfig(literal_min_fraction=1.1)
    # Without literal detection the strings fall back to delimiter rules.
    assert "format" not in infer_schema(pd.DataFrame({"s": sets}), off)["s"].options


def test_nested_list_literals_are_ignored_with_reason() -> None:
    nested = pd.Series(
        [f'[[{i}.5, "p"], [2.5, "q"]]' for i in range(10)] + ['[[3.5, "r"]]'] * 10
    )
    spec = infer_schema(pd.DataFrame({"x": nested}))["x"]
    assert spec.role is Role.IGNORED and "not supported" in spec.options["reason"]


def test_time_of_day_strings_are_not_datetimes() -> None:
    times = pd.Series([f"{h:02d}:00" for h in range(24)] * 3)
    assert _role(times) is not Role.DATETIME
