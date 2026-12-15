"""Tests for ``dmx.tabular.table`` and ``dmx.tabular.records`` (#215)."""

import gzip
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from dmx.stats import CompositeEstimator
from dmx.tabular import (
    FieldSpec,
    Role,
    Schema,
    Table,
    TableError,
    apply_defaults,
    build_estimator,
    load_table,
    modeled_fields,
)
from dmx.tabular.listparse import is_nested, parse_literal_list
from dmx.utils.estimation import best_of

DATA = Path(__file__).resolve().parents[2] / "data"


def _records(df: Any, *specs: Any) -> Any:
    return load_table(df).to_records(Schema(specs))


# --- load_table -----------------------------------------------------------


def test_load_dataframe_and_table_passthrough() -> None:
    df = pd.DataFrame({"a": [1, 2]})
    table = load_table(df)
    assert isinstance(table, Table) and len(table) == 2 and table.df is df
    assert load_table(table) is table
    assert table.columns == ("a",)
    with pytest.raises(TableError, match="Reader options"):
        load_table(df, sep=";")


def test_load_csv_tsv_and_gzip(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    df.to_csv(tmp_path / "t.csv", index=False)
    df.to_csv(tmp_path / "t.tsv", index=False, sep="\t")
    with gzip.open(tmp_path / "t.csv.gz", "wt") as fh:
        df.to_csv(fh, index=False)
    for name in ("t.csv", "t.tsv", "t.csv.gz"):
        table = load_table(tmp_path / name)
        assert table.df.equals(df) and (table.source or "").endswith(name)
    assert load_table(str(tmp_path / "t.csv"), usecols=["a"]).columns == ("a",)


def test_load_parquet(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    df = pd.DataFrame({"a": [1, 2]})
    df.to_parquet(tmp_path / "t.parquet")
    assert load_table(tmp_path / "t.parquet").df.equals(df)


def test_load_errors(tmp_path: Path) -> None:
    with pytest.raises(TableError, match="No such file"):
        load_table(tmp_path / "nope.csv")
    (tmp_path / "t.xlsx").write_text("x")
    with pytest.raises(TableError, match="Unsupported file type"):
        load_table(tmp_path / "t.xlsx")
    with pytest.raises(TableError, match="Duplicate column"):
        Table(pd.DataFrame([[1, 2]], columns=[1, "1"]))


def test_column_lookup() -> None:
    table = load_table(pd.DataFrame({"a": [1]}))
    assert table.column("a").tolist() == [1]
    with pytest.raises(TableError, match="No column named 'z'"):
        table.column("z")


# --- to_records: one test per conversion rule -----------------------------


def test_records_follow_schema_order_and_drop_ignored() -> None:
    df = pd.DataFrame({"a": [1.5, 2.5], "b": ["u", "v"], "c": [1, 2], "d": [0, 1]})
    schema = Schema(
        [
            FieldSpec("b", Role.CATEGORICAL),
            FieldSpec("c", Role.IGNORED),
            FieldSpec("a", Role.CONTINUOUS),
            FieldSpec("d", Role.ID),  # id defaults to the Ignored family
        ]
    )
    assert load_table(df).to_records(schema) == [("u", 1.5), ("v", 2.5)]
    assert [f.name for f in modeled_fields(schema)] == ["b", "a"]
    schema.set_family("d", "Categorical")
    assert load_table(df).to_records(schema) == [("u", 1.5, 0), ("v", 2.5, 1)]


def test_missing_values_become_none_and_need_optional() -> None:
    df = pd.DataFrame({"a": [1.5, np.nan, 3.0], "s": ["x", None, "y"]})
    recs = _records(
        df,
        FieldSpec("a", Role.CONTINUOUS, optional=True),
        FieldSpec("s", Role.CATEGORICAL, optional=True),
    )
    assert recs == [(1.5, "x"), (None, None), (3.0, "y")]
    with pytest.raises(TableError, match="1 missing values but optional is False"):
        _records(df, FieldSpec("a", Role.CONTINUOUS))


def test_python_native_values() -> None:
    df = pd.DataFrame({"n": np.array([1, 2], dtype=np.int64), "x": [0.5, 1.5]})
    (a, b), _ = _records(
        df, FieldSpec("n", Role.COUNT), FieldSpec("x", Role.CONTINUOUS)
    )
    assert type(a) is int  # pylint: disable=unidiomatic-typecheck
    assert type(b) is float  # pylint: disable=unidiomatic-typecheck


def test_integer_families_and_range_checks() -> None:
    df = pd.DataFrame({"n": [1.0, 2.0, 3.0]})
    assert _records(df, FieldSpec("n", Role.COUNT, family="Geometric")) == [
        (1,),
        (2,),
        (3,),
    ]
    with pytest.raises(TableError, match="at least 1"):
        _records(
            pd.DataFrame({"n": [0, 1]}), FieldSpec("n", Role.COUNT, family="Geometric")
        )
    with pytest.raises(TableError, match="at least 0"):
        _records(pd.DataFrame({"n": [-1, 1]}), FieldSpec("n", Role.COUNT))
    with pytest.raises(TableError, match="not a whole number"):
        _records(pd.DataFrame({"n": [1.5, 2.0]}), FieldSpec("n", Role.COUNT))


def test_positive_families_reject_nonpositive() -> None:
    spec = FieldSpec("x", Role.POSITIVE_CONTINUOUS)
    with pytest.raises(TableError, match="above 0"):
        _records(pd.DataFrame({"x": [1.0, 0.0]}), spec)
    assert _records(pd.DataFrame({"x": [1.0, 2.0]}), spec) == [(1.0,), (2.0,)]


def test_binary_binomial_and_categorical() -> None:
    df = pd.DataFrame({"f": [True, False], "s": ["y", "n"], "z": [1.0, 0.0]})
    f = FieldSpec("f", Role.BINARY, family="Binomial")
    assert _records(df, f) == [(1,), (0,)]
    assert _records(df, FieldSpec("z", Role.BINARY)) == [(1,), (0,)]  # whole floats
    assert _records(df, FieldSpec("s", Role.BINARY)) == [("y",), ("n",)]
    with pytest.raises(TableError, match="Categorical family"):
        _records(df, FieldSpec("s", Role.BINARY, family="Binomial"))


def test_text_bag_and_sequence() -> None:
    df = pd.DataFrame({"t": ["The cat the DOG", "dog"]})
    bag = _records(df, FieldSpec("t", Role.TEXT_BAG))
    assert bag == [([("the", 2), ("cat", 1), ("dog", 1)],), ([("dog", 1)],)]
    seq = _records(df, FieldSpec("t", Role.TEXT_SEQUENCE))
    assert seq[0] == (["the", "cat", "the", "dog"],)
    keep = _records(
        df, FieldSpec("t", Role.TEXT_SEQUENCE, options={"lowercase": False})
    )
    assert keep[0] == (["The", "cat", "the", "DOG"],)
    delim = pd.DataFrame({"t": ["a-b a", "c"]})
    spec = FieldSpec("t", Role.TEXT_SEQUENCE, options={"delimiter": "-"})
    assert _records(delim, spec) == [(["a", "b a"],), (["c"],)]
    ints = pd.DataFrame({"t": ["3 4 3"]})
    imb = FieldSpec("t", Role.TEXT_BAG, family="IntegerMultinomial")
    assert _records(ints, imb) == [([(3, 2), (4, 1)],)]


def test_list_like_strings_become_lists() -> None:
    df = pd.DataFrame(
        {
            "d": ["a, b ,a", "c"],
            "lit": ["['x', 'y', 'x']", "['z']"],
            "py": [["p", "q"], ("r",)],
        }
    )
    seq = FieldSpec("d", Role.SEQUENCE, options={"delimiter": ","})
    assert _records(df, seq) == [(["a", "b", "a"],), (["c"],)]
    assert _records(df, FieldSpec("lit", Role.SEQUENCE)) == [
        (["x", "y", "x"],),
        (["z"],),
    ]
    sets = FieldSpec("lit", Role.SET)
    assert _records(df, sets) == [(["x", "y"],), (["z"],)]  # repeats dropped
    assert _records(df, FieldSpec("py", Role.SEQUENCE)) == [(["p", "q"],), (["r"],)]
    ints = pd.DataFrame({"s": ["1;2;2", "3"]})
    spec = FieldSpec("s", Role.SET, family="IntegerBernoulliSet",
                     options={"delimiter": ";", "num_vals": 4})  # fmt: skip
    assert _records(ints, spec) == [([1, 2],), ([3],)]


def test_bad_list_literal_and_bad_cell() -> None:
    with pytest.raises(TableError, match="row 0"):
        _records(pd.DataFrame({"s": ["[1, 2"]}), FieldSpec("s", Role.SEQUENCE))
    with pytest.raises(TableError, match="row 1"):
        _records(pd.DataFrame({"x": [1.0, "abc"]}), FieldSpec("x", Role.CONTINUOUS))


def test_datetime_parts() -> None:
    df = pd.DataFrame({"d": ["2020-01-06 13:00", "1970-01-02 00:00"]})  # Monday
    gauss = FieldSpec("d", Role.DATETIME)
    assert _records(df, gauss)[1] == (pytest.approx(1.0),)
    cat = FieldSpec("d", Role.DATETIME, family="IntegerCategorical")
    assert _records(df, cat) == [(0,), (4,)]  # dayofweek
    for part, want in [("hour", 13), ("month", 1), ("year", 2020),
                       ("day", 6), ("dayofyear", 6)]:  # fmt: skip
        spec = FieldSpec(
            "d", Role.DATETIME, family="Categorical", options={"part": part}
        )
        assert _records(df, spec)[0] == (want,)
    native = pd.DataFrame({"d": pd.to_datetime(pd.Series(["2020-01-06", None]))})
    opt = FieldSpec("d", Role.DATETIME, family="Categorical", optional=True)
    assert _records(native, opt) == [(0,), (None,)]
    with pytest.raises(TableError, match="unknown datetime part"):
        _records(df, FieldSpec("d", Role.DATETIME, options={"part": "week"}))
    with pytest.raises(TableError, match="use the Gaussian"):
        _records(df, FieldSpec("d", Role.DATETIME, family="Categorical",
                               options={"part": "timestamp"}))  # fmt: skip
    with pytest.raises(TableError, match="cannot parse datetimes"):
        _records(pd.DataFrame({"d": ["not a date"]}), gauss)


def test_to_records_schema_errors() -> None:
    table = load_table(pd.DataFrame({"a": [1]}))
    with pytest.raises(TableError, match="no modeled fields"):
        table.to_records(Schema([FieldSpec("a", Role.IGNORED)]))
    with pytest.raises(TableError, match=r"\['b'\] are not columns"):
        table.to_records(Schema([FieldSpec("b", Role.COUNT)]))
    assert table.to_records(Schema([FieldSpec("a", Role.COUNT)])) == [(1,)]


# --- list literal parsing --------------------------------------------------


def test_parse_literal_list() -> None:
    assert parse_literal_list("['a', 'b']") == ["a", "b"]
    assert parse_literal_list("[[1.5, 'p'], [2.5, 'q']]") == [(1.5, "p"), (2.5, "q")]
    assert parse_literal_list('["a", null]') == ["a", None]  # JSON fallback
    assert parse_literal_list("not a list") is None
    assert parse_literal_list("[1, 2") is None
    assert parse_literal_list("5") is None
    assert is_nested(parse_literal_list("[[1, 2]]") or []) and not is_nested([1, 2])
    assert parse_literal_list("__import__('os').getcwd()") is None  # never evaluated


# --- repo CSVs fit with their schema's estimator ---------------------------

CSVS = sorted(p for p in DATA.rglob("*.csv"))
FIT_ROWS = 500  # fit on a prefix to keep the suite fast; convert every row


def test_repo_has_csvs() -> None:
    assert len(CSVS) == 13  # 10 originals plus the three helpdesk files


@pytest.mark.parametrize("path", CSVS, ids=lambda p: str(p.relative_to(DATA)))
def test_repo_csv_records_fit_with_schema_estimator(path: Path) -> None:
    table = load_table(path)
    schema = apply_defaults(table.infer_schema())
    fields = modeled_fields(schema)
    if not fields:
        # Only nested [seconds, process] pairs: inference ignores them (reason given).
        assert all(f.options["reason"] for f in schema)
        with pytest.raises(TableError, match="no modeled fields"):
            table.to_records(schema)
        return
    records = table.to_records(schema)
    assert len(records) == len(table)
    assert all(
        len(r) == len(fields) for r in records
    )  # one slot per field, no expansion
    est = CompositeEstimator([build_estimator(f) for f in fields])
    rng = np.random.RandomState(1)
    _, model = best_of(
        records[:FIT_ROWS], None, est, 1, 3, 1.0, 1.0e-6, rng, verbose=False
    )
    enc = model.dist_to_encoder().seq_encode(records[:FIT_ROWS])
    assert np.isfinite(model.seq_log_density(enc)).all()


def test_no_one_hot_in_records() -> None:
    path = DATA / "malware" / "malware_conditional_train.csv"
    table = load_table(path)
    schema = apply_defaults(table.infer_schema())
    rec = table.to_records(schema)[0]
    assert len(rec) == len(modeled_fields(schema)) < len(table.columns) + 1
    assert not any(isinstance(v, (np.ndarray, list)) for v in rec)
    assert "protocol_type" in table.columns and isinstance(rec[4], str)
