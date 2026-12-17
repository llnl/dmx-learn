"""Tests for the tiered privacy filter and the alias map (#221)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from dmx.agent import (
    AliasMap,
    PrivacyFilter,
    Replacer,
    SessionStore,
    Tool,
    ToolError,
    ToolRegistry,
    ToolResult,
    default_registry,
)
from dmx.tabular import FieldSpec, Role, Schema, load_table

N = 60


@pytest.fixture(name="df")
def fixture_df() -> Any:
    rng = np.random.RandomState(1)
    return pd.DataFrame(
        {
            "patient": [f"Patient Zebra{i:03d}" for i in range(N)],
            "ssn": [f"900-11-{i:04d}" for i in range(N)],
            "dept": rng.choice(["cardiology", "oncology", "neurology"], N),
            "city": [f"Springfield{i % 30}" for i in range(N)],
            "salary": rng.normal(51234.5678, 9000.0, N),
            "age": rng.randint(20, 80, N),
        }
    )


@pytest.fixture(name="schema")
def fixture_schema() -> Any:
    return Schema(
        [
            FieldSpec("patient", Role.CATEGORICAL, sensitive=True),
            FieldSpec("ssn", Role.ID),
            FieldSpec("dept", Role.CATEGORICAL),
            FieldSpec("city", Role.CATEGORICAL),
            FieldSpec("salary", Role.CONTINUOUS, sensitive=True),
            FieldSpec("age", Role.COUNT),
        ]
    )


@pytest.fixture(name="store")
def fixture_store(tmp_path: Path, df: Any, schema: Any) -> Any:
    store = SessionStore(tmp_path / ".dmx")
    store.add_dataset(load_table(df), name="records")
    store.add_schema(schema)
    return store


def _echo_registry(store: Any, payload: Any) -> Any:
    """A registry whose one tool returns ``payload`` through the filter."""
    privacy = PrivacyFilter(store)
    reg = ToolRegistry(
        output_filter=privacy, observer=store.record_call, error_filter=privacy.text
    )
    reg.register(
        Tool(
            "echo",
            "Return a fixed payload.",
            {"type": "object"},
            lambda _a: ToolResult(data=payload),
        )
    )
    return reg, privacy


def _forbidden(df: Any) -> Any:
    """Values that must never appear: sensitive, ID, and high-cardinality."""
    return sorted(set(df["patient"]) | set(df["ssn"]) | set(df["city"]))


def _random_payload(rng: np.random.RandomState, df: Any, depth: int = 0) -> Any:
    """Random JSON-like structure that embeds raw values in many ways."""
    pool = _forbidden(df)
    kind = rng.randint(0, 6 if depth < 3 else 3)
    if kind == 0:
        return pool[rng.randint(len(pool))]
    if kind == 1:
        return f"top value is {pool[rng.randint(len(pool))]}, count 3"
    if kind == 2:
        return float(rng.randint(100))
    if kind == 3:
        return [_random_payload(rng, df, depth + 1) for _ in range(rng.randint(1, 4))]
    if kind == 4:
        return {
            pool[rng.randint(len(pool))]: _random_payload(rng, df, depth + 1)
            for _ in range(rng.randint(1, 4))
        }
    return {"label": _random_payload(rng, df, depth + 1), "n": int(rng.randint(9))}


@pytest.mark.parametrize("level", ["summaries", "aliased"])
def test_no_protected_value_in_any_output(store: Any, df: Any, level: str) -> None:
    """Property: raw values of sensitive, ID, and high-cardinality fields never
    appear in a tool result, a logged summary, or an error."""
    store.set_privacy(level)
    forbidden = _forbidden(df)
    rng = np.random.RandomState(7)
    for _ in range(200):
        payload = {"result": _random_payload(rng, df), "also": _random_payload(rng, df)}
        reg, _ = _echo_registry(store, payload)
        text = json.dumps(reg.call("echo").data)
        for value in forbidden:
            assert value not in text, (level, value, text)
    log_text = (store.root / "experiment_log.jsonl").read_text(encoding="utf-8")
    for value in forbidden:
        assert value not in log_text


@pytest.mark.parametrize("level", ["summaries", "aliased"])
def test_raw_row_keys_are_removed(store: Any, df: Any, level: str) -> None:
    store.set_privacy(level)
    rows = df.head(3).to_dict("records")
    reg, _ = _echo_registry(
        store, {"n": 3, "sample_rows": rows, "nested": {"Rows": rows}}
    )
    data = reg.call("echo").data
    assert "[redacted" in data["sample_rows"]
    assert "[redacted" in data["nested"]["Rows"]
    assert "Zebra" not in json.dumps(data)
    assert data["n"] == 3


def test_summaries_keeps_names_aggregates_and_small_categories(store: Any) -> None:
    payload = {
        "columns": ["patient", "dept", "salary"],
        "mean_salary": 51234.5678,
        "dept_counts": {"cardiology": 20, "oncology": 25, "neurology": 15},
        "n": 60,
    }
    reg, _ = _echo_registry(store, payload)
    data = reg.call("echo").data
    assert data["privacy"] == "summaries"
    assert data["columns"] == payload["columns"]
    assert data["mean_salary"] == payload["mean_salary"]
    assert data["dept_counts"] == payload["dept_counts"]
    assert data["n"] == 60


def test_redacted_dict_keys_stay_distinct(store: Any, df: Any) -> None:
    values = list(df["patient"][:3])
    reg, _ = _echo_registry(store, {"counts": {v: i for i, v in enumerate(values)}})
    counts = reg.call("echo").data["counts"]
    assert sorted(counts.values()) == [0, 1, 2]


def test_high_cardinality_values_are_protected_but_threshold_is_adjustable(
    store: Any,
) -> None:
    reg, _ = _echo_registry(store, {"v": "Springfield4"})
    assert reg.call("echo").data["v"] == "[redacted]"
    wide = PrivacyFilter(store, max_category_values=50)
    out = wide(
        Tool("t", "d", {"type": "object"}, lambda a: ToolResult()),
        ToolResult({"v": "Springfield4"}),
    )
    assert out.data["v"] == "Springfield4"
    with pytest.raises(ValueError):
        PrivacyFilter(store, max_category_values=0)


def test_aliased_tokens_for_names_and_categories(store: Any) -> None:
    store.set_privacy("aliased")
    payload = {
        "level_counts": {"cardiology": 20, "oncology": 25},
        "columns": ["dept", "age"],
        "note": "dept has 2 levels",
    }
    reg, privacy = _echo_registry(store, payload)
    data = reg.call("echo").data
    text = json.dumps(data)
    for real in ("cardiology", "oncology", "dept", "age"):
        assert real not in text
    assert data["privacy"] == "aliased"
    assert all(k.startswith("cat_") for k in data["level_counts"])
    assert all(c.startswith("col_") for c in data["columns"])
    # tokens are stable across calls
    assert reg.call("echo").data == data
    assert privacy.resolve(data["level_counts"]) == payload["level_counts"]


def test_alias_map_persists_and_never_reuses_tokens(store: Any, df: Any) -> None:
    store.set_privacy("aliased")
    reg, _ = _echo_registry(store, {"c": ["dept", "age"]})
    first = reg.call("echo").data["c"]
    assert (store.root / "aliases.json").exists()

    reopened = SessionStore(store.root)
    reg2, _ = _echo_registry(reopened, {"c": ["dept", "age"]})
    assert reg2.call("echo").data["c"] == first

    # a dataset with a new column gets a new token, old ones are unchanged
    df2 = df.assign(extra=1.0)
    reopened.add_dataset(load_table(df2), name="more")
    reg3, privacy3 = _echo_registry(reopened, {"c": ["dept", "age", "extra"]})
    out = reg3.call("echo").data["c"]
    assert out[:2] == first
    assert out[2] not in first and out[2].startswith("col_")
    assert privacy3.aliases.reverse()[out[2]] == "extra"


def test_alias_map_round_trips_in_exported_reports(store: Any) -> None:
    store.set_privacy("aliased")
    report = {
        "title": "Fit of dept and age",
        "fields": {"dept": {"levels": ["cardiology", "oncology", "neurology"]}},
        "notes": ["dept=oncology is the largest group"],
    }
    reg, privacy = _echo_registry(store, report)
    shared = reg.call("echo").data
    assert "oncology" not in json.dumps(shared)
    resolved = privacy.resolve(shared)
    resolved.pop("privacy")
    assert resolved == report


def test_alias_map_unit_round_trip(tmp_path: Path) -> None:
    amap = AliasMap(tmp_path / "a.json")
    amap.add_columns(["income", "age"])
    amap.add_values(["red", "green"])
    amap.save()
    obj = {"income": ["red", "x green y"], "k": {"age": 1}}
    aliased = amap.alias(obj)
    assert "income" not in json.dumps(aliased)
    assert AliasMap(tmp_path / "a.json").resolve(aliased) == {
        "income": ["red", "x green y"],
        "k": {"age": 1},
    }
    assert amap.resolve({"t": "col_999"}) == {"t": "col_999"}


def test_full_passes_everything_with_stamp(store: Any, df: Any) -> None:
    store.set_privacy("full")
    payload = {"sample_rows": df.head(2).to_dict("records"), "who": df["patient"][0]}
    reg, _ = _echo_registry(store, payload)
    data = reg.call("echo").data
    assert data["privacy"] == "full"
    assert data["who"] == df["patient"][0]
    assert data["sample_rows"] == payload["sample_rows"]


def test_level_change_takes_effect_immediately(store: Any, df: Any) -> None:
    reg, _ = _echo_registry(store, {"who": df["patient"][0], "c": "dept"})
    assert reg.call("echo").data["who"] == "[redacted]"
    store.set_privacy("full")
    assert reg.call("echo").data["who"] == df["patient"][0]
    store.set_privacy("aliased")
    data = reg.call("echo").data
    assert data["who"] == "[redacted]" and data["c"].startswith("col_")


def test_errors_are_filtered(store: Any, df: Any) -> None:
    privacy = PrivacyFilter(store)
    reg = ToolRegistry(output_filter=privacy, error_filter=privacy.text)

    def boom(_a: Any) -> ToolResult:
        raise KeyError(df["patient"][0])

    reg.register(Tool("boom", "d", {"type": "object"}, boom))
    with pytest.raises(ToolError) as info:
        reg.call("boom")
    assert "Zebra" not in str(info.value)
    assert "KeyError" in str(info.value)


def test_new_dataset_is_picked_up(store: Any) -> None:
    reg, _ = _echo_registry(store, {"v": "Quincy Hightower"})
    assert reg.call("echo").data["v"] == "Quincy Hightower"
    other = pd.DataFrame({"boss": ["Quincy Hightower"] * 3 + ["B Other"] * 3})
    store.add_dataset(load_table(other))
    store.add_schema(Schema([FieldSpec("boss", Role.CATEGORICAL, sensitive=True)]))
    assert reg.call("echo").data["v"] == "[redacted]"


def test_default_registry_wires_the_filter(store: Any, df: Any) -> None:
    privacy = PrivacyFilter(store)
    reg = default_registry(observer=store.record_call, privacy=privacy)
    reg.register(
        Tool(
            "who",
            "d",
            {"type": "object"},
            lambda _a: ToolResult(data={"who": df["patient"][0]}),
        )
    )
    assert reg.call("who").data == {"who": "[redacted]", "privacy": "summaries"}
    assert reg.call("ping").data == {"ok": True}
    with pytest.raises(ToolError):
        reg.call("nope")


def _short_replacer() -> Replacer:
    mapping = {"x": "col_1", "id": "col_2", "cat": "cat_1", "long_name": "col_3"}
    return Replacer(mapping, ["x", "id"])


def test_short_column_names_are_replaced_inside_strings() -> None:
    """TD-51: a one- or two-letter column no longer survives inside text."""
    rep = _short_replacer()
    assert rep.text("Composite(fields=[x, id, long_name])") == (
        "Composite(fields=[col_1, col_2, col_3])"
    )
    assert rep.text("| x | id | 0.5 |") == "| col_1 | col_2 | 0.5 |"
    assert rep.text("drop field=x.") == "drop field=col_1."
    assert rep.apply({"a": ["x then id"], "x": 1}) == {
        "a": ["col_1 then col_2"],
        "col_1": 1,
    }


def test_short_names_are_not_replaced_inside_words_paths_or_parameters() -> None:
    rep = _short_replacer()
    for kept in (
        "max_x",
        "x1",
        "0.5x",
        "ids",
        "k=3, x=4",
        "/tmp/x.png",
        "C:\\x\\y",
        "model.x",
        "col_1",
    ):
        assert rep.text(kept) == kept, kept


def test_short_names_need_opting_in_and_a_letter() -> None:
    mapping = {"x": "col_1", "1": "col_2"}
    assert Replacer(mapping).text("fields=[x]") == "fields=[x]"
    assert Replacer(mapping, ["x", "1"]).text("1 and x 1.5") == "1 and col_1 1.5"
    assert Replacer(mapping, ["x", "1"]).text("1") == "col_2"


def test_alias_map_replaces_short_columns_inside_strings() -> None:
    amap = AliasMap()
    amap.add_columns(["x", "id", "longer"])
    assert amap.short_columns() == ["x", "id"]
    out = amap.alias({"structure": "Composite(fields=[x, id, longer])"})
    assert out == {"structure": "Composite(fields=[col_1, col_2, col_3])"}
    assert amap.resolve(out) == {"structure": "Composite(fields=[x, id, longer])"}


def test_filter_aliases_short_columns_in_text(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / ".dmx", privacy="aliased")
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "id": [1, 2, 3], "longer": [4, 5, 6]})
    store.add_dataset(load_table(df), name="t")
    flt = PrivacyFilter(store)
    toks = flt.aliases.columns
    text = flt.text("Mixture(k=3, Composite(fields=[x, id, longer]))")
    assert text == (
        f"Mixture(k=3, Composite(fields=[{toks['x']}, {toks['id']}, {toks['longer']}]))"
    )
    level = SessionStore(tmp_path / ".dmx2", privacy="summaries")
    level.add_dataset(load_table(df), name="t")
    assert PrivacyFilter(level).text("fields=[x, id]") == "fields=[x, id]"
