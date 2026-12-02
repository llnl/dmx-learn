"""Tests for the agent data tools (#222), on datasets from ``data/``."""

import json
from pathlib import Path
from typing import Any, Optional

import pytest

from dmx.agent import PrivacyFilter, SessionStore, ToolError, default_registry
from dmx.tabular import Role

ROOT = Path(__file__).resolve().parents[2]
SEARCH = ROOT / "data" / "search_depth" / "search_depth_test_data.csv"
MALWARE = ROOT / "data" / "malware" / "malware_conditional_train.csv"
SEQUENCES = ROOT / "data" / "process_sequences" / "process_sequence_train.csv"


def _session(tmp_path: Path, privacy: Optional[str] = None) -> Any:
    store = SessionStore(tmp_path / ".dmx", privacy=privacy)
    reg = default_registry(
        observer=store.record_call,
        privacy=PrivacyFilter(store),
        store=store,
        data_roots=[ROOT],
    )
    return store, reg


def _col(profile: Any, name: str) -> Any:
    return next(c for c in profile["columns"] if c["name"] == name)


def _field(schema: Any, name: str) -> Any:
    return next(f for f in schema["fields"] if f["name"] == name)


def test_tools_are_registered_and_json_ready(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    names = {t.name for t in reg.tools()}
    assert {"load_table", "profile_table", "propose_schema", "update_schema"} <= names
    data = reg.call("load_table", {"path": str(SEARCH)}).data
    json.dumps(data)
    assert data["dataset_id"] == "ds_001" and data["n_rows"] > 0
    assert data["columns"] == ["user_id", "failed_logins", "session_time", "process_id"]


def test_search_depth_end_to_end_and_edits_persist(tmp_path: Path) -> None:
    store, reg = _session(tmp_path)
    ds = reg.call("load_table", {"path": str(SEARCH), "name": "search"}).data
    proposed = reg.call("propose_schema", {"dataset_id": ds["dataset_id"]}).data
    json.dumps(proposed)
    assert _field(proposed, "user_id")["role"] in ("id", "categorical")
    assert _field(proposed, "session_time")["role"] in (
        "continuous",
        "positive_continuous",
    )
    assert _field(proposed, "process_id")["reason"]
    assert _field(proposed, "failed_logins")["candidates"]

    updated = reg.call(
        "update_schema",
        {
            "schema_id": proposed["schema_id"],
            "edits": [
                {"field": "process_id", "sensitive": True},
                {"field": "failed_logins", "role": "categorical"},
                {"field": "session_time", "family": "Gaussian"},
            ],
        },
    ).data
    assert updated["schema_id"] != proposed["schema_id"]
    assert updated["parent_schema_id"] == proposed["schema_id"]
    assert len(updated["changes"]) == 3

    # persisted: a new server process sees the edited schema
    reopened = SessionStore(store.root)
    assert set(reopened.list_schemas()) >= {
        proposed["schema_id"],
        updated["schema_id"],
    }
    schema = reopened.load_schema(updated["schema_id"])
    assert schema["process_id"].sensitive
    assert schema["failed_logins"].role is Role.CATEGORICAL
    assert schema["session_time"].family == "Gaussian"


def test_profile_reports_counts_and_hides_protected_values(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    ds = reg.call("load_table", {"path": str(SEARCH)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    profile = reg.call("profile_table", {"dataset_id": ds, "schema_id": sch}).data
    assert profile["privacy"] == "summaries"
    ids = _col(profile, "user_id")
    assert ids["n_missing"] == 0 and ids["n_unique"] > 20
    assert "top_values" not in ids and "values_omitted" in ids
    assert "user_87" not in json.dumps(profile)
    times = _col(profile, "session_time")
    assert (
        times["kind"] == "numeric" and times["min"] <= times["median"] <= times["max"]
    )

    flagged = reg.call(
        "update_schema",
        {"schema_id": sch, "edits": [{"field": "session_time", "sensitive": True}]},
    ).data["schema_id"]
    profile = reg.call("profile_table", {"dataset_id": ds, "schema_id": flagged}).data
    times = _col(profile, "session_time")
    assert "max" not in times and "mean" in times and "extremes_omitted" in times


def test_malware_profile_missingness_and_categories(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    ds = reg.call("load_table", {"path": str(MALWARE)}).data["dataset_id"]
    profile = reg.call("profile_table", {"dataset_id": ds}).data
    attack = _col(profile, "attack_detected")
    assert attack["n_missing"] > 0 and 0 < attack["missing_rate"] <= 1
    proto = _col(profile, "protocol_type")
    assert {v["value"] for v in proto["top_values"]} >= {"TCP", "UDP"}
    assert (
        sum(v["count"] for v in proto["top_values"])
        == profile["n_rows"] - proto["n_missing"]
    )


def test_sequence_lengths_after_editing_a_role(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    ds = reg.call("load_table", {"path": str(SEQUENCES)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data
    field = _field(sch, "process_sequence")
    assert field["role"] == "ignored" and "nested" in field["reason"]
    edited = reg.call(
        "update_schema",
        {
            "schema_id": sch["schema_id"],
            "edits": [{"field": "process_sequence", "role": "sequence"}],
        },
    ).data
    profile = reg.call(
        "profile_table", {"dataset_id": ds, "schema_id": edited["schema_id"]}
    ).data
    length = _col(profile, "process_sequence")["length"]
    assert 0 < length["min"] <= length["mean"] <= length["max"]


def test_load_table_is_confined_to_data_roots(tmp_path: Path) -> None:
    outside = tmp_path / "secret.csv"
    outside.write_text("a,b\n1,2\n")
    store = SessionStore(tmp_path / ".dmx")
    reg = default_registry(store=store, data_roots=[ROOT / "data"])
    with pytest.raises(ToolError, match="outside the allowed data roots"):
        reg.call("load_table", {"path": str(outside)})
    with pytest.raises(ToolError, match="outside the allowed data roots"):
        reg.call("load_table", {"path": str(ROOT / "data" / ".." / "pyproject.toml")})
    with pytest.raises(ToolError, match="No such file"):
        reg.call("load_table", {"path": str(ROOT / "data" / "missing.csv")})
    assert store.list_datasets() == []


def test_update_schema_is_all_or_nothing(tmp_path: Path) -> None:
    store, reg = _session(tmp_path)
    ds = reg.call("load_table", {"path": str(SEARCH)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    before = store.list_schemas()
    bad_edits = [
        [{"field": "process_id", "sensitive": True}, {"field": "nope", "drop": True}],
        [{"field": "session_time", "family": "NotAFamily"}],
        [{"field": "session_time"}],
    ]
    for edits in bad_edits:
        with pytest.raises(ToolError):
            reg.call("update_schema", {"schema_id": sch, "edits": edits})
    assert store.list_schemas() == before
    with pytest.raises(ToolError, match="Unknown schema"):
        reg.call("update_schema", {"schema_id": "sch_x", "edits": [{"field": "a"}]})


def test_drop_ignore_and_clear_family(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    ds = reg.call("load_table", {"path": str(SEARCH)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    out = reg.call(
        "update_schema",
        {
            "schema_id": sch,
            "edits": [
                {"field": "session_time", "family": "Gaussian"},
                {"field": "session_time", "family": None},
                {"field": "process_id", "ignore": True},
                {"field": "user_id", "drop": True},
            ],
        },
    ).data
    names = [f["name"] for f in out["fields"]]
    assert "user_id" not in names
    assert _field(out, "process_id")["role"] == "ignored"
    assert _field(out, "session_time")["family"] is None


def test_summaries_never_expose_id_values(tmp_path: Path) -> None:
    store, reg = _session(tmp_path, privacy="summaries")
    df = reg.call("load_table", {"path": str(SEARCH)}).data
    ds = df["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    table = store.load_dataset(ds)
    ids = set(table.column("user_id"))
    outputs = [
        reg.call("profile_table", {"dataset_id": ds, "schema_id": sch}).data,
        reg.call("profile_table", {"dataset_id": ds}).data,
        reg.call("propose_schema", {"dataset_id": ds}).data,
    ]
    text = json.dumps(outputs)
    assert not any(v in text for v in ids)


def test_aliased_names_round_trip_through_arguments(tmp_path: Path) -> None:
    store, reg = _session(tmp_path, privacy="aliased")
    loaded = reg.call("load_table", {"path": str(SEARCH)}).data
    assert loaded["privacy"] == "aliased"
    assert all(c.startswith("col_") for c in loaded["columns"])
    ds = loaded["dataset_id"]
    proposed = reg.call("propose_schema", {"dataset_id": ds}).data
    assert "failed_logins" not in json.dumps(proposed)
    # token for process_id, as the client would read it
    token = dict(PrivacyFilter(store).aliases.columns)["process_id"]
    assert token in {f["name"] for f in proposed["fields"]}

    updated = reg.call(
        "update_schema",
        {
            "schema_id": proposed["schema_id"],
            "edits": [{"field": token, "sensitive": True}],
        },
    ).data
    assert "process_id" not in json.dumps(updated)
    assert any(token in change for change in updated["changes"])
    # the stored schema has the real name
    assert store.load_schema(updated["schema_id"])["process_id"].sensitive
    profile = reg.call("profile_table", {"dataset_id": ds}).data
    assert "failed_logins" not in json.dumps(profile)
    # log keeps what the client sent (tokens), not real names
    log = (store.root / "experiment_log.jsonl").read_text(encoding="utf-8")
    assert "process_id" not in log
