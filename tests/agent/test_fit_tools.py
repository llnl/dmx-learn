"""Tests for the agent fit tools (#223), on datasets from ``data/``."""

import json
import warnings
from pathlib import Path
from typing import Any, Optional

import pytest

from dmx.agent import PrivacyFilter, SessionStore, ToolError, default_registry

ROOT = Path(__file__).resolve().parents[2]
SEARCH = ROOT / "data" / "search_depth" / "search_depth_test_data.csv"
MALWARE = ROOT / "data" / "malware" / "malware_conditional_train.csv"

FAST = {"restarts": 2, "max_its": 25}


@pytest.fixture(autouse=True)
def _quiet_numpy() -> Any:
    # the Bayesian code warns on rows with zero density; not what is tested
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _session(tmp_path: Path, privacy: Optional[str] = None) -> Any:
    store = SessionStore(tmp_path / ".dmx", privacy=privacy)
    reg = default_registry(
        observer=store.record_call,
        privacy=PrivacyFilter(store),
        store=store,
        data_roots=[ROOT],
    )
    return store, reg


def _prepared(reg: Any, path: Path, ignore: Any) -> Any:
    """Load a file, propose a schema, and ignore ``ignore`` fields."""
    ds = reg.call("load_table", {"path": str(path)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    edits = [{"field": f, "ignore": True} for f in ignore]
    sch = reg.call("update_schema", {"schema_id": sch, "edits": edits}).data
    return ds, sch["schema_id"]


@pytest.fixture(name="search")
def fixture_search(tmp_path: Path) -> Any:
    store, reg = _session(tmp_path)
    ds, sch = _prepared(reg, SEARCH, ["user_id", "process_id"])
    return store, reg, ds, sch


def test_tools_are_registered(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    assert {"fit_model", "auto_model", "compare_models"} <= {
        t.name for t in reg.tools()
    }


@pytest.mark.parametrize(
    "args", [{"structure": "composite"}, {"structure": "mixture", "k": 2}]
)
def test_fit_model_registers_scores_and_seed(search: Any, args: Any) -> None:
    store, reg, ds, sch = search
    out = reg.call(
        "fit_model", {"dataset_id": ds, "schema_id": sch, "seed": 11, **FAST, **args}
    ).data
    json.dumps(out, allow_nan=False)
    assert out["seed"] == 11 and out["privacy"] == "summaries"
    assert out["warnings"] == []
    entry = store.model_entry(out["model_id"])
    assert entry.seed == 11 and entry.structure == args["structure"]
    assert entry.dataset_id == ds and entry.schema_id == sch
    scores = entry.scores
    assert scores["k"] == args.get("k", 1)
    assert scores["n_train"] + scores["n_val"] == 200
    for key in ("heldout_ll_per_obs", "bic", "aic", "train_ll"):
        assert isinstance(scores[key], float)
    assert (scores["icl"] is None) == (args["structure"] == "composite")
    assert out["progress"]["n_iterations"] > 0
    assert len(out["progress"]["trials"]) == FAST["restarts"]
    assert store.load_model(entry.id) is not None


def test_fit_model_dpm_reports_effective_components(search: Any) -> None:
    store, reg, ds, sch = search
    out = reg.call(
        "fit_model",
        {
            "dataset_id": ds,
            "schema_id": sch,
            "structure": "dpm",
            "k": 4,
            "seed": 3,
            **FAST,
        },
    ).data
    scores = store.model_entry(out["model_id"]).scores
    assert 1 <= scores["k"] <= 4
    assert len(out["progress"]["trials"]) == FAST["restarts"]
    assert scores["heldout_ll_per_obs"] is not None


def test_omitted_seed_is_drawn_reported_and_repeatable(search: Any) -> None:
    _, reg, ds, sch = search
    base = {"dataset_id": ds, "schema_id": sch, "structure": "mixture", "k": 2, **FAST}
    first = reg.call("fit_model", base).data
    again = reg.call("fit_model", {**base, "seed": first["seed"]}).data
    assert again["seed"] == first["seed"]
    assert again["scores"] == first["scores"]


def test_compare_is_deterministic_for_fixed_seeds(search: Any) -> None:
    _, reg, ds, sch = search
    ids = []
    for _ in range(2):
        for args in ({"structure": "composite"}, {"structure": "mixture", "k": 2}):
            out = reg.call(
                "fit_model",
                {"dataset_id": ds, "schema_id": sch, "seed": 5, **FAST, **args},
            ).data
            ids.append(out["model_id"])
    first, second = ids[:2], ids[2:]
    board = reg.call("compare_models", {"model_ids": first + second}).data
    assert board["comparable"] and board["warnings"] == []
    assert board["sorted_by"] == "heldout_ll_per_obs"
    rows = {r["model_id"]: r for r in board["leaderboard"]}
    for a, b in zip(first, second):
        assert rows[a]["heldout_ll_per_obs"] == rows[b]["heldout_ll_per_obs"]
        assert rows[a]["bic"] == rows[b]["bic"]
    lls = [r["heldout_ll_per_obs"] for r in board["leaderboard"]]
    assert lls == sorted(lls, reverse=True)
    assert [r["rank"] for r in board["leaderboard"]] == [1, 2, 3, 4]
    # a repeated call returns the same board, and sorting by BIC reverses roles
    assert reg.call("compare_models", {"model_ids": first + second}).data == board
    by_bic = reg.call("compare_models", {"model_ids": first, "sort_by": "bic"}).data
    bics = [r["bic"] for r in by_bic["leaderboard"]]
    assert bics == sorted(bics)
    assert by_bic["leaderboard"][0]["k"] in (1, 2)


def test_compare_flags_models_that_are_not_comparable(search: Any) -> None:
    _, reg, ds, sch = search
    a = reg.call("fit_model", {"dataset_id": ds, "schema_id": sch, "seed": 1, **FAST})
    b = reg.call(
        "fit_model",
        {"dataset_id": ds, "schema_id": sch, "seed": 1, "split_seed": 2, **FAST},
    )
    board = reg.call(
        "compare_models", {"model_ids": [a.data["model_id"], b.data["model_id"]]}
    ).data
    assert not board["comparable"]
    assert any("validation split" in w for w in board["warnings"])
    with pytest.raises(ToolError):
        reg.call("compare_models", {"model_ids": ["m_9999"]})
    with pytest.raises(ToolError, match="sort_by"):
        reg.call("compare_models", {"model_ids": [a.data["model_id"]], "sort_by": "x"})


def test_unseen_categories_stop_a_validated_fit_with_advice(tmp_path: Path) -> None:
    store, reg = _session(tmp_path)
    ds = reg.call("load_table", {"path": str(SEARCH)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    with pytest.raises(ToolError, match="validation_fraction"):
        reg.call("fit_model", {"dataset_id": ds, "schema_id": sch, "seed": 1, **FAST})
    assert store.list_models() == []
    # without validation the fit goes through
    out = reg.call(
        "fit_model",
        {
            "dataset_id": ds,
            "schema_id": sch,
            "seed": 1,
            "validation_fraction": 0,
            **FAST,
        },
    ).data
    assert out["scores"]["heldout_ll"] is None and out["scores"]["n_val"] == 0
    json.dumps(out, allow_nan=False)


def test_non_finite_heldout_is_reported_not_stored_as_nan(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    ds = reg.call("load_table", {"path": str(SEARCH)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    out = reg.call(
        "fit_model",
        {
            "dataset_id": ds,
            "schema_id": sch,
            "structure": "dpm",
            "k": 3,
            "seed": 1,
            **FAST,
        },
    ).data
    json.dumps(out, allow_nan=False)
    assert out["scores"]["heldout_ll"] is None
    assert "user_id" in out["warnings"][0] or "process_id" in out["warnings"][0]


def test_auto_model_infers_schema_and_registers(tmp_path: Path) -> None:
    store, reg = _session(tmp_path)
    ds = reg.call("load_table", {"path": str(MALWARE)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    sch = reg.call(
        "update_schema",
        {"schema_id": sch, "edits": [{"field": "user_id", "ignore": True}]},
    ).data["schema_id"]
    out = reg.call(
        "auto_model",
        {
            "dataset_id": ds,
            "schema_id": sch,
            "seed": 2,
            "max_components": 4,
            "max_its": 20,
        },
    ).data
    json.dumps(out, allow_nan=False)
    entry = store.model_entry(out["model_id"])
    assert entry.structure == "auto_dpm" and entry.seed == 2
    assert 1 <= entry.scores["k"] <= 4 and entry.scores["bic"] is not None
    assert out["progress"]["n_iterations"] > 0
    again = reg.call(
        "auto_model",
        {
            "dataset_id": ds,
            "schema_id": sch,
            "seed": 2,
            "max_components": 4,
            "max_its": 20,
        },
    ).data
    assert again["scores"] == out["scores"]


def test_auto_model_without_schema_id_stores_an_inferred_schema(tmp_path: Path) -> None:
    store, reg = _session(tmp_path)
    ds = reg.call("load_table", {"path": str(SEARCH)}).data["dataset_id"]
    assert store.list_schemas() == []
    out = reg.call(
        "auto_model",
        {
            "dataset_id": ds,
            "seed": 1,
            "validation_fraction": 0,
            "max_components": 3,
            "max_its": 15,
        },
    ).data
    assert store.list_schemas() == [out["schema_id"]]


def test_fit_tools_are_quiet_and_do_not_leak_model_text(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    _, reg = _session(tmp_path)
    ds, sch = _prepared(reg, MALWARE, ["user_id"])
    out = reg.call(
        "fit_model",
        {
            "dataset_id": ds,
            "schema_id": sch,
            "structure": "mixture",
            "k": 2,
            "seed": 4,
            **FAST,
        },
    ).data
    captured = capfd.readouterr()
    assert captured.out == ""
    text = json.dumps(out)
    assert "TCP" not in text and "Firefox" not in text
    assert "Distribution" not in text  # no model repr


def test_parent_lineage_and_notes(search: Any) -> None:
    store, reg, ds, sch = search
    base = {"dataset_id": ds, "schema_id": sch, "seed": 1, **FAST}
    first = reg.call("fit_model", base).data
    second = reg.call(
        "fit_model",
        {
            **base,
            "structure": "mixture",
            "k": 2,
            "parent_id": first["model_id"],
            "notes": "try two classes",
        },
    ).data
    assert [m.id for m in store.lineage(second["model_id"])] == [
        first["model_id"],
        second["model_id"],
    ]
    assert store.model_entry(second["model_id"]).notes == "try two classes"


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"structure": "forest"}, "Unknown structure"),
        ({"structure": "mixture"}, "k"),
        ({"structure": "composite", "k": 2}, "k"),
        ({"validation_fraction": 0.7}, "validation_fraction"),
        ({"seed": -1}, "seed"),
    ],
)
def test_bad_arguments_are_tool_errors(search: Any, extra: Any, match: str) -> None:
    store, reg, ds, sch = search
    with pytest.raises(ToolError, match=match):
        reg.call("fit_model", {"dataset_id": ds, "schema_id": sch, **FAST, **extra})
    assert store.list_models() == []


def test_unknown_ids_are_tool_errors(search: Any) -> None:
    _, reg, ds, sch = search
    with pytest.raises(ToolError, match="Unknown dataset"):
        reg.call("fit_model", {"dataset_id": "ds_999", "schema_id": sch})
    with pytest.raises(ToolError, match="Unknown schema"):
        reg.call("fit_model", {"dataset_id": ds, "schema_id": "sch_nope"})


def test_aliased_level_hides_field_names_in_fit_errors_and_warnings(
    tmp_path: Path,
) -> None:
    _, reg = _session(tmp_path, privacy="aliased")
    ds = reg.call("load_table", {"path": str(SEARCH)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    with pytest.raises(ToolError) as info:
        reg.call("fit_model", {"dataset_id": ds, "schema_id": sch, "seed": 1, **FAST})
    assert "user_id" not in str(info.value) and "col_" in str(info.value)
    out = reg.call(
        "fit_model",
        {
            "dataset_id": ds,
            "schema_id": sch,
            "structure": "dpm",
            "k": 3,
            "seed": 1,
            **FAST,
        },
    ).data
    assert out["privacy"] == "aliased"
    assert "user_id" not in json.dumps(out) and "process_id" not in json.dumps(out)
