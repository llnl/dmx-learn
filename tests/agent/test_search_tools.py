"""Tests for the agent search tools (#236)."""

import json
import re
import warnings
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import pandas as pd
import pytest

from dmx.agent import PrivacyFilter, SessionStore, ToolError, default_registry
from dmx.search import MOVE_KINDS
from tests.agent_bench.generators import make_case

SEARCH = {"max_fits": 12, "seed": 1}
FIT = {"restarts": 1, "max_its": 15, "seed": 1}
NEW_TOOLS = (
    "run_structure_search",
    "diagnose_model",
    "propose_moves",
    "residual_dependence",
)


@pytest.fixture(autouse=True)
def _quiet_numpy() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _session(tmp_path: Path, privacy: Optional[str] = None) -> Tuple[Any, Any]:
    store = SessionStore(tmp_path / ".dmx", privacy=privacy)
    reg = default_registry(
        observer=store.record_call,
        privacy=PrivacyFilter(store),
        store=store,
        data_roots=[tmp_path],
    )
    return store, reg


def _data(
    reg: Any, tmp_path: Path, name: str = "redundant_field", prefix: str = ""
) -> Tuple[str, str]:
    case = make_case(name, seed=0)
    path = tmp_path / f"{name}.csv"
    columns = [prefix + f for f in case.field_names]
    pd.DataFrame(case.train, columns=columns).to_csv(path, index=False)
    ds = reg.call("load_table", {"path": str(path)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    return ds, sch


def _mixture(reg: Any, ds: str, sch: str) -> str:
    args = {"dataset_id": ds, "schema_id": sch, "structure": "mixture", "k": 3, **FIT}
    return str(reg.call("fit_model", args).data["model_id"])


def test_the_four_tools_are_registered_with_closed_schemas(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    tools = {t.name: t for t in reg.tools()}
    assert len(tools) == 17
    for name in NEW_TOOLS:
        assert tools[name].returns_data
        assert tools[name].input_schema["additionalProperties"] is False
    assert tools["run_structure_search"].input_schema["required"] == [
        "dataset_id",
        "schema_id",
    ]
    assert tools["run_structure_search"].input_schema["properties"]["forbid"]["items"][
        "enum"
    ] == list(MOVE_KINDS)


def test_a_search_runs_and_registers_report_schema_and_model(tmp_path: Path) -> None:
    """Acceptance: run a search end to end and read the report."""
    store, reg = _session(tmp_path)
    ds, sch = _data(reg, tmp_path)
    out = reg.call(
        "run_structure_search", {"dataset_id": ds, "schema_id": sch, **SEARCH}
    )
    data = out.data
    assert data["seed"] == 1 and data["privacy"] == "summaries"
    assert data["fits"] <= SEARCH["max_fits"]
    # the report is registered, and the tool returns it in both forms
    assert store.list_reports() == [data["report_id"]]
    assert store.report_markdown(data["report_id"]) == data["markdown"]
    report = data["report"]
    assert report["best_id"] == data["best_id"] and report["leaderboard"]
    assert any(row["selected"] for row in report["leaderboard"])
    assert "## Leaderboard" in data["markdown"] and "## Lineage" in data["markdown"]
    # the winning schema and model are registered and usable
    entry = store.model_entry(data["model_id"])
    assert (
        entry.schema_id
        == data["schema_id"]
        == store.add_schema(store.load_schema(data["schema_id"]))
    )
    assert entry.fit_config["tool"] == "run_structure_search"
    assert entry.fit_config["report_id"] == data["report_id"]
    assert data["scores"]["k"] >= 2
    ranked = reg.call("compare_models", {"model_ids": [data["model_id"]]}).data
    assert ranked["leaderboard"][0]["model_id"] == data["model_id"]
    assert json.dumps(data)  # JSON-ready, no NaN objects


def test_the_search_finds_the_planted_irrelevant_field(tmp_path: Path) -> None:
    """The planted case has one field that does not depend on the component."""
    _, reg = _session(tmp_path)
    ds, sch = _data(reg, tmp_path)
    data = reg.call(
        "run_structure_search", {"dataset_id": ds, "schema_id": sch, **SEARCH}
    ).data
    assert "Blocks" in data["structure"] and "noise" in data["structure"]
    kinds = {n["move"] for n in _lineage(data["report"]["lineage"])}
    assert "drop_field" in kinds


def _lineage(nodes: Any) -> Iterator[Dict[str, Any]]:
    for node in nodes:
        yield node
        yield from _lineage(node["children"])


def test_the_same_seed_gives_the_same_search(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    ds, sch = _data(reg, tmp_path)
    args = {"dataset_id": ds, "schema_id": sch, **SEARCH}
    first = reg.call("run_structure_search", args).data
    second = reg.call("run_structure_search", args).data
    for key in ("structure", "seed", "best_id", "fits", "markdown"):
        assert first[key] == second[key]
    assert first["report"]["leaderboard"] == second["report"]["leaderboard"]
    assert first["model_id"] != second["model_id"]


def test_an_omitted_seed_is_drawn_and_reported(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    ds, sch = _data(reg, tmp_path)
    args = {"dataset_id": ds, "schema_id": sch, "max_fits": 4}
    seed = reg.call("run_structure_search", args).data["seed"]
    assert isinstance(seed, int)
    again = reg.call("run_structure_search", {**args, "seed": seed}).data
    assert again["seed"] == seed


def test_steering_is_obeyed(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    ds, sch = _data(reg, tmp_path)
    data = reg.call(
        "run_structure_search",
        {
            "dataset_id": ds,
            "schema_id": sch,
            "seed": 1,
            "max_fits": 5,
            "forbid": ["drop_field", "split_blocks"],
            "k_min": 2,
            "k_max": 4,
            "fixed_families": {"x": "Gaussian"},
        },
    ).data
    steering = data["report"]["steering"]
    assert data["fits"] <= 5 and data["stopped_by"] in ("max_fits", "converged")
    assert steering["forbid"] == ["drop_field", "split_blocks"]
    assert steering["k_range"] == [2, 4]
    assert "drop_field" not in {n["move"] for n in _lineage(data["report"]["lineage"])}
    assert "Blocks" not in data["structure"]


def test_diagnose_model_reports_fields_and_components(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    ds, sch = _data(reg, tmp_path)
    model = _mixture(reg, ds, sch)
    out = reg.call("diagnose_model", {"model_id": model, "seed": 3}).data
    assert out["seed"] == 3 and out["privacy"] == "summaries"
    assert [f["field"] for f in out["fields"]["fields"]] == ["x", "cat", "noise"]
    assert "fold_lls" not in json.dumps(out)
    comps = out["components"]
    assert comps["k"] == 3 and "noise" in comps["irrelevant"]  # planted
    assert set(comps) >= {"empty", "duplicates", "entropy", "relevance", "flagged"}
    assert reg.call("diagnose_model", {"model_id": model, "seed": 3}).data == out


def test_diagnose_a_composite_has_no_components(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    ds, sch = _data(reg, tmp_path)
    args = {"dataset_id": ds, "schema_id": sch, "structure": "composite", **FIT}
    model = reg.call("fit_model", args).data["model_id"]
    out = reg.call("diagnose_model", {"model_id": model, "seed": 1}).data
    assert out["components"] is None and out["fields"]["fields"]


def test_propose_moves_lists_moves_with_their_trigger_and_applies_none(
    tmp_path: Path,
) -> None:
    store, reg = _session(tmp_path)
    ds, sch = _data(reg, tmp_path)
    model = _mixture(reg, ds, sch)
    out = reg.call("propose_moves", {"model_id": model, "seed": 1}).data
    assert out["applied"] is False and out["seed"] == 1
    by_kind = {m["kind"]: m for m in out["moves"]}
    assert "drop_field" in by_kind and "change_k" in by_kind
    assert by_kind["drop_field"]["trigger"]["diagnostic"] == "component_health"
    assert all(m["description"] and m["trigger"] for m in out["moves"])
    assert len(store.list_models()) == 1  # nothing was fitted or registered
    forbidden = reg.call(
        "propose_moves", {"model_id": model, "seed": 1, "forbid": ["drop_field"]}
    ).data
    assert "drop_field" not in {m["kind"] for m in forbidden["moves"]}


def test_residual_dependence_flags_a_planted_dependence(tmp_path: Path) -> None:
    store, reg = _session(tmp_path)
    ds, sch = _data(reg, tmp_path, "dependent_fields")
    args = {"dataset_id": ds, "schema_id": sch, "structure": "composite", **FIT}
    model = reg.call("fit_model", args).data["model_id"]
    result = reg.call("residual_dependence", {"model_id": model, "seed": 1})
    out = result.data
    assert out["n_flagged"] >= 1 and out["pairs"][0]["flagged"]
    assert out["pairs"][0]["gap"] > out["pairs"][0]["floor"]
    assert len(result.images) == 1 and result.images[0].data[:4] == b"\x89PNG"
    assert Path(out["plot_path"]).is_file()
    assert Path(out["plot_path"]).parent == store.plots_dir
    assert out["seed"] == 1


def test_a_searched_model_works_with_the_exploration_tools(tmp_path: Path) -> None:
    _, reg = _session(tmp_path)
    ds, sch = _data(reg, tmp_path)
    data = reg.call(
        "run_structure_search",
        {
            "dataset_id": ds,
            "schema_id": sch,
            "seed": 1,
            "max_fits": 4,
            "forbid": list(MOVE_KINDS[2:]),
        },
    ).data
    summary = reg.call("cluster_summary", {"model_id": data["model_id"]}).data
    assert summary["n_components"] == data["scores"]["k"]
    diag = reg.call("diagnose_model", {"model_id": data["model_id"], "seed": 1}).data
    assert diag["components"]["k"] == data["scores"]["k"]


def test_a_searched_model_with_blocks_is_not_diagnosed_but_says_why(
    tmp_path: Path,
) -> None:
    _, reg = _session(tmp_path)
    ds, sch = _data(reg, tmp_path)
    data = reg.call(
        "run_structure_search", {"dataset_id": ds, "schema_id": sch, **SEARCH}
    ).data
    assert "Blocks" in data["structure"]
    with pytest.raises(ToolError, match="not Blocks"):
        reg.call("diagnose_model", {"model_id": data["model_id"]})
    out = reg.call("propose_moves", {"model_id": data["model_id"], "seed": 1}).data
    assert out["moves"] == [] and out["skipped"]  # leaf of the search, with the reason
    with pytest.raises(ToolError, match="export_code cannot render"):
        reg.call("export_code", {"model_id": data["model_id"]})


def test_unsupported_models_and_bad_arguments_raise_tool_errors(
    tmp_path: Path,
) -> None:
    _, reg = _session(tmp_path)
    ds, sch = _data(reg, tmp_path)
    dpm = reg.call(
        "fit_model",
        {"dataset_id": ds, "schema_id": sch, "structure": "dpm", "k": 4, **FIT},
    ).data["model_id"]
    for tool in ("diagnose_model", "propose_moves", "residual_dependence"):
        with pytest.raises(ToolError, match="no structure the diagnostics can read"):
            reg.call(tool, {"model_id": dpm})
        with pytest.raises(ToolError, match="Unknown model"):
            reg.call(tool, {"model_id": "m_9999"})
    with pytest.raises(ToolError, match="Unknown move kinds"):
        reg.call(
            "run_structure_search",
            {"dataset_id": ds, "schema_id": sch, "forbid": ["teleport"]},
        )
    with pytest.raises(ToolError, match="unexpected arguments"):
        reg.call("propose_moves", {"model_id": dpm, "k": 3})


def test_aliased_results_hold_tokens_and_tokens_resolve(tmp_path: Path) -> None:
    store, reg = _session(tmp_path, privacy="aliased")
    ds, sch = _data(reg, tmp_path, prefix="secret_")
    names = {"secret_x", "secret_cat", "secret_noise"}
    data = reg.call(
        "run_structure_search",
        {"dataset_id": ds, "schema_id": sch, **SEARCH},
    )
    model = _mixture(reg, ds, sch)
    results = {
        "search": data.data,
        "diagnose": reg.call("diagnose_model", {"model_id": model, "seed": 1}).data,
        "moves": reg.call("propose_moves", {"model_id": model, "seed": 1}).data,
        "residual": reg.call(
            "residual_dependence", {"model_id": model, "seed": 1}
        ).data,
    }
    for name, out in results.items():
        text = json.dumps(out)
        assert out["privacy"] == "aliased", name
        for real in names:
            assert real not in text, (name, real)
    # a token passed back as a fixed family field is mapped to the real name
    token = results["diagnose"]["fields"]["fields"][0]["field"]
    assert token not in names
    steered = reg.call(
        "run_structure_search",
        {
            "dataset_id": ds,
            "schema_id": sch,
            "seed": 1,
            "max_fits": 3,
            "fixed_families": {token: "Gaussian"},
        },
    ).data
    assert steered["report"]["steering"]["fixed_families"] == {token: "Gaussian"}
    real_steering = json.loads(
        json.dumps(store.load_report(steered["report_id"])["steering"])
    )
    assert real_steering["fixed_families"] == {"secret_x": "Gaussian"}


def test_short_column_names_never_reach_aliased_results(tmp_path: Path) -> None:
    """TD-51 (#371): columns ``x`` and ``id`` stay out of every search result."""
    store, reg = _session(tmp_path, privacy="aliased")
    case = make_case("redundant_field", seed=0)
    renames = {case.field_names[0]: "x", case.field_names[1]: "id"}
    path = tmp_path / "short.csv"
    frame = pd.DataFrame(case.train, columns=list(case.field_names))
    frame.rename(columns=renames).to_csv(path, index=False)
    ds = reg.call("load_table", {"path": str(path)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    model = _mixture(reg, ds, sch)
    results = {
        "search": reg.call(
            "run_structure_search", {"dataset_id": ds, "schema_id": sch, **SEARCH}
        ).data,
        "diagnose": reg.call("diagnose_model", {"model_id": model, "seed": 1}).data,
        "moves": reg.call("propose_moves", {"model_id": model, "seed": 1}).data,
        "residual": reg.call(
            "residual_dependence", {"model_id": model, "seed": 1}
        ).data,
    }
    word = re.compile(r"(?<![A-Za-z0-9_/.])(x|id)(?![A-Za-z0-9_=/])")
    for name, out in results.items():
        found = word.findall(json.dumps(out))
        assert not found, (name, found)
    # the check is not vacuous: the text holds tokens where the names were
    assert "col_" in json.dumps(results["search"]["report"])
    assert store.privacy == "aliased"


def test_the_calls_are_in_the_experiment_log(tmp_path: Path) -> None:
    store, reg = _session(tmp_path)
    ds, sch = _data(reg, tmp_path)
    reg.call("run_structure_search", {"dataset_id": ds, "schema_id": sch, **SEARCH})
    logged = [row["tool"] for row in store.read_log()]
    assert "run_structure_search" in logged
