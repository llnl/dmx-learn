"""Tests for the agent exploration tools (#224), with PNG output."""

import asyncio
import base64
import json
import warnings
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import pandas as pd
import pytest

from dmx.agent import (
    PrivacyFilter,
    SessionStore,
    ToolError,
    ToolRegistry,
    default_registry,
    explore_tools,
)
from dmx.agent.data_tools import register_data_tools
from dmx.agent.fit_tools import register_fit_tools

ROOT = Path(__file__).resolve().parents[2]
MALWARE = ROOT / "data" / "malware" / "malware_conditional_train.csv"
PNG = b"\x89PNG\r\n\x1a\n"
FIT = {"restarts": 1, "max_its": 15, "seed": 1}


@pytest.fixture(autouse=True)
def _quiet_numpy() -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _session(tmp_path: Path, privacy: Optional[str] = None) -> Any:
    store = SessionStore(tmp_path / ".dmx", privacy=privacy)
    reg = default_registry(
        observer=store.record_call,
        privacy=PrivacyFilter(store),
        store=store,
        data_roots=[ROOT, tmp_path],
    )
    return store, reg


def _fit(reg: Any, path: Path, ignore: Any = (), **fit_args: Any) -> Any:
    ds = reg.call("load_table", {"path": str(path)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    edits = [{"field": f, "ignore": True} for f in ignore]
    if edits:
        sch = reg.call("update_schema", {"schema_id": sch, "edits": edits}).data[
            "schema_id"
        ]
    args = {"dataset_id": ds, "schema_id": sch, **FIT, **fit_args}
    return reg.call("fit_model", args).data["model_id"]


@pytest.fixture(name="malware")
def fixture_malware(tmp_path: Path) -> Any:
    store, reg = _session(tmp_path)
    ids = {
        "mixture": _fit(reg, MALWARE, ["user_id"], structure="mixture", k=3),
        "dpm": _fit(reg, MALWARE, ["user_id"], structure="dpm", k=4),
        "composite": _fit(reg, MALWARE, ["user_id"]),
    }
    return store, reg, ids


def _check_png(result: Any, data: Any) -> None:
    assert len(result.images) == 1
    image = result.images[0]
    assert image.mime_type == "image/png" and image.data.startswith(PNG)
    assert image.path == data["plot_path"]
    assert Path(data["plot_path"]).read_bytes() == image.data
    assert Path(data["plot_path"]).parent.name == "plots"
    json.dumps(data, allow_nan=False)


def test_tools_are_registered(malware: Any) -> None:
    _, reg, _ = malware
    names = {t.name for t in reg.tools()}
    assert {"embed", "cluster_summary", "search_depth"} <= names


@pytest.mark.parametrize("kind", ["mixture", "dpm"])
def test_cluster_summary_counts_and_weights(malware: Any, kind: str) -> None:
    _, reg, ids = malware
    result = reg.call("cluster_summary", {"model_id": ids[kind]})
    data = result.data
    _check_png(result, data)
    comps = data["components"]
    n = data["n_rows"]
    assert data["n_components"] == len(comps) <= data["n_truncated"]
    assert sum(c["hard_count"] for c in comps) == n
    assert sum(c["soft_count"] for c in comps) == pytest.approx(n)
    assert sum(c["weight"] for c in comps) == pytest.approx(1.0, abs=1e-6)
    assert all(0.0 <= c["mean_confidence"] <= 1.0 for c in comps)
    assert [c["component"] for c in comps] == list(range(len(comps)))
    assert data["privacy"] == "summaries"
    if kind == "dpm":
        assert data["n_truncated"] == 4


def test_embed_reproduces_for_a_fixed_seed_and_reuses_the_model(malware: Any) -> None:
    store, reg, ids = malware
    args = {"model_id": ids["mixture"], "max_points": 200, "seed": 7}
    before = [m.id for m in store.list_models()]
    first = reg.call("embed", args)
    again = reg.call("embed", args)
    _check_png(first, first.data)
    assert first.data["points"] == again.data["points"]
    assert first.data["seed"] == 7 and first.data["n_points"] == 200
    pts = first.data["points"]
    assert set(pts) == {"row", "x", "y", "component"}
    assert len(pts["x"]) == len(pts["row"]) == 200
    assert set(pts["component"]) <= {0, 1, 2}
    # reuse: no model was registered and no EM ran
    assert [m.id for m in store.list_models()] == before
    assert first.data["progress"]["n_iterations"] == 0
    other = reg.call("embed", {**args, "seed": 8})
    assert other.data["points"]["x"] != pts["x"]


def test_embed_with_a_drawn_seed_reports_it(malware: Any) -> None:
    _, reg, ids = malware
    out = reg.call("embed", {"model_id": ids["dpm"], "max_points": 100}).data
    again = reg.call(
        "embed", {"model_id": ids["dpm"], "max_points": 100, "seed": out["seed"]}
    ).data
    assert again["points"] == out["points"]


def test_htsne_reproduces_and_reports_progress(malware: Any) -> None:
    _, reg, ids = malware
    args = {
        "model_id": ids["mixture"],
        "method": "htsne",
        "max_points": 120,
        "max_its": 15,
        "seed": 3,
    }
    first = reg.call("embed", args)
    again = reg.call("embed", args)
    _check_png(first, first.data)
    assert first.data["points"] == again.data["points"]
    assert first.data["progress"]["n_iterations"] > 0
    assert first.data["method"] == "htsne"


def test_fisher_representation(malware: Any) -> None:
    _, reg, ids = malware
    out = reg.call(
        "embed",
        {
            "model_id": ids["mixture"],
            "representation": "fisher",
            "max_points": 150,
            "seed": 2,
        },
    ).data
    assert out["representation"] == "fisher" and out["n_points"] == 150
    with pytest.raises(ToolError, match="posterior"):
        reg.call(
            "embed",
            {"model_id": ids["mixture"], "method": "htsne", "representation": "fisher"},
        )


def test_default_embedding_uses_fisher_features(malware: Any) -> None:
    _, reg, ids = malware
    args = {"model_id": ids["mixture"], "max_points": 120, "seed": 3}
    out = reg.call("embed", args).data
    assert out["representation"] == "fisher" and out["fallback"] is None
    posterior = reg.call("embed", {**args, "representation": "posterior"}).data
    assert posterior["representation"] == "posterior"
    assert out["points"]["x"] != posterior["points"]["x"]
    htsne = reg.call(
        "embed", {**args, "method": "htsne", "max_its": 10, "max_points": 60}
    ).data
    assert htsne["representation"] == "posterior" and htsne["fallback"] is None
    dpm = reg.call("embed", {**args, "model_id": ids["dpm"]}).data
    assert dpm["representation"] == "fisher"


def test_default_falls_back_to_umap_on_posterior_when_fisher_is_missing(
    malware: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, reg, ids = malware
    real = explore_tools.humap

    def humap_without_fisher(*args: Any, **kwargs: Any) -> Any:
        if kwargs["representation"] == "fisher":
            raise NotImplementedError("NoFisherDistribution has no Fisher score")
        return real(*args, **kwargs)

    monkeypatch.setattr(explore_tools, "humap", humap_without_fisher)
    args = {"model_id": ids["mixture"], "max_points": 120, "seed": 3}
    out = reg.call("embed", args).data
    assert out["representation"] == "posterior"
    assert "NoFisherDistribution" in out["fallback"]
    assert out["n_points"] == 120
    same = reg.call("embed", {**args, "representation": "posterior"}).data
    assert same["points"] == out["points"] and same["fallback"] is None
    with pytest.raises(ToolError, match="not available"):
        reg.call("embed", {**args, "representation": "fisher"})


def test_non_mixture_models_are_rejected_with_advice(malware: Any) -> None:
    store, reg, ids = malware
    for tool in ("embed", "cluster_summary"):
        with pytest.raises(ToolError, match="not a mixture"):
            reg.call(tool, {"model_id": ids["composite"]})
    with pytest.raises(ToolError, match="Unknown model"):
        reg.call("embed", {"model_id": "m_9999"})
    bare = store.add_model(store.load_model(ids["composite"]))
    with pytest.raises(ToolError, match="no dataset and schema"):
        reg.call("cluster_summary", {"model_id": bare.id})


def test_search_depth_beats_chance_on_planted_structure(tmp_path: Path) -> None:
    rng = np.random.RandomState(0)
    z = rng.randint(0, 3, 600)
    df = pd.DataFrame(
        {
            "x": rng.normal(6.0 * z, 1.0),
            "colour": np.where(rng.rand(600) < 0.9, np.array(list("abc"))[z], "d"),
            "noise": rng.normal(0.0, 1.0, 600),
        }
    )
    path = tmp_path / "planted.csv"
    df.to_csv(path, index=False)
    _, reg = _session(tmp_path)
    model = _fit(reg, path, structure="mixture", k=3, max_its=40)
    result = reg.call(
        "search_depth",
        {
            "model_id": model,
            "query_field": "colour",
            "target_field": "x",
            "n_queries": 60,
            "n_candidates": 60,
            "seed": 4,
        },
    )
    data = result.data
    _check_png(result, data)
    assert set(data["results"]) == {"forward", "reverse"}
    assert data["better_direction"] in data["results"]
    fwd = data["results"]["forward"]
    assert fwd["query_field"] == "colour" and fwd["target_field"] == "x"
    assert len(fwd["ranks"]) == 60 and max(fwd["ranks"]) < 60
    assert fwd["normalized_depth"] < 0.4  # chance is 0.5
    assert data["expected_random_rank"] == pytest.approx(29.5)
    again = reg.call(
        "search_depth",
        {
            "model_id": model,
            "query_field": "colour",
            "target_field": "x",
            "n_queries": 60,
            "n_candidates": 60,
            "seed": 4,
        },
    ).data
    assert again["results"] == data["results"]
    one = reg.call(
        "search_depth",
        {
            "model_id": model,
            "query_field": "colour",
            "target_field": "x",
            "direction": "reverse",
            "n_queries": 20,
            "n_candidates": 30,
            "seed": 4,
        },
    ).data
    assert set(one["results"]) == {"reverse"} and "better_direction" not in one
    assert one["results"]["reverse"]["query_field"] == "x"


def test_search_depth_argument_errors(malware: Any) -> None:
    _, reg, ids = malware
    base = {
        "model_id": ids["mixture"],
        "query_field": "protocol_type",
        "target_field": "packet_size",
    }
    with pytest.raises(ToolError, match="not a modeled field"):
        reg.call("search_depth", {**base, "target_field": "user_id"})
    with pytest.raises(ToolError, match="must differ"):
        reg.call("search_depth", {**base, "target_field": "protocol_type"})
    with pytest.raises(ToolError, match="at most"):
        reg.call("search_depth", {**base, "n_queries": 900, "n_candidates": 900})


def test_images_are_valid_mcp_content_over_the_server(malware: Any) -> None:
    pytest.importorskip("mcp")
    # pylint: disable-next=import-outside-toplevel
    from mcp import Client

    from dmx.agent.server import build_server  # pylint: disable=C0415

    _, reg, ids = malware
    calls = {
        "cluster_summary": {"model_id": ids["mixture"]},
        "embed": {"model_id": ids["mixture"], "max_points": 100, "seed": 1},
        "search_depth": {
            "model_id": ids["dpm"],
            "query_field": "protocol_type",
            "target_field": "packet_size",
            "n_queries": 20,
            "n_candidates": 30,
            "seed": 1,
        },
    }

    async def run() -> Any:
        async with Client(build_server(reg)) as client:
            return {n: await client.call_tool(n, a) for n, a in calls.items()}

    for name, result in asyncio.run(run()).items():
        assert not result.is_error, name
        image = next(b for b in result.content if b.type == "image")
        assert image.mime_type == "image/png"
        raw = base64.b64decode(image.data)
        assert raw.startswith(PNG)
        data = result.structured_content
        assert Path(data["plot_path"]).read_bytes() == raw
        assert json.loads(result.content[0].text) == data


def test_labels_for_fields_go_through_the_privacy_label(tmp_path: Path) -> None:
    store, _ = _session(tmp_path)
    seen: List[str] = []

    def spy(name: str) -> str:
        seen.append(name)
        return f"<{name}>"

    reg = ToolRegistry()  # explore tools built with a spying label
    explore_tools.register_explore_tools(reg, store, spy)
    register_data_tools(reg, store, [ROOT])
    register_fit_tools(reg, store)
    model = _fit(reg, MALWARE, ["user_id"], structure="mixture", k=2)
    reg.call(
        "search_depth",
        {
            "model_id": model,
            "query_field": "protocol_type",
            "target_field": "packet_size",
            "n_queries": 10,
            "n_candidates": 20,
            "seed": 1,
        },
    )
    assert {"protocol_type", "packet_size"} <= set(seen)


def test_aliased_level_hides_field_names_in_results(tmp_path: Path) -> None:
    store, reg = _session(tmp_path, privacy="aliased")
    model = _fit(reg, MALWARE, ["user_id"], structure="mixture", k=2)
    token = PrivacyFilter(store).aliases.columns
    out = reg.call(
        "search_depth",
        {
            "model_id": model,
            "query_field": token["protocol_type"],
            "target_field": token["packet_size"],
            "n_queries": 10,
            "n_candidates": 20,
            "seed": 1,
        },
    ).data
    text = json.dumps(out)
    assert "protocol_type" not in text and "packet_size" not in text
    assert out["privacy"] == "aliased"
    assert PrivacyFilter(store).label("protocol_type").startswith("col_")


def test_missing_matplotlib_gives_the_install_hint(
    malware: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, reg, ids = malware

    def no_mpl(*_a: Any, **_k: Any) -> None:
        raise ImportError(
            "The exploration tools need matplotlib: pip install dmx-learn[viz]"
        )

    monkeypatch.setattr(explore_tools, "require_optional", no_mpl)
    with pytest.raises(ToolError, match="viz"):
        reg.call("cluster_summary", {"model_id": ids["mixture"]})
