"""Tests for the on-disk session and model registry (#220)."""

import asyncio
import json
import pathlib
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from dmx.agent import (
    DEFAULT_PRIVACY,
    SessionStore,
    StoreError,
    Tool,
    ToolError,
    ToolResult,
    default_registry,
)
from dmx.search import Candidate, Composite, SearchReport, SearchResult, SearchSteering
from dmx.tabular import FieldSpec, Role, Schema, load_table
from dmx.utils.estimation import best_of


@pytest.fixture(name="table")
def fixture_table() -> Any:
    rng = np.random.RandomState(0)
    z = rng.randint(0, 2, 200)
    df = pd.DataFrame(
        {
            "x": rng.normal(z * 4.0, 1.0),
            "cat": np.where(rng.rand(200) < 0.9, np.where(z == 0, "a", "b"), "c"),
        }
    )
    return load_table(df)


def _fit(table: Any, schema: Any, seed: int = 3) -> Any:
    records = table.to_records(schema)
    rng = np.random.RandomState(seed)
    est = schema.to_estimator("mixture", 2)
    _, model = best_of(records, None, est, 2, 20, 0.1, 1.0e-6, rng, verbose=False)
    return model, records


def _loglik(model: Any, records: Any) -> Any:
    enc = model.dist_to_encoder().seq_encode(records)
    return float(np.sum(model.seq_log_density(enc)))


def test_new_session_layout_and_default_privacy(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / ".dmx")
    for sub in ("datasets", "schemas", "models", "plots"):
        assert (store.root / sub).is_dir()
    assert store.privacy == DEFAULT_PRIVACY == "summaries"
    with pytest.raises(ValueError, match="Unknown privacy"):
        store.set_privacy("public")


def test_session_survives_restart_and_models_reload_identically(
    tmp_path: Path, table: Any
) -> None:
    store = SessionStore(tmp_path, privacy="aliased")
    schema = table.infer_schema()
    schema_id = store.add_schema(schema)
    ds = store.add_dataset(table, name="toy")
    model, records = _fit(table, schema)
    entry = store.add_model(
        model,
        seed=3,
        scores={"bic": np.float64(12.5), "k": np.int64(2)},
        schema_id=schema_id,
        dataset_id=ds.id,
        structure="mixture",
    )
    session_id, before = store.session_id, _loglik(model, records)

    again = SessionStore(tmp_path)  # a fresh object, as after a server restart
    assert again.session_id == session_id and again.privacy == "aliased"
    loaded = again.load_model(entry.id)
    assert str(loaded) == str(model) == again.model_entry(entry.id).repr
    assert _loglik(loaded, records) == before  # bit-for-bit
    saved = again.model_entry(entry.id)
    assert saved.seed == 3 and saved.privacy == "aliased"
    assert saved.scores == {"bic": 12.5, "k": 2}
    assert saved.schema_id == schema_id and saved.dataset_id == ds.id
    assert again.load_schema(schema_id) == schema
    reloaded = again.load_dataset(ds.id)
    pd.testing.assert_frame_equal(reloaded.df, table.df)
    assert [d.name for d in again.list_datasets()] == ["toy"]


def test_ids_are_sequential_and_schema_ids_are_content_hashes(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    a = Schema([FieldSpec("x", Role.CONTINUOUS)])
    b = Schema([FieldSpec("y", Role.CONTINUOUS)])
    assert store.add_schema(a) == store.add_schema(Schema(a.fields))
    assert store.add_schema(a) != store.add_schema(b)
    assert len(store.list_schemas()) == 2
    m1 = store.add_model("model-one")
    m2 = store.add_model("model-two")
    assert (m1.id, m2.id) == ("m_0001", "m_0002")
    assert SessionStore(tmp_path).add_model("three").id == "m_0003"


def test_lineage_and_reference_checks(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    root = store.add_model("a")
    child = store.add_model("b", parent_id=root.id)
    leaf = store.add_model("c", parent_id=child.id)
    assert [e.id for e in store.lineage(leaf.id)] == [root.id, child.id, leaf.id]
    assert [e.id for e in store.list_models()] == [root.id, child.id, leaf.id]
    with pytest.raises(StoreError, match="Unknown model"):
        store.add_model("d", parent_id="m_9999")
    with pytest.raises(StoreError, match="Unknown schema"):
        store.add_model("d", schema_id="sch_nope")
    with pytest.raises(StoreError, match="Unknown dataset"):
        store.add_model("d", dataset_id="ds_001")
    with pytest.raises(StoreError, match="Unknown model"):
        store.load_model("m_9999")
    assert len(store.list_models()) == 3  # failed adds leave nothing behind


def test_plot_path_rejects_directories(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    assert store.plot_path("embed.png") == tmp_path / "plots" / "embed.png"
    for bad in ("../x.png", "a/b.png", "", ".."):
        with pytest.raises(StoreError):
            store.plot_path(bad)


def test_experiment_log_records_every_call_append_only(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    reg = default_registry(observer=store.record_call)

    def boom(_args: Any) -> ToolResult:
        raise RuntimeError("bad fit")

    reg.register(Tool("boom", "d", {"type": "object"}, boom))
    reg.register(
        Tool(
            "stats",
            "d",
            {"type": "object"},
            lambda a: ToolResult(
                data={"n": np.int64(5), "rows": list(range(1000)), "name": "x" * 500}
            ),
        )
    )
    reg.call("ping")
    reg.call("stats", {"k": np.int64(2)})
    with pytest.raises(RuntimeError):
        reg.call("boom")
    with pytest.raises(ToolError):
        reg.call("nope")

    log = store.read_log()
    assert [r["tool"] for r in log] == ["ping", "stats", "boom", "nope"]
    assert [r["ok"] for r in log] == [True, True, False, False]
    assert log[1]["arguments"] == {"k": 2}
    fields = log[1]["summary"]["fields"]
    assert fields["n"] == 5 and fields["rows"] == "<list len 1000>"
    assert fields["name"] == "<str len 500>"  # long values are not copied
    assert "RuntimeError: bad fit" in log[2]["error"]
    assert all(r["privacy"] == "summaries" for r in log)

    first = pathlib.Path(tmp_path, "experiment_log.jsonl").read_text(encoding="utf-8")
    reg.call("ping")  # a reopened store appends rather than rewrites
    SessionStore(tmp_path).log_call("later", {})
    text = pathlib.Path(tmp_path, "experiment_log.jsonl").read_text(encoding="utf-8")
    assert text.startswith(first) and len(text.splitlines()) == 6


def test_read_log_skips_a_truncated_last_line(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.log_call("ping", {})
    with open(tmp_path / "experiment_log.jsonl", "a", encoding="utf-8") as handle:
        handle.write('{"tool": "cut off')
    assert [r["tool"] for r in store.read_log()] == ["ping"]


def test_newer_format_is_rejected(tmp_path: Path) -> None:
    SessionStore(tmp_path)
    meta = tmp_path / "session.json"
    data = json.loads(meta.read_text())
    data["format"] = 99
    meta.write_text(json.dumps(data))
    with pytest.raises(StoreError, match="format 99"):
        SessionStore(tmp_path)


def test_dmx_mcp_process_logs_calls_to_the_session_dir(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    from mcp import (  # pylint: disable=import-outside-toplevel
        Client,
        StdioServerParameters,
    )

    exe = shutil.which("dmx-mcp", path=str(pathlib.Path(sys.executable).parent))
    assert exe is not None

    async def run() -> None:
        params = StdioServerParameters(
            command=exe, args=["--session-dir", str(tmp_path), "--privacy", "aliased"]
        )
        async with Client(params) as client:
            await client.call_tool("ping", {})

    asyncio.run(run())
    store = SessionStore(tmp_path)
    assert store.privacy == "aliased"
    assert [r["tool"] for r in store.read_log()] == ["ping"]


class _FakeReport:
    """The two methods the store needs from a search report."""

    def __init__(self, tag: str) -> None:
        self.tag = tag

    def to_dict(self) -> Any:
        return {"version": "dmx.search.report/1", "seed": 7, "tag": self.tag}

    def to_markdown(self) -> str:
        return f"# report {self.tag}\n"


def test_reports_are_registered_and_survive_reopen(tmp_path: Path) -> None:
    """A search report is stored as JSON and Markdown and reloads by id (#235)."""
    store = SessionStore(tmp_path / ".dmx")
    assert store.list_reports() == []
    first = store.add_report(_FakeReport("a"), dataset_id="ds_001", schema_id="sch_x")
    second = store.add_report(_FakeReport("b"))
    assert (first, second) == ("rep_001", "rep_002")
    assert (store.root / "reports" / "rep_001.md").read_text() == "# report a\n"
    reopened = SessionStore(tmp_path / ".dmx")
    assert reopened.list_reports() == ["rep_001", "rep_002"]
    data = reopened.load_report("rep_001")
    assert data["tag"] == "a" and data["seed"] == 7 and data["id"] == "rep_001"
    assert data["dataset_id"] == "ds_001" and data["schema_id"] == "sch_x"
    assert reopened.report_markdown("rep_002") == "# report b\n"
    with pytest.raises(StoreError, match="Unknown report"):
        reopened.load_report("rep_099")
    with pytest.raises(StoreError, match="Unknown report"):
        reopened.report_markdown("rep_099")


def test_session_without_reports_directory_opens(tmp_path: Path) -> None:
    """A session made before reports existed gains the directory on open."""
    root = tmp_path / ".dmx"
    SessionStore(root)
    shutil.rmtree(root / "reports")
    store = SessionStore(root)
    assert (root / "reports").is_dir() and store.list_reports() == []


def test_real_search_report_registers(tmp_path: Path) -> None:
    """The store accepts a real SearchReport and returns its JSON unchanged."""
    table = load_table(pd.DataFrame({"x": np.random.RandomState(0).normal(size=30)}))
    cand = Candidate(
        id=0,
        parent=None,
        depth=0,
        stage="search",
        node=Composite(),
        schema=table.infer_schema(),
        move=None,
        score=-1.0,
        fold_lls=(-10.0, -10.0, -10.0),
        fold_sizes=(10, 10, 10),
        num_params=2,
    )
    result = SearchResult(
        candidates=(cand,),
        best_id=0,
        seed=3,
        steering=SearchSteering(),
        n_rows=30,
        n_search_rows=30,
        subsampled=False,
        fits=1,
        seconds=0.1,
        stopped_by="converged",
    )
    report = SearchReport.from_result(result)
    store = SessionStore(tmp_path / ".dmx")
    rid = store.add_report(report)
    assert store.load_report(rid)["leaderboard"] == report.to_dict()["leaderboard"]
    assert store.report_markdown(rid) == report.to_markdown()
