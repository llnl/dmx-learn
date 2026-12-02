"""Tests for ``dmx.agent.Session`` and the Jupyter notebook that uses it (#227)."""

import importlib.util
import json
import os
import re
import sys
import types
import warnings
from pathlib import Path
from typing import Any, Dict, List

import pytest

from dmx.agent import ImageContent, Session, ToolError, ToolResult

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "dmx_agent_session.ipynb"
MALWARE = ROOT / "data" / "malware" / "malware_conditional_train.csv"


@pytest.fixture(autouse=True)
def _quiet_numpy() -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


@pytest.fixture(name="ipython")
def fixture_ipython(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Skip drawing when IPython is absent; a stand-in module would confuse
    matplotlib, which looks for IPython in ``sys.modules``."""
    if importlib.util.find_spec("IPython") is None:
        monkeypatch.setattr(Session, "show", lambda self, result=None: None)
        return False
    return True


def _fit_small(session: Any, **fit_args: Any) -> Any:
    ds = session.load_table(path=str(MALWARE))["dataset_id"]
    schema = session.propose_schema(dataset_id=ds)["schema_id"]
    schema = session.update_schema(
        schema_id=schema, edits=[{"field": "user_id", "ignore": True}]
    )["schema_id"]
    return session.fit_model(
        dataset_id=ds,
        schema_id=schema,
        seed=1,
        restarts=1,
        max_its=10,
        **fit_args,
    )["model_id"]


def test_session_lists_the_same_tools_as_the_server(tmp_path: Path) -> None:
    session = Session(tmp_path / "s")
    server = Session(tmp_path / "t", data_roots=[ROOT])  # what dmx-mcp builds
    assert sorted(session.tools()) == sorted(server.tools())
    assert len(session.tools()) == 13
    assert "fit_model" in dir(session)


def test_call_and_method_forms_agree(tmp_path: Path) -> None:
    session = Session(tmp_path / "s")
    assert session.call("ping") == {"ok": True} == session.ping()
    assert session.last is not None and session.last.data == {"ok": True}


def test_errors_are_tool_errors_and_unknown_names_are_attribute_errors(
    tmp_path: Path,
) -> None:
    session = Session(tmp_path / "s")
    with pytest.raises(ToolError):
        session.call("no_such_tool")
    with pytest.raises(ToolError):
        session.fit_model(dataset_id="ds_999")  # schema_id is required
    with pytest.raises(AttributeError):
        session.no_such_tool  # pylint: disable=pointless-statement


def test_privacy_level_is_enforced_and_persists(tmp_path: Path) -> None:
    session = Session(tmp_path / "s", privacy="aliased", data_roots=[ROOT])
    loaded = session.load_table(path=str(MALWARE))
    assert loaded["privacy"] == "aliased"
    assert all(re.fullmatch(r"col_\d+", c) for c in loaded["columns"])
    session.privacy = "summaries"
    again = Session(tmp_path / "s", data_roots=[ROOT])
    assert again.privacy == "summaries"
    assert "packet_size" in again.load_table(path=str(MALWARE))["columns"]
    with pytest.raises(ValueError):
        session.privacy = "everything"


def test_every_call_is_logged_and_models_survive_a_reopen(tmp_path: Path) -> None:
    session = Session(tmp_path / "s", data_roots=[ROOT])
    model = _fit_small(session)
    log = (tmp_path / "s" / "experiment_log.jsonl").read_text().splitlines()
    assert [json.loads(line)["tool"] for line in log] == [
        "load_table",
        "propose_schema",
        "update_schema",
        "fit_model",
    ]
    assert Session(tmp_path / "s").store.load_model(model) is not None


def test_show_displays_each_png_of_the_latest_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    session = Session(tmp_path / "s", data_roots=[ROOT])
    model = _fit_small(session, structure="mixture", k=2)
    session.cluster_summary(model_id=model)
    shown = _fake_ipython(monkeypatch)  # after matplotlib has drawn the plot
    session.show()
    assert len(shown) == 1 and shown[0][1].startswith(b"\x89PNG")
    shown.clear()
    session.ping()  # a call with no image
    session.show()
    assert not shown


def _fake_ipython(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Install a stand-in IPython.display around one call and record displays.

    The stand-in is added after any matplotlib work in the test, because
    matplotlib looks for IPython in ``sys.modules``.
    """
    shown: List[Any] = []
    display = types.ModuleType("IPython.display")
    setattr(display, "Image", lambda data: ("image", data))
    setattr(display, "display", shown.append)
    monkeypatch.setitem(sys.modules, "IPython", types.ModuleType("IPython"))
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    return shown


def test_show_displays_every_image_not_a_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown = _fake_ipython(monkeypatch)
    session = Session(tmp_path / "s")
    session.show(ToolResult(images=[ImageContent(b"a"), ImageContent(b"b")]))
    assert shown == [("image", b"a"), ("image", b"b")]


def test_show_without_ipython_explains_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "IPython.display", None)  # import fails
    with pytest.raises(ImportError, match="pip install ipython"):
        Session(tmp_path / "s").show()


# ---------------------------------------------------------------- notebook
def notebook_code() -> str:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"
    )


def test_notebook_calls_only_existing_tools_and_covers_the_chain(
    tmp_path: Path,
) -> None:
    names = set(Session(tmp_path / "s").tools())
    called = set(re.findall(r"session\.(\w+)\(", notebook_code()))
    assert called - {"show", "tools"} <= names
    assert names - {"ping", "version"} <= called


@pytest.mark.usefixtures("ipython")
def test_notebook_runs_the_full_tool_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("DMX_SESSION_DIR", str(tmp_path / "nb_session"))
    namespace: Dict[str, Any] = {"__name__": "__main__"}
    code = compile(notebook_code(), str(NOTEBOOK), "exec")
    exec(code, namespace)  # pylint: disable=exec-used
    assert len(namespace["ids"]) == 4
    assert namespace["board"]["leaderboard"][0]["heldout_ll_per_obs"] is not None
    assert Path(namespace["exported"]["path"]).is_file()
    assert os.path.isfile(namespace["summary"]["plot_path"])
    embedding = namespace["embedding"]
    assert embedding["representation"] == "fisher" and embedding["fallback"] is None
    assert embedding["n_points"] == len(embedding["points"]["x"]) == 1000
    log = (tmp_path / "nb_session" / "experiment_log.jsonl").read_text()
    assert len(log.splitlines()) >= 12
    assert namespace["session"].privacy == "summaries"
