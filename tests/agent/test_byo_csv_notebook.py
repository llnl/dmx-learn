"""Tests for the bring-your-own-CSV demo notebook (``notebooks/dmx_agent_byo_csv``)."""

import importlib.util
import json
import re
import warnings
from pathlib import Path
from typing import Any, Dict, Iterator

import pytest

from dmx.agent import Session

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "dmx_agent_byo_csv.ipynb"
CSV = ROOT / "data" / "helpdesk" / "helpdesk.csv"


@pytest.fixture(autouse=True)
def _quiet_numpy() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def notebook_code() -> str:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"
    )


def test_notebook_calls_only_existing_tools_and_follows_the_demo(
    tmp_path: Path,
) -> None:
    names = set(Session(tmp_path / "s").tools())
    called = set(re.findall(r"session\.(\w+)\(", notebook_code()))
    assert called - {"show", "tools"} <= names
    assert {
        "load_table",
        "propose_schema",
        "update_schema",
        "profile_table",
        "fit_model",
        "compare_models",
        "cluster_summary",
        "embed",
        "export_code",
    } <= called


def test_notebook_runs_and_the_export_reproduces_the_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    if importlib.util.find_spec("IPython") is None:
        monkeypatch.setattr(Session, "show", lambda self, result=None: None)
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("DMX_SESSION_DIR", str(tmp_path / "nb_session"))
    namespace: Dict[str, Any] = {"__name__": "__main__"}
    exec(  # pylint: disable=exec-used
        compile(notebook_code(), str(NOTEBOOK), "exec"), namespace
    )
    assert CSV.is_file()
    assert namespace["edited"]["parent_schema_id"] == namespace["proposal"]["schema_id"]
    assert namespace["user"]["name"] == "user_name"
    assert namespace["board"]["comparable"] is True
    best = namespace["board"]["leaderboard"][0]
    assert best["structure"] == "mixture" and best["k"] in (4, 5)
    assert len(namespace["summary"]["components"]) == best["k"]
    assert namespace["embedding"]["n_points"] == 1000
    # each planted type lands in one component: the crosstab is nearly diagonal
    table = namespace["agreement"].to_numpy()
    assert table.max(axis=1).sum() / table.sum() > 0.95
    expected = namespace["exported"]["expected"]
    reproduced = namespace["reproduced"]
    assert reproduced["heldout_ll"] == pytest.approx(expected["heldout_ll"])
    assert reproduced["train_ll"] == pytest.approx(expected["train_ll"])
    log = (tmp_path / "nb_session" / "experiment_log.jsonl").read_text()
    assert len(log.splitlines()) >= 12
