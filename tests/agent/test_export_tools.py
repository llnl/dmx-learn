"""Tests for ``export_code`` (#225): exported scripts refit the registered model."""

import json
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import pytest

from dmx.agent import PrivacyFilter, SessionStore, ToolError, default_registry
from dmx.agent.export_tools import render_script
from dmx.tabular import load_table
from tests.agent_bench.generators import make_case

ROOT = Path(__file__).resolve().parents[2]
MALWARE = ROOT / "data" / "malware" / "malware_conditional_train.csv"
SEARCH = ROOT / "data" / "search_depth" / "search_depth_test_data.csv"
FIT = {"restarts": 2, "max_its": 15, "seed": 1}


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


def _prepare(reg: Any, path: Path, ignore: Any) -> Any:
    ds = reg.call("load_table", {"path": str(path)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    edits = [{"field": f, "ignore": True} for f in ignore]
    sch = reg.call("update_schema", {"schema_id": sch, "edits": edits}).data
    return ds, sch["schema_id"]


def _run(path: Path) -> Any:
    done = subprocess.run(
        [sys.executable, "-W", "ignore", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


@pytest.fixture(name="malware")
def fixture_malware(tmp_path: Path) -> Any:
    store, reg = _session(tmp_path)
    ds, sch = _prepare(reg, MALWARE, ["user_id"])
    base = {"dataset_id": ds, "schema_id": sch, **FIT}
    ids = {
        "composite": reg.call("fit_model", base).data["model_id"],
        "mixture": reg.call("fit_model", {**base, "structure": "mixture", "k": 3}).data[
            "model_id"
        ],
        "dpm": reg.call("fit_model", {**base, "structure": "dpm", "k": 4}).data[
            "model_id"
        ],
        "auto": reg.call(
            "auto_model",
            {
                "dataset_id": ds,
                "schema_id": sch,
                "seed": 1,
                "max_its": 15,
                "max_components": 4,
            },
        ).data["model_id"],
    }
    return store, reg, ids


@pytest.mark.parametrize("kind", ["composite", "mixture", "dpm", "auto"])
def test_script_reproduces_the_registered_log_likelihoods_exactly(
    malware: Any, kind: str
) -> None:
    store, reg, ids = malware
    out = reg.call("export_code", {"model_id": ids[kind]}).data
    report = _run(out["path"])
    scores = store.model_entry(ids[kind]).scores
    assert report["model_id"] == ids[kind] and report["seed"] == 1
    assert report["train_ll"] == scores["train_ll"]  # exact, not approximate
    assert report["heldout_ll"] == scores["heldout_ll"]
    assert out["expected"] == {
        "train_ll": scores["train_ll"],
        "heldout_ll": scores["heldout_ll"],
    }


def test_no_validation_split_and_a_different_seed(tmp_path: Path) -> None:
    store, reg = _session(tmp_path)
    ds, sch = _prepare(reg, SEARCH, ["user_id", "process_id"])
    for extra in ({"validation_fraction": 0}, {"split_seed": 9}):
        mid = reg.call(
            "fit_model",
            {
                "dataset_id": ds,
                "schema_id": sch,
                "structure": "mixture",
                "k": 2,
                "restarts": 2,
                "max_its": 20,
                "seed": 5,
                **extra,
            },
        ).data["model_id"]
        path = reg.call("export_code", {"model_id": mid}).data["path"]
        report = _run(path)
        scores = store.model_entry(mid).scores
        assert report["train_ll"] == scores["train_ll"]
        assert report["heldout_ll"] == scores["heldout_ll"]
        assert (report["heldout_ll"] is None) == (extra.get("validation_fraction") == 0)


def test_script_runs_from_the_session_pickle_when_there_is_no_source_file(
    tmp_path: Path,
) -> None:
    store, reg = _session(tmp_path)
    frame = pd.read_csv(SEARCH).drop(columns=["user_id", "process_id"])
    entry = store.add_dataset(load_table(frame), name="in-memory")
    assert entry.source is None
    sch = reg.call("propose_schema", {"dataset_id": entry.id}).data["schema_id"]
    mid = reg.call(
        "fit_model",
        {
            "dataset_id": entry.id,
            "schema_id": sch,
            "structure": "mixture",
            "k": 2,
            "seed": 3,
            "restarts": 1,
            "max_its": 15,
        },
    ).data["model_id"]
    out = reg.call("export_code", {"model_id": mid}).data
    assert "pd.read_pickle" in out["code"]
    assert _run(out["path"])["train_ll"] == store.model_entry(mid).scores["train_ll"]


def test_export_is_deterministic_and_filename_is_confined(malware: Any) -> None:
    store, reg, ids = malware
    first = reg.call("export_code", {"model_id": ids["mixture"]}).data
    again = reg.call("export_code", {"model_id": ids["mixture"]}).data
    assert first["sha256"] == again["sha256"] and first["code"] == again["code"]
    assert Path(first["path"]).parent == store.exports_dir
    named = reg.call(
        "export_code", {"model_id": ids["mixture"], "filename": "my_fit.py"}
    ).data
    assert Path(named["path"]).name == "my_fit.py"
    for bad in ("../x.py", "sub/x.py", "x.txt", ".py/.."):
        with pytest.raises(ToolError):
            reg.call("export_code", {"model_id": ids["mixture"], "filename": bad})
    assert not (store.root.parent / "x.py").exists()


def test_exported_code_passes_the_repository_lint_configuration(
    malware: Any, tmp_path: Path
) -> None:
    _, reg, ids = malware
    checks = {
        "black": ["-m", "black", "--check", "--config", str(ROOT / "pyproject.toml")],
        "isort": ["-m", "isort", "--check", "--settings-path", str(ROOT)],
        "pylint": [
            "-m",
            "pylint",
            "--rcfile",
            str(ROOT / ".pylintrc"),
            "--fail-under=10",
        ],
        "mypy": ["-m", "mypy", "--config-file", str(ROOT / "pyproject.toml")],
        "pydocstyle": ["-m", "pydocstyle", "--config", str(ROOT / "pyproject.toml")],
    }
    # one script per structure, copied outside the dot-directory the session uses
    for kind in ("mixture", "dpm", "auto"):
        code = reg.call("export_code", {"model_id": ids[kind]}).data["code"]
        script = tmp_path / f"check_{kind}.py"
        script.write_text(code, encoding="utf-8")
        for name, args in checks.items():
            done = subprocess.run(
                [sys.executable, *args, str(script)],
                capture_output=True,
                text=True,
                cwd=ROOT,
                check=False,
            )
            assert (
                done.returncode == 0
            ), f"{name} on {kind}:\n{done.stdout}{done.stderr}"


def test_long_data_paths_are_wrapped_under_the_line_limit(malware: Any) -> None:
    store, _, ids = malware
    entry = store.model_entry(ids["mixture"])
    deep = "/" + "/".join(["a_rather_long_directory_name"] * 6) + "/data.csv"
    code = render_script(
        entry,
        store.load_schema(entry.schema_id),
        store.dataset_entry(entry.dataset_id),
        deep,
    )
    assert max(len(line) for line in code.splitlines()) <= 88
    namespace: Dict[str, Any] = {}
    header = code.split("def split_rows", maxsplit=1)[0].split('"""', 2)[2]
    exec(compile(header, "x", "exec"), namespace)  # pylint: disable=exec-used
    assert namespace["DATA_PATH"] == deep


def test_errors(malware: Any) -> None:
    store, reg, ids = malware
    with pytest.raises(ToolError, match="Unknown model"):
        reg.call("export_code", {"model_id": "m_9999"})
    manual = store.add_model(
        store.load_model(ids["mixture"]),
        schema_id=store.model_entry(ids["mixture"]).schema_id,
        dataset_id=store.model_entry(ids["mixture"]).dataset_id,
    )
    with pytest.raises(ToolError, match="no recipe to export"):
        reg.call("export_code", {"model_id": manual.id})
    bare = store.add_model(store.load_model(ids["mixture"]))
    with pytest.raises(ToolError, match="no dataset and schema"):
        reg.call("export_code", {"model_id": bare.id})


def test_aliased_result_shows_tokens_but_the_file_has_real_names(
    tmp_path: Path,
) -> None:
    store, reg = _session(tmp_path, privacy="aliased")
    ds, sch = _prepare(reg, MALWARE, ["user_id"])
    token = PrivacyFilter(store).aliases.columns
    sch_id = sch
    mid = reg.call(
        "fit_model",
        {
            "dataset_id": ds,
            "schema_id": sch_id,
            "structure": "mixture",
            "k": 2,
            "seed": 1,
            "restarts": 1,
            "max_its": 15,
        },
    ).data["model_id"]
    out = reg.call("export_code", {"model_id": mid}).data
    assert out["privacy"] == "aliased"
    assert "packet_size" not in out["code"] and token["packet_size"] in out["code"]
    on_disk = Path(out["path"]).read_text(encoding="utf-8")
    assert "packet_size" in on_disk and token["packet_size"] not in on_disk
    # the alias map round-trips: resolving the shared code gives the file back
    assert PrivacyFilter(store).resolve(out["code"]) == on_disk
    # and the real-name script on disk still reproduces the model
    assert _run(out["path"])["train_ll"] == store.model_entry(mid).scores["train_ll"]


# ---------------------------------------------------- searched models (#370)
def _searched(
    tmp_path: Path,
    case: str,
    privacy: Optional[str] = None,
    family: Optional[Dict[str, str]] = None,
    **steer: Any,
) -> Any:
    """Run a search on a synthetic case; return the store, registry and result.

    ``family`` sets a starting family per field (a deliberately wrong one makes
    the search swap it).
    """
    store, reg = _session(tmp_path, privacy)
    data = make_case(case, seed=0)
    path = tmp_path / f"{case}.csv"
    pd.DataFrame(data.train, columns=data.field_names).to_csv(path, index=False)
    ds = reg.call("load_table", {"path": str(path)}).data["dataset_id"]
    sch = reg.call("propose_schema", {"dataset_id": ds}).data["schema_id"]
    if family:
        edits = [{"field": f, "family": v} for f, v in family.items()]
        sch = reg.call("update_schema", {"schema_id": sch, "edits": edits}).data
        sch = sch["schema_id"]
    args = {"dataset_id": ds, "schema_id": sch, "max_fits": 12, "seed": 1, **steer}
    return store, reg, reg.call("run_structure_search", args).data


def _assert_reproduced(store: Any, reg: Any, result: Any) -> Dict[str, Any]:
    out = reg.call("export_code", {"model_id": result["model_id"]}).data
    report = _run(out["path"])
    scores = store.model_entry(result["model_id"]).scores
    assert report["model_id"] == result["model_id"]
    assert report["seed"] == store.model_entry(result["model_id"]).seed
    assert report["train_ll"] == scores["train_ll"]  # exact, not approximate
    assert report["search_score"] == scores["search_score"]
    assert report["heldout_ll"] is None
    assert out["expected"] == {
        "train_ll": scores["train_ll"],
        "heldout_ll": None,
        "search_score": scores["search_score"],
    }
    return dict(out)


def test_script_reproduces_a_searched_model_with_a_block(tmp_path: Path) -> None:
    """Acceptance (#370): the printed values match the stored ones, with blocks."""
    store, reg, result = _searched(tmp_path, "dependent_fields")
    assert "GaussianBlock" in result["structure"]
    out = _assert_reproduced(store, reg, result)
    assert "fit_candidate" in out["code"] and "SEARCH_SEED = 1" in out["code"]


def test_script_uses_the_winning_schema_not_the_starting_one(tmp_path: Path) -> None:
    store, reg, result = _searched(
        tmp_path, "wrong_family", family={"amount": "Exponential"}
    )
    entry = store.model_entry(result["model_id"])
    start = store.load_schema(entry.fit_config["start_schema_id"]).to_dict()
    won = store.load_schema(entry.schema_id).to_dict()
    assert start != won  # the search swapped a family
    out = _assert_reproduced(store, reg, result)
    assert '"family": "LogGaussian"' in out["code"]
    assert '"family": "Exponential"' not in out["code"]


@pytest.mark.parametrize("objective", ["bic", "aic"])
def test_script_reproduces_an_information_criterion_search(
    tmp_path: Path, objective: str
) -> None:
    store, reg, result = _searched(tmp_path, "planted_k", objective=objective)
    out = _assert_reproduced(store, reg, result)
    assert f'OBJECTIVE = "{objective}"' in out["code"]


def test_searched_export_is_deterministic_and_lint_clean(tmp_path: Path) -> None:
    store, reg, result = _searched(tmp_path, "dependent_fields")
    first = reg.call("export_code", {"model_id": result["model_id"]}).data
    again = reg.call("export_code", {"model_id": result["model_id"]}).data
    assert first["sha256"] == again["sha256"]
    script = tmp_path / "check_search.py"
    script.write_text(first["code"], encoding="utf-8")
    for args in (
        ["-m", "black", "--check", "--config", str(ROOT / "pyproject.toml")],
        ["-m", "isort", "--check", "--settings-path", str(ROOT)],
        ["-m", "pylint", "--rcfile", str(ROOT / ".pylintrc"), "--fail-under=10"],
        ["-m", "mypy", "--config-file", str(ROOT / "pyproject.toml")],
        ["-m", "pydocstyle", "--config", str(ROOT / "pyproject.toml")],
    ):
        done = subprocess.run(
            [sys.executable, *args, str(script)],
            capture_output=True,
            text=True,
            cwd=ROOT,
            check=False,
        )
        assert done.returncode == 0, f"{args[1]}:\n{done.stdout}{done.stderr}"
    assert store.model_entry(result["model_id"]).fit_config["stage"] == "search"


def test_searched_export_from_the_session_pickle(tmp_path: Path) -> None:
    store, reg, result = _searched(tmp_path, "dependent_fields")
    (tmp_path / "dependent_fields.csv").unlink()
    out = _assert_reproduced(store, reg, result)
    assert "pd.read_pickle" in out["code"]


def test_aliased_searched_code_hides_names_and_the_file_has_them(
    tmp_path: Path,
) -> None:
    store, reg, result = _searched(tmp_path, "dependent_fields", "aliased")
    tokens = PrivacyFilter(store).aliases.columns
    out = reg.call("export_code", {"model_id": result["model_id"]}).data
    assert '"cat"' not in out["code"] and tokens["cat"] in out["code"]
    on_disk = Path(out["path"]).read_text(encoding="utf-8")
    assert '"cat"' in on_disk and PrivacyFilter(store).resolve(out["code"]) == on_disk


def test_a_refit_stage_winner_is_refused_with_the_cause(tmp_path: Path) -> None:
    store, reg, result = _searched(tmp_path, "dependent_fields")
    entry = store.model_entry(result["model_id"])
    refit = store.add_model(
        store.load_model(entry.id),
        seed=entry.seed,
        scores=entry.scores,
        schema_id=entry.schema_id,
        dataset_id=entry.dataset_id,
        fit_config={**entry.fit_config, "stage": "refit"},
    )
    with pytest.raises(ToolError, match="warm start") as err:
        reg.call("export_code", {"model_id": refit.id})
    assert result["report_id"] in str(err.value)
