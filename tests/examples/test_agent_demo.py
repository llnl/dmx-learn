"""Check the "bring your own CSV" demo dataset (``examples/agent_demo``)."""

import json
import subprocess
import sys
import warnings
from math import comb
from pathlib import Path
from typing import Any, Dict, Iterator, List

import numpy as np
import pandas as pd
import pytest

from dmx.agent import Session
from dmx.tabular import infer_schema

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "examples" / "agent_demo" / "make_helpdesk.py"
DATA = ROOT / "data" / "helpdesk"
CSV = DATA / "helpdesk.csv"
KEY = DATA / "answer_key.csv"

EXPECTED_ROLES: Dict[str, str] = {
    "ticket_id": "id",
    "user_name": "id",
    "opened_at": "datetime",
    "priority": "categorical",
    "escalated": "binary",
    "reopen_count": "count",
    "resolution_hours": "positive_continuous",
    "csat_delta": "continuous",
    "tags": "set",
    "steps": "sequence",
    "description": "text_bag",
    "department": "categorical",
    "site": "ignored",
    "legacy_code": "ignored",
}
ARI_THRESHOLD = 0.8


@pytest.fixture(autouse=True)
def _quiet_numpy() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # log(0) in a Markov chain
        yield


def adjusted_rand_index(truth: List[Any], found: List[Any]) -> float:
    """Adjusted Rand index of two labelings (Hubert and Arabie, 1985)."""
    table = pd.crosstab(np.asarray(truth), np.asarray(found)).to_numpy()
    n = int(table.sum())
    pairs = sum(comb(int(v), 2) for v in table.ravel())
    rows = sum(comb(int(v), 2) for v in table.sum(axis=1))
    cols = sum(comb(int(v), 2) for v in table.sum(axis=0))
    expected = rows * cols / comb(n, 2)
    return float((pairs - expected) / ((rows + cols) / 2 - expected))


def test_adjusted_rand_index_helper() -> None:
    assert adjusted_rand_index([0, 0, 1, 1], [5, 5, 7, 7]) == 1.0
    assert adjusted_rand_index([0, 0, 1, 1], [0, 1, 0, 1]) < 0.0


def test_generator_reproduces_the_committed_files(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(GENERATOR), "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "seed=2026" in result.stdout  # the seed is reported
    for name in ("helpdesk.csv", "answer_key.csv"):
        assert (tmp_path / name).read_bytes() == (DATA / name).read_bytes(), name


def test_the_table_does_not_contain_the_true_type() -> None:
    table = pd.read_csv(CSV)
    key = pd.read_csv(KEY)
    assert "true_type" not in table.columns
    assert list(key.columns) == ["ticket_id", "true_type"]
    assert key["ticket_id"].tolist() == table["ticket_id"].tolist()
    assert len(table) == 2500 and key["true_type"].nunique() == 4


def test_every_column_gets_its_expected_role() -> None:
    schema = infer_schema(pd.read_csv(CSV))
    roles = {f.name: f.role.value for f in schema.fields}
    assert roles == EXPECTED_ROLES
    optional = {f.name for f in schema.fields if f.optional}
    assert optional == {"department", "legacy_code"}
    by_name = {f.name: f for f in schema.fields}
    assert by_name["tags"].options["delimiter"] == "|"
    assert by_name["steps"].options["delimiter"] == ","


def test_session_fit_beats_the_baseline_and_recovers_the_planted_types(
    tmp_path: Path,
) -> None:
    session = Session(tmp_path / "s", data_roots=[DATA])
    ds = session.load_table(path=str(CSV))["dataset_id"]
    proposal = session.propose_schema(dataset_id=ds)
    reasons = {f["name"]: f["reason"] for f in proposal["fields"]}
    assert "every value is missing" in reasons["legacy_code"]
    edit = [{"field": "user_name", "sensitive": True}]
    schema = session.update_schema(schema_id=proposal["schema_id"], edits=edit)
    assert schema["parent_schema_id"] == proposal["schema_id"]
    fit = {"dataset_id": ds, "schema_id": schema["schema_id"], "seed": 1}
    base = session.fit_model(structure="composite", **fit)
    mix = session.fit_model(structure="mixture", k=4, **fit)
    for model in (base, mix):
        assert np.isfinite(model["scores"]["heldout_ll_per_obs"])
    assert mix["scores"]["heldout_ll_per_obs"] > base["scores"]["heldout_ll_per_obs"]
    board = session.compare_models(model_ids=[base["model_id"], mix["model_id"]])
    assert board["comparable"] is True
    assert board["leaderboard"][0]["model_id"] == mix["model_id"]

    store = session.store
    entry = store.model_entry(mix["model_id"])
    model = store.load_model(mix["model_id"])
    records = store.load_dataset(ds).to_records(
        store.load_schema(entry.schema_id or "")
    )
    posterior = np.asarray(
        model.seq_posterior(model.dist_to_encoder().seq_encode(records))
    )
    truth = pd.read_csv(KEY)["true_type"].tolist()
    found = np.argmax(posterior, axis=1).tolist()
    assert adjusted_rand_index(truth, found) > ARI_THRESHOLD
    assert len(found) == 2500


def test_dayofweek_edit_switches_the_timestamp_to_a_categorical(
    tmp_path: Path,
) -> None:
    session = Session(tmp_path / "s", data_roots=[DATA])
    ds = session.load_table(path=str(CSV))["dataset_id"]
    schema = session.propose_schema(dataset_id=ds)["schema_id"]
    edits = [
        {"field": "user_name", "sensitive": True},
        {"field": "opened_at", "family": "Categorical"},
    ]
    schema = session.update_schema(schema_id=schema, edits=edits)["schema_id"]
    mix = session.fit_model(
        dataset_id=ds, schema_id=schema, structure="mixture", k=4, seed=1
    )
    assert np.isfinite(mix["scores"]["heldout_ll_per_obs"])
    records = session.store.load_dataset(ds).to_records(
        session.store.load_schema(schema)
    )
    assert {r[0] for r in records} <= set(range(7))  # opened_at is first


def test_the_scripted_conversation_expects_the_inferred_roles() -> None:
    config = json.loads(
        (ROOT / "_benchmarks" / "mvp_eval" / "conversations.json").read_text()
    )
    conv = next(c for c in config["conversations"] if c["id"] == "helpdesk")
    assert conv["dataset"] == "data/helpdesk/helpdesk.csv"
    assert set(conv["expected_fields"]) == set(EXPECTED_ROLES)
    for name, want in conv["expected_fields"].items():
        if want["modeled"]:
            assert want["roles"] == [EXPECTED_ROLES[name]], name
        else:
            assert EXPECTED_ROLES[name] in ("id", "ignored"), name
