"""Tests for the suite runner (#237): the fast subset runs in CI."""

from dataclasses import replace
from pathlib import Path
from typing import Dict

import numpy as np

from tests.agent_bench.runner import (
    METHODS,
    Method,
    dpm_baseline,
    run_suite,
    to_markdown,
    write_table,
)

FAST = ("planted_k", "group_weights", "redundant_field")
DPM: Dict[str, Method] = {"get_dpm_mixture": dpm_baseline}


def test_baseline_runs_and_writes_table(tmp_path: Path) -> None:
    """get_dpm_mixture runs on the fast subset and a table is written."""
    assert "get_dpm_mixture" in METHODS
    rows = run_suite(FAST, seeds=(0,), methods=DPM)
    assert [r.case for r in rows] == list(FAST)
    for r in rows:
        assert np.isfinite(r.heldout_ll) and -1.0 <= r.ari <= 1.0
        assert 0.0 <= r.structure <= 1.0 and r.seconds < 30
    md, csv_path = write_table(rows, tmp_path)
    assert "| case | method |" in md.read_text(encoding="utf-8")
    assert len(csv_path.read_text(encoding="utf-8").splitlines()) == len(rows) + 1


def test_baseline_recovers_clean_planted_k() -> None:
    """On a clean planted case the baseline finds K and the clusters."""
    row = run_suite(("planted_k",), seeds=(0,), methods=DPM)[0]
    assert row.k_exact and row.ari > 0.9


def test_same_seed_same_table() -> None:
    """Re-running with the same seed reproduces every number but the time."""

    def table() -> str:
        rows = run_suite(FAST[:2], seeds=(1,), methods=METHODS)
        return to_markdown([replace(r, seconds=0.0) for r in rows])

    assert table() == table()


def test_search_row_runs_and_recovers_structure() -> None:
    """The structure search is a registered method and fills every column."""
    assert "structure_search" in METHODS
    rows = run_suite(
        FAST, seeds=(0,), methods={"structure_search": METHODS["structure_search"]}
    )
    assert [r.case for r in rows] == list(FAST)
    by_case = {r.case: r for r in rows}
    for r in rows:
        assert np.isfinite(r.heldout_ll) and r.seconds < 30
        assert 0.0 <= r.structure <= 1.0
    assert by_case["planted_k"].k_exact and by_case["planted_k"].ari > 0.9
    assert by_case["redundant_field"].k_exact
    assert by_case["group_weights"].k_exact


def test_search_matches_or_beats_baseline_on_held_out_ll_here() -> None:
    """On the planted-K case the search is not worse than the DPM baseline."""
    both = run_suite(("planted_k",), seeds=(0,), methods=METHODS)
    ll = {r.method: r.heldout_ll for r in both}
    assert ll["structure_search"] >= ll["get_dpm_mixture"] - 0.05
