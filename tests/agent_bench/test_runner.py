"""Tests for the suite runner (#237): the fast subset runs in CI."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from tests.agent_bench.runner import METHODS, run_suite, to_markdown, write_table

FAST = ("planted_k", "group_weights", "redundant_field")


def test_baseline_runs_and_writes_table(tmp_path: Path) -> None:
    """get_dpm_mixture runs on the fast subset and a table is written."""
    assert "get_dpm_mixture" in METHODS
    rows = run_suite(FAST, seeds=(0,))
    assert [r.case for r in rows] == list(FAST)
    for r in rows:
        assert np.isfinite(r.heldout_ll) and -1.0 <= r.ari <= 1.0
        assert 0.0 <= r.structure <= 1.0 and r.seconds < 30
    md, csv_path = write_table(rows, tmp_path)
    assert "| case | method |" in md.read_text(encoding="utf-8")
    assert len(csv_path.read_text(encoding="utf-8").splitlines()) == len(rows) + 1


def test_baseline_recovers_clean_planted_k() -> None:
    """On a clean planted case the baseline finds K and the clusters."""
    row = run_suite(("planted_k",), seeds=(0,))[0]
    assert row.k_exact and row.ari > 0.9


def test_same_seed_same_table() -> None:
    """Re-running with the same seed reproduces every number but the time."""

    def table() -> str:
        rows = run_suite(FAST[:2], seeds=(1,))
        return to_markdown([replace(r, seconds=0.0) for r in rows])

    assert table() == table()
