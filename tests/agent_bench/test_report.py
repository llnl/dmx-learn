"""Tests for the baseline report (#238)."""

from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from tests.agent_bench.report import headline, main, summarize
from tests.agent_bench.runner import Method, Row, dpm_baseline


def _row(case: str, method: str, seed: int, ll: float) -> Row:
    return Row(case, method, seed, 2, 2, ll, 0.9, 1.0, True, 0.1)


def _rows(search: List[float], other: List[float]) -> List[Row]:
    rows = []
    for i, (a, b) in enumerate(zip(search, other)):
        case = f"c{i // 2}"
        rows += [
            _row(case, "structure_search", i % 2, a),
            _row(case, "stepmix", i % 2, b),
        ]
    return rows


def test_headline_all_wins() -> None:
    """Every run won: the claim is supported and the counts are stated."""
    s = summarize(_rows([1.0] * 4, [0.0] * 4))
    text = headline(s)
    assert s.supported and "SUPPORTED" in text and "NOT" not in text
    assert "4 of 4 runs (100%)" in text and "stepmix: 4 of 4" in text


def test_headline_no_wins() -> None:
    """No run won: the report says the claim is not supported."""
    s = summarize(_rows([0.0] * 4, [1.0] * 4))
    text = headline(s)
    assert not s.supported and "NOT SUPPORTED" in text
    assert "0 of 4 runs (0%)" in text


def test_headline_mixed_needs_majority_of_cases() -> None:
    """A win in one of two cases is not most cases; ties are not wins."""
    s = summarize(_rows([1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]))
    assert (s.wins, s.runs, s.cases_won) == (2, 4, 1) and not s.supported
    tie = summarize(_rows([1.0] * 4, [1.0] * 4))
    assert tie.wins == 0


def test_report_regenerates_from_one_command(tmp_path: Path) -> None:
    """``main`` writes the report; a rerun gives the same Markdown."""
    stub: Dict[str, Method] = {
        "structure_search": dpm_baseline,
        "stepmix": lambda case, seed: replace(dpm_baseline(case, seed), k=case.truth.k),
    }
    out = tmp_path / "out"
    assert main(["--fast", "--out", str(out)], methods=stub) == 0
    first = (out / "baselines.md").read_text(encoding="utf-8")
    assert (out / "baselines.csv").exists()
    assert "**Claim (" in first and "How the numbers are comparable" in first
    assert main(["--fast", "--out", str(out)], methods=stub) == 0
    assert (out / "baselines.md").read_text(encoding="utf-8") == first
