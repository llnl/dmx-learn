"""Tests for SearchReport (#235)."""

import json
import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

from dmx.search import (
    Candidate,
    Composite,
    Keyed,
    Mixture,
    Move,
    SearchReport,
    SearchResult,
    SearchSteering,
    node_label,
    structure_search,
)
from dmx.search.report import REPORT_VERSION
from dmx.tabular import Schema, Table
from tests.agent_bench.generators import make_case

SNAPSHOT = Path(__file__).parent / "snapshots" / "search_report.md"


def _schemas() -> Tuple[Schema, Schema]:
    rng = np.random.RandomState(0)
    table = Table(
        pd.DataFrame(
            {
                "amount": np.exp(rng.normal(size=60)),
                "color": rng.choice(["a", "b", "c"], size=60),
            }
        )
    )
    plain = table.infer_schema()
    plain.set_role("amount", "continuous").set_family("amount", "Gaussian")
    swapped = Schema(plain.fields)
    swapped.set_role("amount", "positive_continuous")
    swapped.set_family("amount", "LogGaussian")
    return plain, swapped


def _cand(
    cid: int,
    parent: Optional[int],
    node: Any,
    schema: Schema,
    score: float,
    spread: float,
    params: int,
    move: Optional[Move] = None,
    **extra: Any,
) -> Candidate:
    sizes = (20, 20, 20)
    folds = tuple((score + d) * n for d, n in zip((-spread, 0.0, spread), sizes))
    base: Dict[str, Any] = {
        "id": cid,
        "parent": parent,
        "depth": 0 if parent is None else 1,
        "stage": "search",
        "node": node,
        "schema": schema,
        "move": move,
        "score": score,
        "fold_lls": folds,
        "fold_sizes": sizes,
        "num_params": params,
        "seed": 100 + cid,
    }
    base.update(extra)
    return Candidate(**base)


def _result(**changes: Any) -> SearchResult:
    """A fixed search: a K=4 root, two swaps, one K change and a failure."""
    plain, swapped = _schemas()
    swap_trigger = {
        "diagnostic": "field_diagnostics",
        "field": "amount",
        "from": "Gaussian",
        "to": "LogGaussian",
        "gain": 0.7369,
        "z": 14.91,
    }

    def swap(node: Any) -> Move:
        return Move(
            "swap_family",
            "Swap 'amount' from Gaussian to LogGaussian.",
            node,
            swapped,
            swap_trigger,
        )

    k4, k8 = Mixture(Composite(), 4), Mixture(Composite(), 8)
    cands = (
        _cand(0, None, Composite(), plain, -4.5, 0.10, 4),
        _cand(1, None, k4, plain, -3.80, 0.08, 19),
        _cand(2, None, k8, plain, -3.79, 0.10, 39),
        _cand(3, 1, k4, swapped, -3.7256, 0.07, 19, swap(k4)),
        _cand(4, 2, k8, swapped, -3.7000, 0.07, 39, swap(k8)),
        _cand(
            5,
            4,
            Mixture(Composite(), 6),
            swapped,
            -3.71,
            0.07,
            29,
            Move(
                "change_k",
                "Change K from 8 to 6.",
                Mixture(Composite(), 6),
                swapped,
                {
                    "diagnostic": "component_health",
                    "empty": [2, 4],
                    "duplicates": [[6, 7, 0.9822]],
                },
            ),
        ),
        Candidate(
            id=6,
            parent=3,
            depth=2,
            stage="search",
            node=Keyed(k4, "color", ("a", "b", "c")),
            schema=swapped,
            move=Move(
                "keyed_sharing",
                "Share components across `color` groups.",
                Keyed(k4, "color", ("a", "b", "c")),
                swapped,
                {"diagnostic": "component_health", "group_divergence": 0.245},
            ),
            status="unscorable",
            reason="group_key needs\nat least two levels",
            seed=106,
        ),
    )
    values: Dict[str, Any] = {
        "candidates": cands,
        "best_id": 3,
        "seed": 7,
        "steering": SearchSteering(max_fits=40),
        "n_rows": 60,
        "n_search_rows": 60,
        "subsampled": False,
        "fits": 7,
        "seconds": 1.5,
        "stopped_by": "converged",
        "skipped": ((3, "tree_edge", "fields are not integer coded"),),
    }
    values.update(changes)
    return SearchResult(**values)


def test_markdown_snapshot() -> None:
    """Acceptance: the report of a fixed search is readable and complete."""
    text = SearchReport.from_result(_result()).to_markdown()
    if os.environ.get("UPDATE_SNAPSHOTS") == "1":
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(text, encoding="utf-8")
    assert text == SNAPSHOT.read_text(encoding="utf-8")


def test_snapshot_content_is_complete() -> None:
    """Every candidate, move, trigger, the seed and the rule are in the text."""
    report = SearchReport.from_result(_result())
    text = report.to_markdown()
    assert text.startswith("# Structure search report")
    assert "Seed 7." in text
    for cid in range(7):
        assert f"**#{cid}**" in text
    assert "diagnostic: field_diagnostics" in text and "z=14.9" in text
    assert "diagnostic: component_health" in text
    assert "one-standard-error rule" in text
    assert "skipped move `tree_edge`" in text
    assert "could not be scored" in text and "group_key needs at least" in text
    assert "a, b, c" not in text and "groups=3" in text  # no data values
    assert "seconds" not in text.lower()  # stable text


def test_leaderboard_is_ranked_with_intervals() -> None:
    """Rows are best first; the interval brackets the score and uses a t value."""
    report = SearchReport.from_result(_result())
    rows = report.leaderboard
    assert [r.rank for r in rows] == list(range(1, 7))
    assert [r.id for r in rows] == [4, 5, 3, 2, 1, 0]
    assert 6 not in [r.id for r in rows]  # unscorable
    for r in rows:
        assert r.ci_low < r.score < r.ci_high
        assert r.se > 0
    top = rows[0]
    # three folds: t(0.975, 2) = 4.3027
    assert (top.ci_high - top.ci_low) / 2 == pytest.approx(4.302653 * top.se, rel=1e-5)
    wide = SearchReport.from_result(_result(), ci_level=0.5)
    assert wide.leaderboard[0].ci_high - wide.leaderboard[0].ci_low < (
        top.ci_high - top.ci_low
    )
    frame = report.to_frame()
    assert list(frame["id"]) == [4, 5, 3, 2, 1, 0]
    with pytest.raises(ValueError, match="ci_level"):
        SearchReport.from_result(_result(), ci_level=1.0)


def test_one_se_rule_is_explained() -> None:
    """Candidate 3 is selected over the top-scoring 4 and the text says why."""
    report = SearchReport.from_result(_result())
    assert report.best_id == 3 and report.path == (1, 3)
    by_id = {r.id: r for r in report.leaderboard}
    assert by_id[3].selected and not by_id[4].selected
    assert by_id[3].within_1se and by_id[4].within_1se and not by_id[2].within_1se
    text = " ".join(report.rationale)
    assert "Candidate 4" in text and "fewer parameters" in text
    assert "amount=LogGaussian" in text


def test_top_score_selected_has_no_rule_text() -> None:
    """When the selected candidate is the top one, the rule is not invoked."""
    report = SearchReport.from_result(_result(best_id=4))
    assert "highest score on the leaderboard" in " ".join(report.rationale)
    assert "one-standard-error" not in " ".join(report.rationale)


def test_lineage_tree_links_move_and_trigger() -> None:
    """Children sit under their parent, with the move and the diagnostic."""
    report = SearchReport.from_result(_result())
    roots = {n.id: n for n in report.lineage}
    assert sorted(roots) == [0, 1, 2]
    swap = roots[1].children[0]
    assert swap.id == 3 and swap.move == "swap_family"
    assert swap.trigger["diagnostic"] == "field_diagnostics"
    assert swap.delta == pytest.approx(-3.7256 - -3.80)
    assert swap.on_selected_path and swap.selected
    assert swap.families == {"amount": "LogGaussian"}
    assert swap.skipped == (("tree_edge", "fields are not integer coded"),)
    failed = swap.children[0]
    assert failed.status == "unscorable" and math.isnan(failed.score)
    assert math.isnan(failed.delta) and "two levels" in failed.reason
    assert not roots[2].on_selected_path
    ids: List[int] = []

    def walk(n: Any) -> None:
        ids.append(n.id)
        for c in n.children:
            walk(c)

    for r in report.lineage:
        walk(r)
    assert sorted(ids) == list(range(7))  # every candidate is in the tree


def test_json_is_valid_versioned_and_has_no_nan() -> None:
    """The JSON parses under a strict reader and carries the version and seed."""
    report = SearchReport.from_result(_result())
    text = report.to_json()
    data = json.loads(text, parse_constant=_reject)
    assert data["version"] == REPORT_VERSION == "dmx.search.report/1"
    assert data["seed"] == 7 and data["best_id"] == 3 and data["seconds"] == 1.5
    assert data["steering"]["max_fits"] == 40
    assert data["lineage"][1]["children"][0]["children"][0]["score"] is None
    assert data["comparable"] is True
    assert json.loads(report.to_json(indent=None)) == data


def _reject(token: str) -> Any:
    raise AssertionError(f"JSON holds {token}")


def test_warnings_and_comparable_flag() -> None:
    """A mixed field set marks the ranking not comparable, in the text itself."""
    result = _result()
    narrow = replace(
        result.candidates[2], node=Mixture(Composite(("color",)), 8), parent=None
    )
    mixed = replace(
        result, candidates=result.candidates[:2] + (narrow,) + result.candidates[3:]
    )
    report = SearchReport.from_result(mixed)
    assert not report.comparable
    text = report.to_markdown()
    assert "**Not comparable:**" in text
    assert "different sets of fields" in text
    clean = SearchReport.from_result(_result())
    assert clean.comparable and "Not comparable" not in clean.to_markdown()


def test_one_fold_and_information_criteria_have_no_interval() -> None:
    """Without two folds, or with a criterion objective, the interval is n/a."""
    result = _result()
    single = tuple(
        replace(c, fold_lls=c.fold_lls[:1], fold_sizes=c.fold_sizes[:1])
        for c in result.candidates
    )
    report = SearchReport.from_result(replace(result, candidates=single))
    assert all(math.isnan(r.ci_low) for r in report.leaderboard)
    assert "n/a" in report.to_markdown()
    bic = replace(result, steering=SearchSteering(objective="bic"))
    rep = SearchReport.from_result(bic)
    assert all(math.isnan(r.ci_low) and not r.within_1se for r in rep.leaderboard)
    assert "Objective: bic" in rep.to_markdown()
    assert "one-standard-error" not in " ".join(rep.rationale)


def test_subsampled_search_lists_refits_and_warns() -> None:
    """After a subsample the leaderboard is the refits, and the text says so."""
    result = _result()
    refit = replace(result.candidates[3], id=7, parent=3, stage="refit", move=None)
    sub = replace(
        result,
        candidates=result.candidates + (refit,),
        best_id=7,
        subsampled=True,
        n_rows=600,
        fits=7,
    )
    report = SearchReport.from_result(sub)
    assert [r.id for r in report.leaderboard] == [7]
    text = report.to_markdown()
    assert "searched on a subsample of 60" in text
    assert "not comparable with them" in text
    assert "(refit on all rows)" in text
    assert report.path == (1, 3, 7)


def test_budget_stop_is_a_warning() -> None:
    """A search cut by a budget says a better structure may exist."""
    report = SearchReport.from_result(_result(stopped_by="max_fits"))
    assert any("before it converged" in w for w in report.warnings)


def test_node_label_omits_group_values() -> None:
    """Labels show structure only; group labels are counted, not listed."""
    node = Keyed(Mixture(Composite(("a", "b")), 3), "g", ("x", "y"))
    assert node_label(node) == (
        "Keyed(group_field=g, groups=2, key=comps, "
        "Mixture(k=3, Composite(fields=[a, b])))"
    )
    assert node_label(Composite()) == "Composite"


@pytest.mark.parametrize("name", ["wrong_family"])
def test_real_search_report_is_complete_and_repeatable(name: str) -> None:
    """On a #237 case, every candidate is accounted for and reruns are equal."""
    case = make_case(name, seed=0)
    table = Table(pd.DataFrame(case.train, columns=list(case.field_names)))
    schema = table.infer_schema()
    schema.set_role("amount", "continuous").set_family("amount", "Gaussian")
    steering = SearchSteering(max_fits=8)
    result = structure_search(table, schema, seed=1, steering=steering)
    report = SearchReport.from_result(result)
    again = SearchReport.from_result(
        structure_search(table, schema, seed=1, steering=steering)
    )
    assert report.to_markdown() == again.to_markdown()
    assert report.to_dict()["leaderboard"] == again.to_dict()["leaderboard"]
    assert report.seed == 1 and "Seed 1." in report.to_markdown()
    assert sum(1 for r in report.leaderboard if r.selected) == 1
    assert report.best_id == result.best_id
    assert [r.score for r in report.leaderboard] == sorted(
        (r.score for r in report.leaderboard), reverse=True
    )
    shown = _ids(report.lineage)
    assert sorted(shown) == [c.id for c in result.candidates]
    for node in _walk(report.lineage):
        if node.move is not None:
            assert node.trigger.get("diagnostic")
            assert node.description
    json.loads(report.to_json(), parse_constant=_reject)


def _walk(nodes: Any) -> List[Any]:
    out: List[Any] = []
    for n in nodes:
        out.append(n)
        out += _walk(n.children)
    return out


def _ids(nodes: Any) -> List[int]:
    return [n.id for n in _walk(nodes)]
