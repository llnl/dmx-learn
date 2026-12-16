"""Tests for the deterministic beam search driver (#234)."""

import json
from typing import Any, Dict, List, Tuple

import pandas as pd
import pytest

import dmx.search.beam as beam_module
from dmx.search import (
    Blocks,
    Composite,
    Keyed,
    Mixture,
    SearchResult,
    SearchSteering,
    structure_search,
)
from dmx.tabular import Schema, Table
from dmx.utils.progress import ProgressEvent
from tests.agent_bench.generators import Case, make_case

SEED = 1


def _prepare(name: str, seed: int = 0) -> Tuple[Case, Table, Schema]:
    case = make_case(name, seed=seed)
    table = Table(pd.DataFrame(case.train, columns=list(case.field_names)))
    schema = table.infer_schema()
    if name == "wrong_family":  # start from the wrong family on purpose
        schema.set_role("amount", "continuous").set_family("amount", "Gaussian")
    if name == "group_weights":
        schema.set_role("group", "group_key")
    return case, table, schema


def _path(result: SearchResult) -> List[Tuple[Any, ...]]:
    return [
        (
            c.parent,
            c.depth,
            c.stage,
            c.node.to_json(indent=None),
            c.move.kind if c.move else None,
            c.seed,
            c.score,
            c.fold_lls,
        )
        for c in result.candidates
    ]


def _ks(node: Any) -> List[int]:
    return [
        int(k)
        for k in json.dumps(node.to_dict()).split('"k": ')[1:]
        for k in [k.split("}")[0].split(",")[0]]
    ]


def test_same_seed_same_path() -> None:
    """Acceptance: the same seed gives the same candidates, scores and winner."""
    _, table, schema = _prepare("redundant_field")
    first = structure_search(table, schema, seed=SEED)
    second = structure_search(table, schema, seed=SEED)
    assert _path(first) == _path(second)
    assert first.best_id == second.best_id
    assert first.seed == second.seed == SEED


def test_seed_is_reported_and_drawn_when_missing() -> None:
    """The seed is on the result and in a start event; ``None`` draws one."""
    _, table, schema = _prepare("planted_k")
    events: List[ProgressEvent] = []
    steering = SearchSteering(max_fits=2)
    result = structure_search(
        table, schema, seed=None, steering=steering, progress_callback=events.append
    )
    starts = [e for e in events if e.event == "start"]
    assert len(starts) == 1 and starts[0].metrics["seed"] == result.seed
    repeat = structure_search(table, schema, seed=result.seed, steering=steering)
    assert _path(repeat) == _path(result)


def test_verbose_false_writes_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    """The library prints only when ``verbose=True`` asks for progress lines."""
    _, table, schema = _prepare("planted_k")
    steering = SearchSteering(max_fits=2)
    structure_search(table, schema, seed=SEED, steering=steering)
    assert capsys.readouterr().out == ""
    structure_search(table, schema, seed=SEED, steering=steering, verbose=True)
    assert "candidate 0" in capsys.readouterr().out


def test_max_fits_budget_is_respected() -> None:
    """Acceptance: at most ``max_fits`` candidates are fitted."""
    _, table, schema = _prepare("planted_k")
    full = structure_search(table, schema, seed=SEED)
    assert full.fits > 6 and full.stopped_by == "converged"
    for budget in (1, 4, 6):
        result = structure_search(
            table, schema, seed=SEED, steering=SearchSteering(max_fits=budget)
        )
        assert result.fits == budget == len(result.candidates)
        assert result.stopped_by == "max_fits"
        assert result.best.status == "scored"


def test_time_budget_is_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Acceptance: a spent time budget ends the search and says so."""
    ticks = iter(range(1000))
    monkeypatch.setattr(beam_module.time, "perf_counter", lambda: float(next(ticks)))
    _, table, schema = _prepare("planted_k")
    result = structure_search(
        table, schema, seed=SEED, steering=SearchSteering(time_budget=6.5)
    )
    assert result.stopped_by == "time"
    assert 1 <= result.fits < 10


def test_depth_and_beam_width_are_respected() -> None:
    """``max_depth`` bounds the moves from a root; ``beam_width`` the expansions."""
    _, table, schema = _prepare("planted_k")
    roots = structure_search(
        table, schema, seed=SEED, steering=SearchSteering(max_depth=0)
    )
    assert roots.stopped_by == "max_depth"
    assert all(c.parent is None and c.depth == 0 for c in roots.candidates)
    assert len(roots.candidates) == 4  # independence plus K = 2, 4, 8

    one = structure_search(
        table,
        schema,
        seed=SEED,
        steering=SearchSteering(max_depth=1, beam_width=1),
    )
    parents = {c.parent for c in one.candidates if c.depth == 1}
    assert len(parents) == 1 and max(c.depth for c in one.candidates) == 1


def test_steering_forbid_k_range_and_start_nodes() -> None:
    """Forbidden kinds are absent, K stays in range, start nodes are roots."""
    _, table, schema = _prepare("redundant_field")
    pinned = Blocks((Mixture(Composite(("x", "cat")), 3), Composite(("noise",))))
    steering = SearchSteering(
        forbid=("drop_field",), k_range=(3, 5), start_nodes=(pinned,)
    )
    result = structure_search(table, schema, seed=SEED, steering=steering)
    assert "drop_field" not in {c.move.kind for c in result.candidates if c.move}
    for c in result.candidates:
        for k in _ks(c.node):
            assert 3 <= k <= 5
    roots = [c for c in result.candidates if c.parent is None]
    assert any(c.node == pinned for c in roots)
    assert result.best.node == pinned  # the planted structure, pinned, wins


def test_fixed_families_are_never_swapped() -> None:
    """A fixed family is applied at the roots and kept."""
    _, table, schema = _prepare("wrong_family")
    steering = SearchSteering(fixed_families={"amount": "Gaussian"})
    result = structure_search(table, schema, seed=SEED, steering=steering)
    assert all(c.schema["amount"].family == "Gaussian" for c in result.candidates)
    assert "swap_family" not in {c.move.kind for c in result.candidates if c.move}


@pytest.mark.parametrize("seed", [0, 1])
def test_recovers_planted_k(seed: int) -> None:
    """Acceptance: the planted number of components is found."""
    case, table, schema = _prepare("planted_k", seed)
    best = structure_search(table, schema, seed=SEED).best
    assert best.node == Mixture(Composite(), case.truth.k)


@pytest.mark.parametrize("seed", [0, 1])
def test_recovers_planted_family(seed: int) -> None:
    """Acceptance: a Gaussian on log-normal data is swapped to LogGaussian."""
    _, table, schema = _prepare("wrong_family", seed)
    result = structure_search(table, schema, seed=SEED)
    best = result.best
    assert best.schema["amount"].family == "LogGaussian"
    assert [c.move.kind for c in result.lineage() if c.move] == ["swap_family"]
    assert best.move is not None and best.move.trigger["field"] == "amount"


@pytest.mark.parametrize("seed", [0, 1])
def test_recovers_planted_block(seed: int) -> None:
    """Acceptance: the coupled pair is one block, apart from the independent field."""
    _, table, schema = _prepare("dependent_fields", seed)
    node = structure_search(table, schema, seed=SEED).best.node
    assert isinstance(node, Blocks)
    parts = set()
    for child in node.children_:
        inner = child.child if isinstance(child, Mixture) else child
        assert isinstance(inner, Composite) and inner.fields is not None
        parts.add(frozenset(inner.fields))
    assert parts == {frozenset(("u", "v")), frozenset(("cat",))}


@pytest.mark.parametrize("seed", [0, 1])
def test_recovers_irrelevant_field(seed: int) -> None:
    """Acceptance: K is found and the noise field leaves the mixture."""
    case, table, schema = _prepare("redundant_field", seed)
    node = structure_search(table, schema, seed=SEED).best.node
    assert node == Blocks(
        (Mixture(Composite(("x", "cat")), case.truth.k), Composite(("noise",)))
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_recovers_group_weights(seed: int) -> None:
    """Acceptance: group-specific weights over shared components select ``Keyed``."""
    case, table, schema = _prepare("group_weights", seed)
    node = structure_search(table, schema, seed=SEED).best.node
    assert isinstance(node, Keyed) and node.group_field == "group"
    assert node.child == Mixture(Composite(("x", "cat")), case.truth.k)


def test_subsample_then_refit_above_the_scale_target() -> None:
    """D11: above the threshold the search subsamples and refits the top candidates."""
    _, table, schema = _prepare("planted_k")
    result = structure_search(
        table,
        schema,
        seed=SEED,
        subsample_threshold=300,
        subsample_rows=200,
        refit_top=2,
    )
    assert result.subsampled and result.n_rows == 400 and result.n_search_rows == 200
    refits = [c for c in result.candidates if c.stage == "refit"]
    assert len(refits) == 2 and result.best.stage == "refit"
    assert all(c.parent is not None for c in refits)
    assert set(result.leaderboard()["id"]) == {c.id for c in refits}
    again = structure_search(
        table,
        schema,
        seed=SEED,
        subsample_threshold=300,
        subsample_rows=200,
        refit_top=2,
    )
    assert _path(again) == _path(result)

    plain = structure_search(
        table, schema, seed=SEED, steering=SearchSteering(max_fits=3)
    )
    assert not plain.subsampled and plain.n_search_rows == 400


def test_objectives_and_unscorable_candidates() -> None:
    """BIC scores every candidate; ICL cannot score a model without a latent class."""
    _, table, schema = _prepare("planted_k")
    bic = structure_search(
        table, schema, seed=SEED, steering=SearchSteering(objective="bic")
    )
    assert bic.best.node == Mixture(Composite(), 3)
    assert all(c.status == "scored" and not c.fold_lls for c in bic.candidates)
    icl = structure_search(
        table, schema, seed=SEED, steering=SearchSteering(objective="icl")
    )
    unscorable = [c for c in icl.candidates if c.status == "unscorable"]
    assert Composite() in [c.node for c in unscorable]
    assert all(c.reason and not isinstance(c.node, Mixture) for c in unscorable)
    assert icl.best.status == "scored"


def test_result_is_a_plain_serializable_record() -> None:
    """The result carries lineage, triggers and scores as plain data (for #235)."""
    _, table, schema = _prepare("wrong_family")
    result = structure_search(table, schema, seed=SEED)
    data: Dict[str, Any] = json.loads(json.dumps(result.to_dict()))
    assert data["seed"] == SEED and data["best_id"] == result.best_id
    assert len(data["candidates"]) == len(result.candidates) == result.fits
    chain = result.lineage()
    assert chain[0].parent is None and chain[-1] is result.best
    assert chain[-1].move is not None and chain[-1].move.trigger["diagnostic"]
    board = result.leaderboard()
    assert list(board["score"]) == sorted(board["score"], reverse=True)
    assert board["selected"].sum() == 1
    assert result.best.se > 0 and len(result.best.fold_lls) == 3


@pytest.mark.parametrize(
    "kwargs",
    [{"refit_top": 0}, {"subsample_rows": 0}, {"subsample_rows": 10**6}],
)
def test_search_rejects_bad_arguments(kwargs: Dict[str, Any]) -> None:
    """Invalid arguments raise ``ValueError``."""
    _, table, schema = _prepare("planted_k")
    with pytest.raises(ValueError):
        structure_search(table, schema, seed=SEED, **kwargs)
