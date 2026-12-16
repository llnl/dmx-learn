"""Tests for the residual dependence matrix (#231)."""

import math
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from dmx.search import (
    Blocks,
    Composite,
    Mixture,
    ResidualDependence,
    StructureError,
    residual_dependence,
)
from dmx.search.residual_dependence import _Config, _mutual_information, _Reducer
from dmx.tabular import FieldSpec, Role, Schema, Table
from tests.agent_bench.generators import make_case

SEED = 3
CFG = _Config(max_bins=5, max_symbols=4)


def _case_table(name: str, seed: int = 0) -> Table:
    """Train rows of a planted case as a table."""
    case = make_case(name, seed=seed)
    return Table(pd.DataFrame(case.train, columns=list(case.field_names)))


def _flagged(result: ResidualDependence) -> set:
    return {frozenset((p.field_a, p.field_b)) for p in result.flagged}


@pytest.fixture(scope="module", name="planted")
def fixture_planted() -> Table:
    """K=3 case: x, cat and cnt all depend on the component."""
    return _case_table("planted_k")


@pytest.fixture(scope="module", name="planted_schema")
def fixture_planted_schema(planted: Table) -> Schema:
    """Inferred schema of the planted case."""
    return planted.infer_schema()


def test_planted_dependence_flagged_then_gone(
    planted: Table, planted_schema: Schema
) -> None:
    """Acceptance: dependence above the floor under independence, gone after K=3."""
    pairs = {frozenset(p) for p in (("x", "cat"), ("x", "cnt"), ("cat", "cnt"))}
    indep = residual_dependence(planted, planted_schema, Composite(), seed=SEED)
    assert _flagged(indep) == pairs
    for p in indep.flagged:
        assert p.gap > p.floor > 0.0

    fitted = residual_dependence(
        planted, planted_schema, Mixture(Composite(), 3), seed=SEED
    )
    assert not fitted.flagged
    for p in fitted.pairs:
        assert p.gap < p.floor


def test_quiet_on_independent_fields() -> None:
    """Independent fields are not flagged, over several seeds."""
    rs = np.random.RandomState(0)
    n = 400
    df = pd.DataFrame(
        {
            "a": rs.normal(size=n),
            "b": rs.choice(list("xyz"), n),
            "c": rs.exponential(size=n) + 0.1,
        }
    )
    table = Table(df)
    schema = table.infer_schema()
    for seed in range(5):
        assert not residual_dependence(table, schema, Composite(), seed=seed).flagged


def test_within_component_dependence_stays_flagged() -> None:
    """A mixture of independent-field components cannot explain u~v inside a cluster."""
    table = _case_table("dependent_fields")
    result = residual_dependence(
        table, table.infer_schema(), Mixture(Composite(), 2), seed=SEED
    )
    assert _flagged(result) == {frozenset(("u", "v"))}
    top = result.pairs[0]
    assert {top.field_a, top.field_b} == {"u", "v"} and top.gap > 0.3


def test_seed_is_reported_and_reproducible(
    planted: Table, planted_schema: Schema
) -> None:
    """The same seed gives identical matrices; ``None`` reports the seed used."""
    a = residual_dependence(planted, planted_schema, Composite(), seed=SEED, reps=5)
    b = residual_dependence(planted, planted_schema, Composite(), seed=SEED, reps=5)
    assert a.seed == SEED and a.reps == 5 and a.num_obs == len(planted)
    for name in ("empirical", "model_mi", "floor"):
        assert np.array_equal(getattr(a, name), getattr(b, name))
    drawn = residual_dependence(planted, planted_schema, Composite(), reps=2)
    again = residual_dependence(
        planted, planted_schema, Composite(), reps=2, seed=drawn.seed
    )
    assert np.array_equal(drawn.model_mi, again.model_mi)


def test_given_model_is_used(planted: Table, planted_schema: Schema) -> None:
    """A fitted model passed in replaces the internal fit."""
    from numpy.random import RandomState

    from dmx.search import build_estimator, node_records
    from dmx.utils.estimation import optimize

    node = Mixture(Composite(), 3)
    model = optimize(
        node_records(planted, planted_schema, node),
        build_estimator(planted_schema, node),
        max_its=50,
        rng=RandomState(1),
        verbose=False,
    )
    result = residual_dependence(planted, planted_schema, node, model=model, seed=SEED)
    assert not result.flagged
    assert np.allclose(result.gap, result.gap.T) and not np.diag(result.gap).any()


def test_errors(planted: Table, planted_schema: Schema) -> None:
    """Unsupported nodes, one field, and bad arguments fail clearly."""
    with pytest.raises(StructureError, match="Blocks"):
        residual_dependence(
            planted,
            planted_schema,
            Blocks((Composite(("x",)), Composite(("cat", "cnt")))),
        )
    with pytest.raises(StructureError, match="at least two"):
        residual_dependence(planted, planted_schema, Composite(("x",)))
    for kw in ({"reps": 1}, {"max_bins": 1}, {"noise_z": -1.0}):
        with pytest.raises(ValueError):
            residual_dependence(planted, planted_schema, Composite(), **kw)


def test_to_frame_and_pairs(planted: Table, planted_schema: Schema) -> None:
    """One row per pair, ranked by gap, with the documented columns."""
    result = residual_dependence(planted, planted_schema, Composite(), seed=SEED)
    frame = result.to_frame()
    assert list(frame.columns) == [
        "field_a",
        "field_b",
        "empirical_mi",
        "model_mi",
        "gap",
        "floor",
        "flagged",
    ]
    assert len(frame) == 3 and frame["gap"].is_monotonic_decreasing
    assert np.allclose(frame["gap"], frame["empirical_mi"] - frame["model_mi"])
    assert result.reduction == {"x": "bins:5", "cat": "symbols:3", "cnt": "bins:5"}


def test_mutual_information() -> None:
    """MI of a variable with itself is its entropy; independent variables give ~0."""
    a = np.array([0, 1] * 50)
    assert _mutual_information(a, 2, a, 2) == pytest.approx(math.log(2))
    b = np.array([0, 0, 1, 1] * 25)
    assert _mutual_information(a, 2, b, 2) == pytest.approx(0.0, abs=1e-12)


def _spec(role: Role) -> FieldSpec:
    return FieldSpec("f", role)


def test_reducer_numeric_bins_and_ties() -> None:
    """Few distinct values keep their values; many are cut at quantiles; ties collapse."""
    few = _Reducer(_spec(Role.COUNT), [0, 1, 2, 2, 1, 0], CFG)
    assert few.codes([0, 1, 2]).tolist() == [0, 1, 2]
    rng = np.random.RandomState(0)
    many = _Reducer(_spec(Role.CONTINUOUS), list(rng.normal(size=500)), CFG)
    counts = np.bincount(many.codes(list(rng.normal(size=500))), minlength=many.levels)
    assert many.description == "bins:5" and counts[:5].min() > 60
    ties = _Reducer(_spec(Role.COUNT), [0] * 90 + list(range(1, 11)), CFG)
    assert ties.description == "bins:2"


def test_reducer_clips_out_of_range_samples() -> None:
    """Sampled values outside the data's range fall in the end bins."""
    r = _Reducer(_spec(Role.CONTINUOUS), [float(i) for i in range(100)], CFG)
    low, high = r.codes([-1e9, 1e9]).tolist()
    assert low == 0 and high == r.levels - 2


def test_reducer_symbols_pool_rare_and_unseen() -> None:
    """Rare labels pool into ``other``, unseen labels join them, ``None`` is its own."""
    values: List[Any] = ["a"] * 50 + ["b"] * 30 + ["c"] * 10 + ["d"] * 5 + ["e"] * 5
    r = _Reducer(_spec(Role.CATEGORICAL), values, CFG)  # max_symbols=4
    a, b, c, d, new, none = r.codes(["a", "b", "c", "d", "new", None]).tolist()
    assert (a, b, c) == (0, 1, 2) and d == new  # 'd' pooled with unseen labels
    assert none not in (a, b, c, d) and r.description == "symbols:3"


def test_reducer_sizes_and_missing() -> None:
    """Sets, sequences and bags reduce to their size; ``None`` is its own symbol."""
    sets = _Reducer(_spec(Role.SET), [(), ("a",), ("a", "b"), None], CFG)
    assert sets.codes([(), ("a",), ("a", "b"), None]).tolist() == [0, 1, 2, 3]
    assert sets.description == "size, bins:3"
    bags = _Reducer(_spec(Role.TEXT_BAG), [(("x", 3), ("y", 2)), (("x", 1),)], CFG)
    assert bags.codes([(("x", 3), ("y", 2)), (("x", 1),)]).tolist() == [1, 0]


def test_optional_field_with_missing_values() -> None:
    """A field with missing cells is analysed, missing being one more symbol."""
    rs = np.random.RandomState(2)
    z = rs.randint(0, 2, 300)
    x = np.where(z == 0, rs.normal(0, 1, 300), rs.normal(5, 1, 300))
    y: Dict[str, Any] = {
        "x": x,
        "y": np.where(rs.rand(300) < 0.2, np.nan, z + rs.normal(0, 0.2, 300)),
    }
    table = Table(pd.DataFrame(y))
    schema = table.infer_schema().set_optional("y")
    result = residual_dependence(table, schema, Composite(), seed=SEED, reps=5)
    assert result.reduction["y"].startswith("bins:") and result.flagged


def test_plot_returns_figure(planted: Table, planted_schema: Schema) -> None:
    """The heatmap is a matplotlib figure and takes aliased labels."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    result = residual_dependence(
        planted, planted_schema, Composite(), seed=SEED, reps=5
    )
    fig = result.plot(labels=["F1", "F2", "F3"])
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ["F1", "F2", "F3"]
    with pytest.raises(ValueError, match="labels"):
        result.plot(labels=["only one"])


def test_import_does_not_load_matplotlib() -> None:
    """``dmx.search`` imports matplotlib only inside ``plot`` (golden rule 6)."""
    code = "import sys, dmx.search; sys.exit('matplotlib' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
