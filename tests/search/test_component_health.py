"""Tests for component health diagnostics (#232)."""

import subprocess
import sys
from typing import Any, Tuple

import numpy as np
import pandas as pd
import pytest

from dmx.search import (
    Blocks,
    Composite,
    Mixture,
    StructureError,
    build_estimator,
    diagnose_components,
    node_records,
)
from dmx.search.component_health import ComponentHealth
from dmx.stats import MixtureDistribution
from dmx.tabular import Schema, Table
from dmx.tabular.records import TableError
from dmx.utils.estimation import optimize
from tests.agent_bench.generators import make_case, planted_k

SEED = 3


def _table(case: Any) -> Table:
    return Table(pd.DataFrame(case.train, columns=list(case.field_names)))


def _health(table: Table, schema: Schema, k: int, **kw: Any) -> ComponentHealth:
    return diagnose_components(
        table, schema, Mixture(Composite(), k), seed=kw.pop("seed", SEED), **kw
    )


@pytest.fixture(scope="module", name="planted")
def fixture_planted() -> Tuple[Table, Schema]:
    """K=3 case with well separated components."""
    table = _table(make_case("planted_k", seed=0))
    return table, table.infer_schema()


def test_clean_fit_is_quiet(planted: Tuple[Table, Schema]) -> None:
    """A correctly sized fit of well separated components fires nothing."""
    table, schema = planted
    for seed in (1, 2, 3):
        h = _health(table, schema, 3, seed=seed)
        assert not h.flagged
        assert not h.empty and not h.duplicates and not h.irrelevant
        assert min(h.weights) > 0.2
        assert min(p.sym_kl for p in h.pairs) > 10.0
        assert all(r.mi > 0.2 for r in h.relevance)
        assert h.entropy.mean_normalized < 0.1
        assert h.group_total is None and not h.groups


def test_near_empty_component() -> None:
    """Acceptance: the component that captures 3% outliers is near-empty."""
    table = _table(make_case("anomalies", seed=0))
    h = _health(table, table.infer_schema(), 3)
    assert len(h.empty) == 1
    assert h.weights[h.empty[0]] < 0.05


def test_near_empty_quiet_on_clean(planted: Tuple[Table, Schema]) -> None:
    """Acceptance: no component is near-empty when K is right."""
    table, schema = planted
    assert not _health(table, schema, 3).empty


def test_near_duplicate_components(planted: Tuple[Table, Schema]) -> None:
    """Acceptance: over-fitting K=5 on K=3 data gives a duplicate pair."""
    table, schema = planted
    h = _health(table, schema, 5)
    assert h.duplicates
    assert h.duplicates[0].sym_kl < 2.0
    assert h.pairs[0] == h.duplicates[0]
    assert not _health(table, schema, 3).duplicates


def test_exact_copy_is_duplicate(planted: Tuple[Table, Schema]) -> None:
    """A model with two copies of one component is flagged, with ~0 KL."""
    table, schema = planted
    node = Mixture(Composite(), 3)
    records = node_records(table, schema, node)
    fitted: Any = optimize(
        records,
        build_estimator(schema, node),
        max_its=50,
        rng=np.random.RandomState(0),
        verbose=False,
    )
    comps = list(fitted.components)
    model = MixtureDistribution([comps[0], comps[0], comps[1]], [0.3, 0.3, 0.4])
    h = diagnose_components(table, schema, node, model=model, seed=SEED)
    assert [(p.a, p.b) for p in h.duplicates] == [(0, 1)]
    assert h.duplicates[0].sym_kl < 0.1


def test_posterior_entropy_overlap() -> None:
    """Acceptance: overlapping components are ambiguous; separated ones are not."""
    table = _table(planted_k(seed=0, sep=0.5))
    h = _health(table, table.infer_schema(), 3)
    assert h.entropy.ambiguous
    assert 0.0 < h.entropy.mean_normalized <= 1.0
    assert h.entropy.ambiguous_fraction > 0.15


def test_group_weight_divergence_flags_planted_groups() -> None:
    """Acceptance: groups with different weights are flagged; the same one is not."""
    case = make_case("group_weights", seed=0)
    table = _table(case)
    schema = table.infer_schema().set_role("group", "group_key")
    h = _health(table, schema, 2, group_field="group")
    assert h.group_flagged
    assert h.group_total is not None and h.group_total_floor is not None
    assert h.group_total > 10 * h.group_total_floor
    flagged = {g.group: g.flagged for g in h.groups}
    # Planted weights (0.9, .1), (.5, .5), (.1, .9): the middle group matches the pool.
    assert flagged == {"g0": True, "g1": False, "g2": True}
    by_group = {g.group: g for g in h.groups}
    assert by_group["g0"].size > 100
    assert abs(sum(by_group["g0"].weights) - 1.0) < 1e-9
    assert max(by_group["g0"].weights) > 0.8


def test_group_weight_divergence_quiet_when_shuffled() -> None:
    """Acceptance: shuffled group labels give no divergence above the floor."""
    case = make_case("group_weights", seed=0)
    df = pd.DataFrame(case.train, columns=list(case.field_names))
    df["group"] = np.random.RandomState(0).permutation(df["group"].to_numpy())
    table = Table(df)
    schema = table.infer_schema().set_role("group", "group_key")
    for seed in (1, 2, 3):
        h = _health(table, schema, 2, group_field="group", seed=seed)
        assert not h.group_flagged
        assert not any(g.flagged for g in h.groups)


def test_irrelevant_field() -> None:
    """Acceptance: the planted noise field is irrelevant; the others are not."""
    case = make_case("redundant_field", seed=0)
    table = _table(case)
    names = [case.field_names[i] for i in case.truth.irrelevant_fields]
    for seed in (1, 2, 3):
        h = _health(table, table.infer_schema(), 3, seed=seed)
        assert list(h.irrelevant) == names
        assert h.relevance[2].mi < 0.01


def test_seed_reproducible_and_reported(planted: Tuple[Table, Schema]) -> None:
    """The same seed gives the same result; the seed is on the result."""
    table, schema = planted
    a = _health(table, schema, 3, seed=11, n_samples=300, reps=20)
    b = _health(table, schema, 3, seed=11, n_samples=300, reps=20)
    assert a.seed == 11 and a.n_samples == 300 and a.reps == 20
    assert a.weights == b.weights
    assert a.pairs == b.pairs
    assert a.relevance == b.relevance
    assert diagnose_components(table, schema, Mixture(Composite(), 3)).seed >= 0


def test_to_frame(planted: Tuple[Table, Schema]) -> None:
    """The tidy table has one row per weight, pair, field and the entropy row."""
    table, schema = planted
    frame = _health(table, schema, 3).to_frame()
    assert list(frame.columns) == ["kind", "subject", "value", "threshold", "flagged"]
    kinds = frame["kind"].value_counts().to_dict()
    assert kinds == {"weight": 3, "duplicate": 3, "field": 3, "entropy": 1}
    assert not frame["flagged"].any()


def test_unsupported_nodes_and_args(planted: Tuple[Table, Schema]) -> None:
    """Other nodes, missing columns and bad arguments fail with clear errors."""
    table, schema = planted
    with pytest.raises(StructureError, match="Mixture"):
        diagnose_components(table, schema, Composite())
    with pytest.raises(StructureError, match="Mixture"):
        diagnose_components(table, schema, Blocks((Composite(("x",)), Composite())))
    with pytest.raises(TableError):
        diagnose_components(
            table, schema, Mixture(Composite(), 2), group_field="missing"
        )
    with pytest.raises(ValueError, match="at least two distinct"):
        df = pd.DataFrame(planted[0].column("x")).assign(g="a", y=1.0)
        t = Table(df)
        diagnose_components(
            t,
            t.infer_schema().ignore("g"),
            Mixture(Composite(("x",)), 2),
            group_field="g",
        )
    with pytest.raises(ValueError, match="n_samples"):
        diagnose_components(table, schema, Mixture(Composite(), 2), n_samples=1)
    with pytest.raises(ValueError, match="mixture of composites"):
        diagnose_components(table, schema, Mixture(Composite(), 2), model=object())


def test_no_optional_import() -> None:
    """Importing the module does not import matplotlib."""
    code = (
        "import sys, dmx.search.component_health;"
        "sys.exit('matplotlib' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
