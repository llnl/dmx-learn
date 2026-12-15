"""Tests for ``dmx.tabular.build`` (#216)."""

import warnings
from pathlib import Path
from typing import Any, Set, Tuple

import numpy as np
import pandas as pd
import pytest

from dmx import bstats
from dmx.bstats.bestimation import optimize as optimize_bstats
from dmx.tabular import (
    DEFAULT_DPM_COMPONENTS,
    STRUCTURES,
    FieldSpec,
    Role,
    Schema,
    SchemaError,
    apply_defaults,
    bstats_families,
    build_estimator,
    load_table,
    modeled_fields,
    to_estimator,
)
from dmx.utils.automatic import get_estimator
from dmx.utils.estimation import best_of

DATA = Path(__file__).resolve().parents[2] / "data"
N = 300


@pytest.fixture(scope="module", name="table")
def fixture_table() -> Any:
    """Mixed-type table with two latent classes."""
    rng = np.random.RandomState(0)
    z = rng.randint(0, 2, N)
    pools = (list("pqr"), list("rst"))
    df = pd.DataFrame(
        {
            "x": rng.normal(z * 4.0, 1.0),
            "pos": rng.gamma(2.0 + 3.0 * z, 1.0) + 0.1,
            "cnt": rng.poisson(2 + 6 * z),
            "cat": np.where(rng.rand(N) < 0.85, np.where(z == 0, "a", "b"), "c"),
            "flag": np.where(z == 0, rng.rand(N) < 0.2, rng.rand(N) < 0.8),
            "opt": np.where(rng.rand(N) < 0.1, np.nan, rng.normal(z * 3.0, 1.0)),
            "tags": [list(rng.choice(pools[v], 2, replace=False)) for v in z],
        }
    )
    return load_table(df)


def _fit_stats(est: Any, records: Any, trials: int = 2) -> Any:
    rng = np.random.RandomState(1)
    _, model = best_of(records, None, est, trials, 30, 0.1, 1.0e-6, rng, verbose=False)
    enc = model.dist_to_encoder().seq_encode(records)
    return model, float(np.sum(model.seq_log_density(enc)))


def test_structures_constant() -> None:
    assert STRUCTURES == ("composite", "mixture", "dpm")


def test_composite_and_mixture_fit_mixed_table(table: Any) -> None:
    schema = apply_defaults(table.infer_schema())
    records = table.to_records(schema)
    comp_model, comp_ll = _fit_stats(schema.to_estimator("composite"), records, 1)
    mix_model, mix_ll = _fit_stats(schema.to_estimator("mixture", 2), records)
    assert type(comp_model).__name__ == "CompositeDistribution"
    assert len(comp_model.dists) == len(modeled_fields(schema)) == 7
    assert type(mix_model).__name__ == "MixtureDistribution"
    assert len(mix_model.components) == 2
    assert np.isfinite(comp_ll) and np.isfinite(mix_ll)
    assert mix_ll > comp_ll  # two latent classes were planted


def test_dpm_fits_mixed_table_and_prunes_components(table: Any) -> None:
    schema = apply_defaults(table.infer_schema(), backend="dpm")
    records = table.to_records(schema)
    est = schema.to_estimator("dpm", 4)
    assert type(est).__name__ == "DirichletProcessMixtureEstimator"
    assert type(est.estimators[0]).__module__.startswith("dmx.bstats")
    model: Any = optimize_bstats(
        records, est, max_its=20, rng=np.random.RandomState(1), verbose=False
    )
    assert np.sum(model.w > 0.05) == 2  # the two planted classes survive
    assert model.effective_num_components(0.05) == 2


def test_dpm_defaults_avoid_unsupported_families(table: Any) -> None:
    schema = table.infer_schema()
    est = schema.to_estimator("dpm")  # families unset: DPM-safe defaults
    assert len(est.estimators) == DEFAULT_DPM_COMPONENTS
    names = [type(e).__name__ for e in est.estimators[0].estimators]
    assert "GammaEstimator" not in names and "ExponentialEstimator" in names


def test_dpm_rejects_what_it_cannot_run() -> None:
    pos = Schema([FieldSpec("p", Role.POSITIVE_CONTINUOUS, family="Gamma")])
    with pytest.raises(SchemaError, match="cannot be a Dirichlet-process"):
        pos.to_estimator("dpm", 3)
    pos.set_family("p", "LogGaussian")
    with pytest.raises(SchemaError, match="not available in dmx.bstats"):
        pos.to_estimator("dpm", 3)
    sets = Schema([FieldSpec("s", Role.SET)])
    with pytest.raises(SchemaError, match="works in a DPM"):
        sets.to_estimator("dpm", 3)
    with pytest.raises(SchemaError, match="dmx.bstats estimators"):
        pos.to_estimator("dpm", 3, use_bstats=False)


def test_bstats_mixture_and_default_family_for_bstats() -> None:
    schema = Schema([FieldSpec("p", Role.POSITIVE_CONTINUOUS)])
    est = schema.to_estimator("mixture", 3, use_bstats=True)
    assert type(est).__module__.startswith("dmx.bstats")
    assert type(est.estimators[0].estimators[0]).__name__ == "GammaEstimator"
    assert bstats_families(Role.POSITIVE_CONTINUOUS) == ("Gamma", "Exponential")
    assert bstats_families(Role.POSITIVE_CONTINUOUS, dpm=True) == ("Exponential",)
    with pytest.raises(SchemaError, match="no family for role 'text_bag'"):
        build_estimator(FieldSpec("t", Role.TEXT_BAG), use_bstats=True)


def test_argument_errors() -> None:
    schema = Schema([FieldSpec("a", Role.CONTINUOUS)])
    with pytest.raises(SchemaError, match="Unknown structure 'tree'"):
        schema.to_estimator("tree")
    with pytest.raises(SchemaError, match="needs k"):
        schema.to_estimator("mixture")
    with pytest.raises(SchemaError, match="k applies to"):
        schema.to_estimator("composite", 3)
    bad_ks: Tuple[Any, ...] = (1, 0, 2.5, True)
    for bad in bad_ks:
        with pytest.raises(SchemaError, match="at least 2"):
            schema.to_estimator("mixture", bad)
    with pytest.raises(SchemaError, match="no modeled fields"):
        Schema([FieldSpec("a", Role.IGNORED)]).to_estimator()
    with pytest.raises(SchemaError, match="Unknown backend"):
        apply_defaults(schema, backend="torch")


def test_function_and_method_agree() -> None:
    schema = Schema([FieldSpec("a", Role.CONTINUOUS), FieldSpec("n", Role.COUNT)])
    for est in (to_estimator(schema, "mixture", 2), schema.to_estimator("mixture", 2)):
        assert type(est).__name__ == "MixtureEstimator" and len(est.estimators) == 2
        assert [type(e).__name__ for e in est.estimators[0].estimators] == [
            "GaussianEstimator",
            "PoissonEstimator",
        ]


def test_estimator_field_order_matches_records(table: Any) -> None:
    schema = apply_defaults(table.infer_schema())
    est = schema.to_estimator("composite")
    names = [type(e).__name__ for e in est.estimators]
    fields = modeled_fields(schema)
    assert len(names) == len(fields)
    first = table.to_records(schema)[0]
    assert isinstance(first[0], float) and isinstance(first[2], int)  # x, cnt
    assert names[0] == "GaussianEstimator" and names[2] == "PoissonEstimator"


# --- parity with get_estimator on repo data -------------------------------


def _shape(est: Any) -> Any:
    name = type(est).__name__.replace("Estimator", "")
    inner = getattr(est, "estimator", None)
    return f"{name}({_shape(inner)})" if inner is not None else name


# (role, ours, get_estimator's) for every field kind where the two differ.
# Documented in the dmx.tabular.build module docstring.
INTENTIONAL_DIFFERENCES = {
    ("count", "Poisson", "Categorical"),  # get_estimator never picks Poisson
    ("positive_continuous", "Gamma", "Gaussian"),  # schema knows skewed positive
    ("datetime", "Gaussian", "Categorical"),  # days since 1970 look like integers
    # helpdesk tags: a set field gets BernoulliSet, get_estimator sees a list
    ("set", "BernoulliSet", "Sequence(Categorical)"),
}
CSVS = sorted(DATA.rglob("*.csv"))


def test_parity_with_get_estimator_on_repo_csvs() -> None:
    same: Set[Any] = set()
    differ: Set[Any] = set()
    for path in CSVS:
        tbl = load_table(path)
        schema = apply_defaults(tbl.infer_schema(), backend="bstats")
        for spec in list(schema):  # fields with no dmx.bstats family are out of scope
            if spec.role is not Role.IGNORED and not bstats_families(spec.role):
                schema.ignore(spec.name)
        fields = modeled_fields(schema)
        if not fields:
            continue
        records = tbl.to_records(schema)
        ours = schema.to_estimator("composite", use_bstats=True).estimators
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theirs = get_estimator(records, use_bstats=True).estimators
        assert len(ours) == len(theirs) == len(fields)
        for spec, mine, other in zip(fields, ours, theirs):
            key = (spec.role.value, _shape(mine), _shape(other))
            (same if key[1] == key[2] else differ).add(key)
    assert differ <= INTENTIONAL_DIFFERENCES, differ - INTENTIONAL_DIFFERENCES
    assert INTENTIONAL_DIFFERENCES - differ == set()  # the table has no stale rows
    roles = {r for r, _, _ in same}
    assert {"categorical", "continuous", "binary", "sequence"} <= roles
    assert any(
        o.startswith("Optional(") for _, o, _ in same
    )  # optional wrapping agrees


def test_parity_bstats_composite_fits_repo_csv() -> None:
    tbl = load_table(DATA / "malware" / "malware_conditional_train.csv")
    schema = apply_defaults(tbl.infer_schema(), backend="dpm")
    records = tbl.to_records(schema)
    est = schema.to_estimator("dpm", 3)
    model = optimize_bstats(
        records[:500], est, max_its=5, rng=np.random.RandomState(1), verbose=False
    )
    assert isinstance(model, bstats.DirichletProcessMixtureDistribution)
