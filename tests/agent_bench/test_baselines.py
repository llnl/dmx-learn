"""Tests for the external baselines (#238)."""

from dataclasses import replace
from typing import Any, List, Sequence

import numpy as np
import pytest

from tests.agent_bench.baselines import (
    MAX_K,
    OneHotDesign,
    external_methods,
    onehot_bgmm,
    onehot_gmm,
    stepmix_baseline,
)
from tests.agent_bench.generators import make_case
from tests.agent_bench.runner import run_suite

pytest.importorskip("sklearn")


def _gaussian_case(scale: float) -> Any:
    """A one-field case: Gaussian data multiplied by ``scale``."""
    base = make_case("planted_k", seed=3, n_train=300)
    rng = np.random.RandomState(0)
    train = [(float(v),) for v in scale * rng.normal(2.0, 1.5, 300)]
    test = [(float(v),) for v in scale * rng.normal(2.0, 1.5, 150)]
    return replace(base, field_names=("x",), train=train, test=test)


def test_correction_is_scale_invariant() -> None:
    """The change of variables makes the LL of K=1 match the closed form."""
    case = _gaussian_case(1.0)
    ll = _heldout(onehot_gmm(case, 0), case.test)
    x = np.array([r[0] for r in case.train])
    t = np.array([r[0] for r in case.test])
    mu, var = x.mean(), x.var()
    exact = float(np.mean(-0.5 * np.log(2 * np.pi * var) - (t - mu) ** 2 / (2 * var)))
    assert onehot_gmm(case, 0).k == 1  # BIC picks one component for one Gaussian
    assert ll == pytest.approx(exact, abs=0.05)
    scaled = _gaussian_case(10.0)
    ll10 = _heldout(onehot_gmm(scaled, 0), scaled.test)
    assert ll10 == pytest.approx(ll - np.log(10.0), abs=0.05)


def _heldout(result: Any, records: Sequence[Any]) -> float:
    enc = result.model.dist_to_encoder().seq_encode(records)
    return float(np.mean(result.model.seq_log_density(enc)))


def test_design_columns_and_constants() -> None:
    """Strings become dummies without the last level; constants are dropped."""
    train: List[Any] = [(1.0, "a", 3, 5.0), (2.0, "b", 4, 5.0), (3.0, "c", 3, 5.0)]
    design = OneHotDesign(train, seed=0)
    z = design.transform(train)
    # x, two dummies (a, b), count; the constant float column is dropped.
    assert z.shape == (3, 4) and design.n_discrete == 3
    assert np.allclose(z.mean(axis=0), 0.0, atol=1e-9)
    assert np.array_equal(design.transform(train), z)


@pytest.mark.parametrize("method", [onehot_gmm, onehot_bgmm])
def test_sklearn_baselines_run_and_are_seeded(method: Any) -> None:
    """Each sklearn baseline gives a finite LL and the same result per seed."""
    case = make_case("planted_k", seed=0)
    a, b = method(case, 0), method(case, 0)
    assert 1 <= a.k <= MAX_K and a.k == b.k
    la, lb = _heldout(a, case.test), _heldout(b, case.test)
    assert np.isfinite(la) and la == lb


def test_stepmix_runs_and_is_seeded() -> None:
    """StepMix recovers a clean planted K and is repeatable."""
    pytest.importorskip("stepmix")
    case = make_case("planted_k", seed=0)
    a, b = stepmix_baseline(case, 0), stepmix_baseline(case, 0)
    assert a.k == b.k == 3
    la = _heldout(a, case.test)
    assert np.isfinite(la) and la == _heldout(b, case.test)


def test_baselines_fill_suite_row() -> None:
    """The runner scores the sklearn baselines (ARI from the posterior)."""
    methods = {k: v for k, v in external_methods().items() if k != "stepmix"}
    rows = run_suite(("planted_k",), seeds=(0,), methods=methods)
    assert [r.method for r in rows] == ["onehot_gmm", "onehot_bgmm"]
    assert all(np.isfinite(r.heldout_ll) and -1 <= r.ari <= 1 for r in rows)
