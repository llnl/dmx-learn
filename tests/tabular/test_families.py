"""Tests for ``dmx.tabular.families`` (#214)."""

from typing import Any

import numpy as np
import pytest

from dmx import bstats
from dmx.tabular import (
    FieldSpec,
    Role,
    Schema,
    SchemaError,
    allowed_families,
    apply_defaults,
    available_candidates,
    build_estimator,
    candidate_families,
    default_family,
)
from dmx.utils.estimation import best_of

N = 60
VOCAB = list("abcde")


def _column(family: str) -> Any:
    """Return ``(options, data)``: a small synthetic column for a family."""
    rng = np.random.RandomState(0)
    if family == "Gaussian":
        data = list(rng.normal(size=N))
    elif family in ("LogGaussian", "Gamma", "Exponential"):
        data = list(rng.gamma(2.0, 1.0, N) + 0.1)
    elif family == "Geometric":
        return {"min_val": 1}, list(rng.geometric(0.4, N))
    elif family == "Binomial":
        return {"max_val": 10, "min_val": 0}, list(rng.binomial(10, 0.3, N))
    elif family in ("Poisson", "IntegerCategorical"):
        data = list(rng.poisson(3.0, N))
    elif family == "Categorical":
        data = list(rng.choice(VOCAB, N))
    elif family == "Multinomial":
        data = [
            [(str(rng.choice(VOCAB)), 1 + i % 3) for i in range(3)] for _ in range(N)
        ]
    elif family == "IntegerMultinomial":
        data = [
            [(int(rng.randint(0, 5)), 1 + i % 3) for i in range(3)] for _ in range(N)
        ]
    elif family in ("Sequence", "MarkovChain", "HiddenMarkovModel"):
        data = [list(rng.choice(VOCAB, rng.randint(2, 6))) for _ in range(N)]
    elif family == "IntegerHiddenMarkovModel":
        return {"num_words": 5}, [
            list(rng.randint(0, 5, rng.randint(2, 6))) for _ in range(N)
        ]
    elif family == "BernoulliSet":
        data = [list(set(rng.choice(VOCAB, rng.randint(1, 4)))) for _ in range(N)]
    elif family == "IntegerBernoulliSet":
        return {"num_vals": 6}, [
            list(set(rng.randint(0, 6, rng.randint(1, 4)))) for _ in range(N)
        ]
    elif family == "Ignored":
        data = list(rng.normal(size=N))
    else:  # pragma: no cover
        raise AssertionError(family)
    return {}, data


def _fit(est: Any, data: Any) -> Any:
    # Float-friendly EM driver: one start, a few iterations, fixed seed.
    rng = np.random.RandomState(1)
    _, model = best_of(data, None, est, 1, 5, 1.0, 1.0e-6, rng, verbose=False)
    enc = model.dist_to_encoder().seq_encode(data)
    return model, model.seq_log_density(enc)


ROLE_FAMILY = [(r, f) for r in Role for f in candidate_families(r)]


def test_every_role_has_a_candidate_and_default() -> None:
    for role in Role:
        cands = candidate_families(role)
        assert len(cands) >= 1
        assert default_family(role) == cands[0]
        assert cands == allowed_families(role)


@pytest.mark.parametrize("role,family", ROLE_FAMILY)
def test_each_candidate_fits_a_synthetic_column(role: Any, family: str) -> None:
    options, data = _column(family)
    if role is Role.BINARY:  # one Bernoulli trial: no max_val needed
        options, data = {}, [
            int(v > 0) for v in np.random.RandomState(0).rand(N) * 2 - 1.0
        ]
        if family == "Categorical":
            data = ["y" if v else "n" for v in data]
    spec = FieldSpec("x", role, options=options)
    assert family in available_candidates(spec)
    est = build_estimator(spec, family)
    _, ll = _fit(est, data)
    assert np.all(np.isfinite(ll))


@pytest.mark.parametrize("family", ["Gaussian", "Poisson", "Categorical", "Sequence"])
def test_optional_wrapper_fits_missing_values(family: str) -> None:
    role = {
        "Gaussian": Role.CONTINUOUS,
        "Poisson": Role.COUNT,
        "Categorical": Role.CATEGORICAL,
        "Sequence": Role.TEXT_SEQUENCE,
    }[family]
    options, data = _column(family)
    data = data[:40] + [None] * 8
    est = build_estimator(FieldSpec("x", role, optional=True, options=options), family)
    assert type(est).__name__ == "OptionalEstimator"
    _, ll = _fit(est, data)
    assert np.all(np.isfinite(ll))
    plain = build_estimator(FieldSpec("x", role, options=options), family)
    assert type(plain).__name__ != "OptionalEstimator"


def test_ignored_is_never_wrapped() -> None:
    est = build_estimator(FieldSpec("x", Role.IGNORED, optional=True))
    assert type(est).__name__ == "IgnoredEstimator"


def test_default_family_used_when_none_given() -> None:
    assert type(build_estimator(FieldSpec("x", Role.CONTINUOUS))).__name__ == (
        "GaussianEstimator"
    )
    spec = FieldSpec("x", Role.POSITIVE_CONTINUOUS, family="Gamma")
    assert type(build_estimator(spec)).__name__ == "GammaEstimator"
    assert type(build_estimator(spec, "Exponential")).__name__ == "ExponentialEstimator"


def test_family_must_match_role() -> None:
    with pytest.raises(SchemaError, match="not valid for role 'count'"):
        build_estimator(FieldSpec("x", Role.COUNT), "Gaussian")


def test_missing_option_errors_name_the_option() -> None:
    with pytest.raises(SchemaError, match=r"needs options \['max_val'\]"):
        build_estimator(FieldSpec("x", Role.COUNT), "Binomial")
    with pytest.raises(SchemaError, match="num_vals"):
        build_estimator(FieldSpec("x", Role.SET), "IntegerBernoulliSet")


def test_available_candidates_depend_on_options() -> None:
    plain = available_candidates(FieldSpec("x", Role.COUNT))
    assert plain == ("Poisson", "IntegerCategorical")
    rich = FieldSpec("x", Role.COUNT, options={"min_val": 1, "max_val": 9})
    assert available_candidates(rich) == candidate_families(Role.COUNT)
    zero = FieldSpec("x", Role.COUNT, options={"min_val": 0, "max_val": 9})
    assert "Geometric" not in available_candidates(zero)
    assert "Binomial" in available_candidates(FieldSpec("b", Role.BINARY))


def test_pseudo_count_argument_and_override() -> None:
    spec = FieldSpec("x", Role.CATEGORICAL)
    assert build_estimator(spec).pseudo_count == 1.0
    assert build_estimator(spec, pseudo_count=None).pseudo_count is None
    over = FieldSpec("x", Role.CATEGORICAL, options={"pseudo_count": 0.25})
    assert build_estimator(over, pseudo_count=5.0).pseudo_count == 0.25


def test_pseudo_count_smooths_the_fit_but_not_unseen_values() -> None:
    data = ["a"] * 9 + ["b"]
    spec = FieldSpec("x", Role.CATEGORICAL)
    dens = {}
    for pc in (None, 1.0):
        model, _ = _fit(build_estimator(spec, pseudo_count=pc), data)
        enc = model.dist_to_encoder().seq_encode(["b", "z"])
        dens[pc] = model.seq_log_density(enc)
    assert dens[1.0][0] != dens[None][0]  # smoothing changes the estimate
    assert dens[1.0][1] == -np.inf  # but a value never seen in training stays -inf


# bstats Categorical accumulators lack ``key_merge`` (TD-22), so every driver
# fails on them. Build those estimators but do not fit them.
BSTATS_CASES = [
    (Role.CONTINUOUS, "Gaussian", False, True),
    (Role.POSITIVE_CONTINUOUS, "Gamma", False, True),
    (Role.POSITIVE_CONTINUOUS, "Exponential", True, True),
    (Role.COUNT, "Poisson", False, True),
    (Role.COUNT, "IntegerCategorical", False, True),
    (Role.CATEGORICAL, "Categorical", True, False),
    (Role.TEXT_SEQUENCE, "Sequence", False, False),
    (Role.SET, "BernoulliSet", False, True),
    (Role.IGNORED, "Ignored", False, True),
]


@pytest.mark.parametrize("role,family,optional,fit", BSTATS_CASES)
def test_bstats_backend(role: Any, family: str, optional: bool, fit: Any) -> None:
    options, data = _column(family)
    if optional:
        data = data[:40] + [None] * 8
    spec = FieldSpec("x", role, optional=optional, options=options)
    est = build_estimator(spec, family, use_bstats=True)
    assert type(est).__module__.startswith("dmx.bstats")
    if fit:
        assert bstats.estimate(data, est) is not None


def test_bstats_rejects_unsupported_family() -> None:
    with pytest.raises(SchemaError, match="not available in dmx.bstats"):
        build_estimator(
            FieldSpec("x", Role.POSITIVE_CONTINUOUS), "LogGaussian", use_bstats=True
        )


def test_apply_defaults() -> None:
    schema = Schema(
        [
            FieldSpec("a", Role.CONTINUOUS),
            FieldSpec("n", Role.COUNT, options={"min_val": 1, "max_val": 9}),
            FieldSpec("c", Role.CATEGORICAL, family="IntegerCategorical"),
            FieldSpec("k", Role.CATEGORICAL, candidates=("Categorical",)),
        ]
    )
    apply_defaults(schema)
    assert schema["a"].family == "Gaussian" and schema["a"].candidates == ("Gaussian",)
    assert schema["n"].family == "Poisson"
    assert schema["n"].candidates == candidate_families(Role.COUNT)
    assert schema["c"].family == "IntegerCategorical"  # kept
    assert schema["k"].candidates == ("Categorical",)  # kept
    assert Schema.from_json(schema.to_json()) == schema


def test_markov_chain_is_unsmoothed_unless_the_field_asks() -> None:
    spec = FieldSpec("x", Role.SEQUENCE)
    assert build_estimator(spec, pseudo_count=1.0).pseudo_count is None
    ask = FieldSpec("x", Role.SEQUENCE, options={"pseudo_count": 0.5})
    assert build_estimator(ask).pseudo_count == 0.5
