"""Hand-checked Fisher scores of the families added for #314.

The shared contract (``fisher_score_test.py``) checks moments; these tests pin
exact values and the behavior that contract cannot reach: wrappers that
cannot be sampled, sparse forms, and lag-two chains.
"""

import itertools
from typing import Any

import numpy as np
import pytest
import scipy.sparse

from dmx.stats import (
    CategoricalDistribution,
    CompositeDistribution,
    ConditionalDistribution,
    DiracMixtureDistribution,
    GaussianDistribution,
    IntegerBernoulliEditDistribution,
    IntegerBernoulliSetDistribution,
    IntegerCategoricalDistribution,
    IntegerMarkovChainDistribution,
    IntegerStepBernoulliEditDistribution,
    NullDistribution,
    PoissonDistribution,
    SpearmanRankingDistribution,
    SpikeAndSlabDistribution,
    VonMisesFisherDistribution,
    WeightedDistribution,
)
from dmx.stats.select import SelectDistribution
from dmx.utils.fisher import FisherScoreOptions

SPARSE = FisherScoreOptions(dense_category_limit=1)


def _encode(dist: Any, data: list) -> Any:
    return dist.dist_to_encoder().seq_encode(data)


def _scores(dist: Any, data: list, options: Any = None) -> np.ndarray:
    scores = dist.seq_fisher_score(_encode(dist, data), options)
    if scipy.sparse.issparse(scores):
        scores = scores.toarray()
    return np.asarray(scores)


def _sparse_scores(dist: Any, data: list) -> np.ndarray:
    """Return the score under ``SPARSE`` options, checking that it is CSR."""
    scores = dist.seq_fisher_score(_encode(dist, data), SPARSE)
    assert scipy.sparse.issparse(scores)
    return np.asarray(scores.toarray())


# --- Integer Bernoulli sets ---------------------------------------------------


def test_integer_bernoulli_set_values() -> None:
    p = np.array([0.25, 0.5])
    dist = IntegerBernoulliSetDistribution(np.log(p))
    scores = _scores(dist, [[0], [], [0, 1], [1, 7]])
    inv_sd = 1.0 / np.sqrt(p * (1.0 - p))
    expected = np.array(
        [
            [(1 - p[0]) * inv_sd[0], -p[1] * inv_sd[1]],
            [-p[0] * inv_sd[0], -p[1] * inv_sd[1]],
            [(1 - p[0]) * inv_sd[0], (1 - p[1]) * inv_sd[1]],
            # 7 is outside the support and ignored.
            [-p[0] * inv_sd[0], (1 - p[1]) * inv_sd[1]],
        ]
    )
    np.testing.assert_allclose(scores, expected)
    assert dist.fisher_dim() == 2


def test_integer_bernoulli_set_sparse_differs_by_constant() -> None:
    dist = IntegerBernoulliSetDistribution(np.log([0.3, 0.6, 0.15]))
    data = [[0], [1, 2], []]
    dense = _scores(dist, data)
    sparse = _sparse_scores(dist, data)
    diff = dense - sparse
    np.testing.assert_allclose(diff, np.tile(diff[0], (3, 1)))


# --- Edit sets ----------------------------------------------------------------


EDIT_PMAT = np.log([[0.2, 0.7], [0.5, 0.4]])


def test_edit_set_values_and_init_block() -> None:
    init = IntegerBernoulliSetDistribution(np.log([0.4, 0.5]))
    dist = IntegerBernoulliEditDistribution(EDIT_PMAT, init_dist=init)
    # integer 0: absent -> present (q = 0.2); integer 1: present -> absent
    # (q = 0.4).
    data = [([1], [0]), ([0, 1], [0, 1]), ([], [])]
    scores = _scores(dist, data)
    sd = np.sqrt(np.array([0.2 * 0.8, 0.4 * 0.6]))
    np.testing.assert_allclose(
        scores[0, 2:], [(1 - 0.2) / sd[0], (0 - 0.4) / sd[1]], rtol=1e-12
    )
    # Kept present at integer 0 uses q = 0.7; integer 1 kept: q = 0.4.
    sd_kept = np.sqrt(np.array([0.7 * 0.3, 0.4 * 0.6]))
    np.testing.assert_allclose(
        scores[1, 2:], [(1 - 0.7) / sd_kept[0], (1 - 0.4) / sd_kept[1]], rtol=1e-12
    )
    # Absent in both sets uses the absent -> present probability.
    np.testing.assert_allclose(
        scores[2, 2:],
        [-0.2 / np.sqrt(0.2 * 0.8), -0.5 / np.sqrt(0.5 * 0.5)],
        rtol=1e-12,
    )
    expected_init = _scores(init, [[1], [0, 1], []])
    np.testing.assert_allclose(scores[:, :2], expected_init)
    assert dist.fisher_dim() == 4
    assert dist.fisher_field_slices() == {"init": slice(0, 2), "edits": slice(2, 4)}


def test_edit_set_variants_agree_and_sparse_is_offset_free() -> None:
    init = IntegerBernoulliSetDistribution(np.log([0.4, 0.5]))
    plain = IntegerBernoulliEditDistribution(EDIT_PMAT, init_dist=init)
    step = IntegerStepBernoulliEditDistribution(EDIT_PMAT, init_dist=init)
    data = [([1], [0]), ([0, 1], [0]), ([], [1])]
    np.testing.assert_array_equal(_scores(plain, data), _scores(step, data))
    dense = _scores(plain, data)[:, 2:]
    sparse = _sparse_scores(plain, data)
    diff = dense - sparse[:, 2:]
    np.testing.assert_allclose(diff, np.tile(diff[0], (3, 1)))


def test_edit_set_four_column_matrix_is_normalized() -> None:
    # absent|absent, absent|present, present|absent, present|present, unnormalized.
    four = np.log([[0.4, 0.3, 0.1, 0.3]])
    two = np.log([[0.2, 0.5]])
    a = IntegerBernoulliEditDistribution(four, init_dist=NullDistribution())
    b = IntegerBernoulliEditDistribution(two, init_dist=NullDistribution())
    data = [([], [0]), ([0], [])]
    np.testing.assert_allclose(_scores(a, data), _scores(b, data))


# --- Von Mises-Fisher ---------------------------------------------------------


def test_vmf_circle_matches_numerical_moments() -> None:
    kappa, mu = 2.0, np.array([0.0, 1.0])
    dist = VonMisesFisherDistribution(mu, kappa)
    # Moments of (cos t, sin t) under exp(kappa sin t), by quadrature.
    theta = np.linspace(0.0, 2.0 * np.pi, 20001)[:-1]
    x = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    w = np.exp(kappa * (x @ mu))
    w /= w.sum()
    mean = w @ x
    cov = (x - mean).T @ ((x - mean) * w[:, None])
    values, vectors = np.linalg.eigh(cov)
    whiten = vectors @ np.diag(values**-0.5) @ vectors.T
    data = [[0.6, 0.8], [1.0, 0.0], [0.0, -1.0]]
    np.testing.assert_allclose(
        _scores(dist, data), (np.array(data) - mean) @ whiten, atol=1e-9
    )


def test_vmf_zero_concentration_is_scaled_data() -> None:
    dist = VonMisesFisherDistribution(np.eye(4)[0], 0.0)
    data = [[0.0, 1.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]]
    np.testing.assert_allclose(_scores(dist, data), 2.0 * np.array(data))


def test_vmf_normalizes_mean_direction_and_stays_finite_when_concentrated() -> None:
    dist = VonMisesFisherDistribution([3.0, 0.0, 0.0], 5.0e3)
    scores = _scores(dist, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert np.all(np.isfinite(scores))


# --- Spike and slab, Spearman, Dirac mixture ----------------------------------


def test_spike_and_slab_is_bernoulli_in_spike_indicator() -> None:
    dist = SpikeAndSlabDistribution(2, 6, 0.3)
    scores = _scores(dist, [2, 0, 5])
    sd = np.sqrt(0.3 * 0.7)
    np.testing.assert_allclose(scores[:, 0], [0.7 / sd, -0.3 / sd, -0.3 / sd])
    assert dist.fisher_dim() == 1


def test_spearman_whitens_exactly_over_all_permutations() -> None:
    dist = SpearmanRankingDistribution([0.0, 1.0, 2.0], rho=0.5)
    perms = np.array(list(itertools.permutations(range(3))))
    scores = _scores(dist, perms.tolist())
    probs = np.exp([dist.log_density(list(p)) for p in perms])
    assert probs.sum() == pytest.approx(1.0)
    assert probs @ scores == pytest.approx(np.zeros(3), abs=1e-12)
    cov = (scores * probs[:, None]).T @ scores
    # Ranks sum to a constant: a projector of rank dim - 1.
    np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(cov)), [0, 1, 1], atol=1e-10)
    assert dist.fisher_dim() == 3


def test_dirac_mixture_dimension_and_determinism() -> None:
    dist = DiracMixtureDistribution(PoissonDistribution(3.0), 0.7, v=0)
    assert dist.fisher_dim() == 3
    assert dist.fisher_field_slices() == {"weights": slice(0, 2), "dist": slice(2, 3)}
    first = _scores(dist, [0, 1, 4])
    np.testing.assert_array_equal(first, _scores(dist, [0, 1, 4]))
    # A record's score depends only on the model, not on the batch.
    np.testing.assert_array_equal(first[1:2], _scores(dist, [1]))


# --- Wrappers -----------------------------------------------------------------


def test_weighted_scales_child_score_by_weight() -> None:
    child = GaussianDistribution(1.0, 4.0)
    dist = WeightedDistribution(child)
    values = [0.5, 3.0, -1.0]
    weights = [1.0, 2.0, 0.0]
    scores = _scores(dist, list(zip(values, weights)))
    base = _scores(child, values)
    np.testing.assert_allclose(scores, base * np.array(weights)[:, None])
    assert dist.fisher_dim() == 2
    assert dist.fisher_field_slices() == child.fisher_field_slices()


def test_select_places_each_record_in_its_routes_block() -> None:
    children = [GaussianDistribution(0.0, 1.0), PoissonDistribution(3.0)]
    # Route by the sign of the value; Poisson sees only nonnegative integers.
    dist = SelectDistribution(children, lambda x: 0 if x < 0 else 1)
    data = [2, -1.5, 4, -0.5]
    scores = _scores(dist, data)
    assert scores.shape == (4, 3)
    np.testing.assert_allclose(scores[[1, 3], :2], _scores(children[0], [-1.5, -0.5]))
    np.testing.assert_array_equal(scores[[1, 3], 2:], 0.0)
    np.testing.assert_allclose(scores[[0, 2], 2:], _scores(children[1], [2, 4]))
    np.testing.assert_array_equal(scores[[0, 2], :2], 0.0)
    assert dist.fisher_field_slices() == {
        "route_0": slice(0, 2),
        "route_1": slice(2, 3),
    }


def test_select_ignores_route_order_of_appearance() -> None:
    children = [PoissonDistribution(1.0), PoissonDistribution(5.0)]
    dist = SelectDistribution(children, lambda x: int(x >= 3))
    # Route 1 appears first in the batch.
    scores = _scores(dist, [4, 0])
    np.testing.assert_allclose(scores[0, 1], _scores(children[1], [4])[0, 0])
    np.testing.assert_allclose(scores[1, 0], _scores(children[0], [0])[0, 0])
    assert scores[0, 0] == 0.0 and scores[1, 1] == 0.0


def _conditional(**kwargs: Any) -> ConditionalDistribution:
    return ConditionalDistribution(
        {"u": GaussianDistribution(0.0, 1.0), "v": PoissonDistribution(2.0)},
        **kwargs,
    )


def test_conditional_blocks_follow_given_then_keys_then_default() -> None:
    given = CategoricalDistribution({"u": 0.6, "v": 0.3, "w": 0.1})
    dist = _conditional(given_dist=given, default_dist=GaussianDistribution(5.0, 2.0))
    data = [("u", 0.5), ("v", 3), ("w", 4.0), ("u", -1.0)]
    scores = _scores(dist, data)
    assert dist.fisher_dim() == 3 + 2 + 1 + 2
    np.testing.assert_allclose(scores[:, :3], _scores(given, [d[0] for d in data]))
    np.testing.assert_allclose(
        scores[[0, 3], 3:5], _scores(dist.dmap["u"], [0.5, -1.0])
    )
    np.testing.assert_allclose(scores[[1], 5:6], _scores(dist.dmap["v"], [3]))
    np.testing.assert_allclose(scores[[2], 6:8], _scores(dist.default_dist, [4.0]))
    # Everything outside a record's own blocks is zero.
    assert np.all(scores[[0, 3], 5:] == 0.0)
    assert np.all(scores[1, 3:5] == 0.0) and np.all(scores[1, 6:] == 0.0)
    assert np.all(scores[2, 3:6] == 0.0)
    assert list(dist.fisher_field_slices()) == [
        "given",
        "key=u",
        "key=v",
        "default",
    ]


def test_conditional_unknown_key_without_default_is_zero() -> None:
    dist = _conditional()
    scores = _scores(dist, [("u", 0.5), ("z", 1.0), ("v", 2)])
    assert dist.fisher_dim() == 3
    np.testing.assert_array_equal(scores[1], 0.0)
    np.testing.assert_allclose(scores[2, 2:], _scores(dist.dmap["v"], [2])[0])


# --- Integer Markov chains ----------------------------------------------------


def _chain(lag: int, **kwargs: Any) -> IntegerMarkovChainDistribution:
    cond = np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3], [0.3, 0.3, 0.4]])
    if lag == 2:
        cond = np.vstack([cond, cond, cond])
    return IntegerMarkovChainDistribution(3, cond, lag=lag, **kwargs)


def test_integer_markov_chain_transition_values() -> None:
    dist = _chain(1)
    # 0 -> 1 -> 1 -> 2: transitions 0->1, 1->1, 1->2.
    scores = _scores(dist, [[0, 1, 1, 2]])
    cond = dist.cond_dist
    zero = np.zeros(3)
    row0 = (np.eye(3)[1] / np.sqrt(cond[0]) - np.sqrt(cond[0])) / 1.0
    row1 = (
        np.eye(3)[1] / np.sqrt(cond[1])
        + np.eye(3)[2] / np.sqrt(cond[1])
        - 2 * np.sqrt(cond[1])
    ) / np.sqrt(2.0)
    np.testing.assert_allclose(scores[0], np.concatenate([row0, row1, zero]))
    assert dist.fisher_dim() == 9
    assert dist.fisher_field_slices() == {"IntegerMarkovChainDistribution": slice(0, 9)}


def test_integer_markov_chain_lag_two_layout() -> None:
    init = CompositeDistribution(
        (
            IntegerCategoricalDistribution(0, [0.3, 0.4, 0.3]),
            IntegerCategoricalDistribution(0, [0.3, 0.4, 0.3]),
        )
    )
    dist = _chain(2, init_dist=init, len_dist=IntegerCategoricalDistribution(1, [1.0]))
    assert dist.fisher_dim() == 6 + 27 + 1
    scores = _scores(dist, [[0, 1, 2], [2, 2]])
    assert scores.shape == (2, 34)
    # [0, 1, 2]: one transition out of context (0, 1) = row 1, to state 2.
    cond = dist.cond_dist[1]
    block = np.eye(3)[2] / np.sqrt(cond) - np.sqrt(cond)
    np.testing.assert_allclose(scores[0, 6 + 3 : 6 + 6], block)
    # [2, 2] has no transitions, so every transition block is zero.
    np.testing.assert_array_equal(scores[1, 6:33], 0.0)
    assert list(dist.fisher_field_slices()) == ["initial", "transitions", "length"]


def test_integer_markov_chain_sparse_differs_by_visit_scaled_constant() -> None:
    dist = _chain(1)
    data = [[0, 1, 1, 2, 0], [2, 2]]
    dense = _scores(dist, data)
    sparse = _sparse_scores(dist, data)
    diff = dense - sparse
    # Offset-free rows omit sqrt(c_r) * sqrt(P_r) per visited context, so the
    # difference is -sqrt(c_r) sqrt(P_r) for the c_r transitions out of r.
    visits = np.array([[1, 2, 1], [0, 0, 1]])  # transitions out of states 0, 1, 2
    expected = np.hstack(
        [np.sqrt(visits[:, [r]]) * np.sqrt(dist.cond_dist[r]) for r in range(3)]
    )
    np.testing.assert_allclose(diff, -expected, atol=1e-12)


def test_integer_markov_chain_rejects_marginal_scaling() -> None:
    dist = _chain(1)
    with pytest.raises(ValueError, match="conditional"):
        dist.seq_fisher_score(
            _encode(dist, [[0, 1]]), FisherScoreOptions(sequence_scaling="marginal")
        )
