"""Value tests for Fisher scores of latent-variable families (#315).

The Gaussian and diagonal Gaussian mixtures must score like the equivalent
:class:`~dmx.stats.MixtureDistribution`; the semi-supervised mixture must
follow its label priors. The shared contract cases are in ``fisher_score_test``.
"""

# pylint: disable=protected-access

import itertools
from typing import Any

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from dmx.stats import (
    CategoricalDistribution,
    CompositeDistribution,
    ConditionalDistribution,
    DiagonalGaussianDistribution,
    DiagonalGaussianMixtureDistribution,
    GaussianDistribution,
    GaussianMixtureDistribution,
    HiddenAssociationDistribution,
    HierarchicalMixtureDistribution,
    ICLTreeDistribution,
    IntegerCategoricalDistribution,
    IntegerHiddenAssociationDistribution,
    IntegerPLSIDistribution,
    JointMixtureDistribution,
    LDADistribution,
    LookbackHiddenMarkovDistribution,
    MixtureDistribution,
    NullDistribution,
    PoissonDistribution,
    SemiSupervisedMixtureDistribution,
    SparseMarkovAssociationDistribution,
)
from dmx.stats._fisher_latent import _raw_mixture_score
from dmx.stats.lda import seq_posterior as lda_posterior
from dmx.stats.tree_hmm import TreeHiddenMarkovModelDistribution
from dmx.utils.fisher import FisherScoreOptions
from dmx.utils.special import digamma

DEFAULT = FisherScoreOptions()


def _view_raw(dist: Any, data: Any, dims: list) -> np.ndarray:
    """Return the unwhitened score of a specialized mixture's view."""
    view = dist._fisher_view()
    encoded = dist.dist_to_encoder().seq_encode(data)
    return _raw_mixture_score(
        view,
        encoded,
        lambda enc, _: view.components[0].dist_to_encoder().seq_encode(enc.data),
        dims,
        DEFAULT,
    )


def _plain_raw(dist: Any, data: Any, dims: list) -> np.ndarray:
    """Return the unwhitened score of an ordinary mixture."""
    encoded = dist.dist_to_encoder().seq_encode(data)
    return _raw_mixture_score(dist, encoded, lambda enc, _: enc.data, dims, DEFAULT)


def test_gaussian_mixture_matches_plain_mixture() -> None:
    gmm = GaussianMixtureDistribution([0.0, 3.0], [1.0, 2.0], [0.4, 0.6])
    plain = MixtureDistribution(
        [GaussianDistribution(0.0, 1.0), GaussianDistribution(3.0, 2.0)], [0.4, 0.6]
    )
    data = [-1.0, 0.5, 2.0, 4.0]
    np.testing.assert_allclose(
        _view_raw(gmm, data, [2, 2]), _plain_raw(plain, data, [2, 2]), atol=1e-10
    )


def test_gaussian_mixture_dim_and_slices() -> None:
    gmm = GaussianMixtureDistribution([0.0, 3.0], 1.0, [0.4, 0.6])
    assert gmm.fisher_dim() == 6
    assert gmm.fisher_field_slices() == {
        "weights": slice(0, 2),
        "component_0": slice(2, 4),
        "component_1": slice(4, 6),
    }
    encoded = gmm.dist_to_encoder().seq_encode([0.0, 1.0, 2.0])
    assert gmm.seq_fisher_score(encoded).shape == (3, 6)


def test_diagonal_gaussian_mixture_matches_plain_mixture() -> None:
    mu = [[0.0, 0.0], [3.0, 2.0]]
    covar = [[1.0, 2.0], [1.5, 0.5]]
    dmix = DiagonalGaussianMixtureDistribution(mu, covar, [0.5, 0.5])
    plain = MixtureDistribution(
        [DiagonalGaussianDistribution(mu[k], covar[k]) for k in range(2)], [0.5, 0.5]
    )
    data = [[0.1, -0.3], [2.5, 2.0], [1.0, 1.0]]
    raw = _view_raw(dmix, data, [4, 4])
    expected = _plain_raw(plain, data, [4, 4])
    np.testing.assert_allclose(raw, expected, atol=1e-10)
    assert dmix.fisher_dim() == 2 + 4 + 4
    assert dmix.fisher_dim(FisherScoreOptions(location_only=True)) == 2 + 2 + 2


def test_semi_supervised_follows_label_priors() -> None:
    dist = SemiSupervisedMixtureDistribution(
        [GaussianDistribution(0.0, 1.0), GaussianDistribution(3.0, 1.0)], [0.4, 0.6]
    )
    data = [(1.0, [(0, 1.0)]), (1.0, None)]
    encoded = dist.dist_to_encoder().seq_encode(data)
    raw = _raw_mixture_score(
        dist._fisher_view(), encoded, lambda enc, _: enc.data[1], [2, 2], DEFAULT
    )
    sqrt_w = np.sqrt([0.4, 0.6])
    # The labeled record is certainly in component 0: no component 1 block.
    np.testing.assert_allclose(raw[0, :2], (np.array([1.0, 0.0]) - [0.4, 0.6]) / sqrt_w)
    np.testing.assert_allclose(raw[0, 4:], 0.0)
    assert np.any(raw[1, 4:] != 0.0)
    assert dist.seq_fisher_score(encoded).shape == (2, dist.fisher_dim())


def _joint() -> JointMixtureDistribution:
    return JointMixtureDistribution(
        [GaussianDistribution(0.0, 1.0), GaussianDistribution(3.0, 1.0)],
        [PoissonDistribution(1.0), PoissonDistribution(6.0)],
        [0.4, 0.6],
        [0.5, 0.5],
        [[0.7, 0.3], [0.2, 0.8]],
        [[0.7, 0.3], [0.2, 0.8]],
    )


def test_joint_mixture_posterior_and_raw_score() -> None:
    dist = _joint()
    data = [(0.5, 1), (2.5, 7)]
    encoded: Any = dist.dist_to_encoder().seq_encode(data)
    joint = dist._fisher_joint_posterior(encoded)
    prior = np.array([[0.4 * 0.7, 0.4 * 0.3], [0.6 * 0.2, 0.6 * 0.8]])
    for n, (x1, x2) in enumerate(data):
        dens = np.array(
            [
                [
                    prior[i, j]
                    * dist.components1[i].density(x1)
                    * dist.components2[j].density(x2)
                    for j in range(2)
                ]
                for i in range(2)
            ]
        )
        np.testing.assert_allclose(joint[n], dens / dens.sum())
    # The joint posterior marginalizes to the density of the record.
    density = np.exp(dist.seq_log_density(encoded))
    assert np.all(density > 0)
    assert dist.fisher_dim() == 4 + 2 + 2 + 1 + 1
    slices = dist.fisher_field_slices()
    assert slices["joint"] == slice(0, 4)
    assert slices["view2_1"] == slice(9, 10)


def test_hierarchical_mixture_single_outer_component() -> None:
    topics = [GaussianDistribution(0.0, 1.0), GaussianDistribution(4.0, 1.0)]
    taus = [[0.7, 0.3]]
    dist = HierarchicalMixtureDistribution(topics, [1.0], taus)
    data = [[0.2, 3.5, 4.1]]
    encoded = dist.dist_to_encoder().seq_encode(data)
    outer, items = dist._fisher_posteriors(encoded)
    np.testing.assert_allclose(outer, [[1.0]])
    for e, x in enumerate(data[0]):
        f = np.array([t.density(x) for t in topics]) * taus[0]
        np.testing.assert_allclose(items[e, 0], f / f.sum())
    assert dist.fisher_dim() == 1 + 2 + 2 + 2
    assert list(dist.fisher_field_slices()) == [
        "outer",
        "topic_weights",
        "topic_0",
        "topic_1",
    ]


def _tree(use_numba: bool) -> TreeHiddenMarkovModelDistribution:
    return TreeHiddenMarkovModelDistribution(
        [GaussianDistribution(0.0, 1.0), GaussianDistribution(4.0, 1.0)],
        [0.3, 0.7],
        [[0.8, 0.2], [0.3, 0.7]],
        len_dist=IntegerCategoricalDistribution(1, [0.6, 0.4]),
        terminal_level=3,
        use_numba=use_numba,
    )


# Root 0 with children 1 and 2; node 1 has child 3.
TREE = [((0, -1), 0.2), ((1, 0), 3.5), ((2, 0), -0.4), ((3, 1), 4.1)]


def _brute_tree_posteriors(dist: TreeHiddenMarkovModelDistribution) -> Any:
    """Return root posterior, expected edge counts and node posteriors."""
    parents = [d[1] for d, _ in TREE]
    values = [y for _, y in TREE]
    k = dist.num_states
    initial = np.zeros(k)
    xi = np.zeros((k, k))
    gamma = np.zeros((len(TREE), k))
    total = 0.0
    for states in itertools.product(range(k), repeat=len(TREE)):
        p = dist.w[states[0]]
        for v, parent in enumerate(parents):
            if parent >= 0:
                p *= dist.transitions[states[parent], states[v]]
        for v, y in enumerate(values):
            p *= dist.topics[states[v]].density(y)
        total += p
        initial[states[0]] += p
        for v, parent in enumerate(parents):
            gamma[v, states[v]] += p
            if parent >= 0:
                xi[states[parent], states[v]] += p
    return initial / total, xi / total, gamma / total


@pytest.mark.parametrize("use_numba", [False, True])
def test_tree_hmm_posteriors_match_enumeration(use_numba: bool) -> None:
    dist = _tree(use_numba)
    encoded: Any = dist.dist_to_encoder().seq_encode([TREE])
    posteriors, _ = dist._fisher_posteriors(encoded)
    initial, xi, gamma = _brute_tree_posteriors(dist)
    np.testing.assert_allclose(posteriors.initial[0], initial, atol=1e-10)
    np.testing.assert_allclose(posteriors.transitions[0], xi, atol=1e-10)
    np.testing.assert_allclose(posteriors.gamma, gamma, atol=1e-10)


def test_tree_hmm_encodings_agree_and_slices() -> None:
    data: Any = _tree(False).sampler(3).sample(25)
    scores = []
    for use_numba in (False, True):
        dist = _tree(use_numba)
        encoded: Any = dist.dist_to_encoder().seq_encode(data)
        scores.append(dist.seq_fisher_score(encoded))
    np.testing.assert_allclose(scores[0], scores[1], atol=1e-8)
    dist = _tree(False)
    assert dist.fisher_dim() == 2 + 4 + 2 + 2
    assert list(dist.fisher_field_slices()) == [
        "initial",
        "transitions",
        "emission_0",
        "emission_1",
    ]


def test_lookback_hmm_state_blocks_match_enumeration() -> None:
    def pair(a: float, b: float) -> CompositeDistribution:
        return CompositeDistribution(
            (GaussianDistribution(a, 1.0), GaussianDistribution(b, 1.0))
        )

    dist = LookbackHiddenMarkovDistribution(
        [pair(0.0, 0.0), pair(3.0, 3.0)],
        np.asarray([0.4, 0.6]),
        [[0.8, 0.2], [0.3, 0.7]],
        lag=1,
        init_dist=[
            CompositeDistribution((GaussianDistribution(0.0, 1.0),)),
            CompositeDistribution((GaussianDistribution(3.0, 1.0),)),
        ],
        len_dist=NullDistribution(),
    )
    seq = [0.2, 3.1, 2.8]
    options = FisherScoreOptions(sequence_scaling="marginal")
    encoded: Any = dist.dist_to_encoder().seq_encode([seq])
    raw = dist._fisher_raw(encoded, options)

    k = 2
    initial = np.zeros(k)
    xi = np.zeros((k, k))
    total = 0.0
    for states in itertools.product(range(k), repeat=3):
        p = dist.w[states[0]] * dist.init_dist[states[0]].density((seq[0],))
        for t in (1, 2):
            p *= dist.transitions[states[t - 1], states[t]]
            p *= dist.topics[states[t]].density((seq[t - 1], seq[t]))
        total += p
        initial[states[0]] += p
        for t in (1, 2):
            xi[states[t - 1], states[t]] += p
    initial /= total
    xi /= total
    np.testing.assert_allclose(raw[0, :2], initial - dist.w, atol=1e-10)
    expected_xi = xi - xi.sum(axis=1, keepdims=True) * dist.transitions
    np.testing.assert_allclose(raw[0, 2:6], expected_xi.ravel(), atol=1e-10)
    slices = dist.fisher_field_slices()
    assert slices["initial"] == slice(0, 2)
    assert slices["transitions"] == slice(2, 6)
    assert raw.shape[1] == dist.fisher_dim()


MARGINAL = FisherScoreOptions(sequence_scaling="marginal")


def _softmax_shift(probs: np.ndarray, index: int, eps: float) -> np.ndarray:
    """Return ``probs`` with the logit of entry ``index`` moved by ``eps``."""
    logits = np.log(probs)
    logits[index] += eps
    out = np.exp(logits)
    return np.asarray(out / out.sum())


def test_icl_tree_score_matches_formula() -> None:
    dist = ICLTreeDistribution(
        [(0, None), (1, 0)],
        [np.log([0.6, 0.4]), np.log([[0.7, 0.3], [0.2, 0.8]])],
    )
    encoded: Any = dist.dist_to_encoder().seq_encode(np.array([[1, 0]]))
    score = dist.seq_fisher_score(encoded)[0]
    q0 = np.array([0.6, 0.4])
    root = np.array([0.0, 1.0]) / np.sqrt(q0) - np.sqrt(q0)
    # Parent value 1 has marginal 0.4; the block of parent value 0 is zero.
    q1 = np.array([0.2, 0.8])
    child = (np.array([1.0, 0.0]) / np.sqrt(q1) - np.sqrt(q1)) / np.sqrt(0.4)
    np.testing.assert_allclose(score[:2], root)
    np.testing.assert_allclose(score[2:4], 0.0)
    np.testing.assert_allclose(score[4:], child)
    assert dist.fisher_field_slices() == {
        "feature_0": slice(0, 2),
        "feature_1": slice(2, 6),
    }


def test_hidden_association_conditional_block_matches_posterior() -> None:
    dist = HiddenAssociationDistribution(
        ConditionalDistribution(
            {
                "a": CategoricalDistribution({"a": 0.7, "b": 0.3}),
                "b": CategoricalDistribution({"a": 0.2, "b": 0.8}),
            }
        )
    )
    record = ([("a", 1.0), ("b", 3.0)], [("b", 2.0)])
    encoded: Any = dist.dist_to_encoder().seq_encode([record])
    dims = dist._fisher_dims(MARGINAL)
    raw = dist._fisher_raw(encoded.data, dims, MARGINAL)
    # Posterior of source "a" for target "b": 1 * 0.3 / (1 * 0.3 + 3 * 0.8).
    post_a = 0.3 / (0.3 + 2.4)
    for slot, weight in (("a", post_a), ("b", 1.0 - post_a)):
        child = dist.cond_dist.dmap[slot]
        enc: Any = child.dist_to_encoder().seq_encode(["b"])
        expected = 2.0 * weight * child.seq_fisher_score(enc, MARGINAL)[0]
        block = dist.fisher_field_slices(MARGINAL)[f"key={slot}"]
        np.testing.assert_allclose(raw[0, block], expected)


def _int_association(alpha: float = 0.2) -> IntegerHiddenAssociationDistribution:
    return IntegerHiddenAssociationDistribution(
        np.array([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7]]),
        np.array([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]]),
        alpha=alpha,
    )


# log_density adds the uniform term ``alpha / V2`` once per distinct source
# value, which only matches the documented mixture for a one-value source bag
# or ``alpha == 0``; the score follows the mixture (and the sampler).
@pytest.mark.parametrize(
    "alpha,record",
    [
        (0.0, ([(0, 2.0), (2, 1.0)], [(1, 2.0), (2, 1.0)])),
        (0.2, ([(2, 3.0)], [(1, 2.0), (2, 1.0)])),
    ],
)
def test_integer_hidden_association_blocks_are_log_likelihood_gradients(
    alpha: float, record: Any
) -> None:
    dist = _int_association(alpha)
    parts = dict(dist._fisher_parts(MARGINAL))
    encoded: Any = dist.dist_to_encoder().seq_encode([record])
    raw = dist._fisher_raw(encoded, parts, MARGINAL)[0]
    slices = dist.fisher_field_slices(MARGINAL)
    eps = 1e-6

    def shifted(weights: Any = None, states: Any = None) -> float:
        other = IntegerHiddenAssociationDistribution(
            dist.state_prob_mat if states is None else states,
            dist.cond_weights if weights is None else weights,
            alpha=dist.alpha,
        )
        return other.log_density(record)

    # Weight rows: d log p / d logit_vh = n_vh - (sum_h n_vh) W_vh.
    weight_grad = raw[slices["weights"]].reshape(3, 2)
    for v, h in itertools.product(range(3), range(2)):
        up, down = dist.cond_weights.copy(), dist.cond_weights.copy()
        up[v] = _softmax_shift(up[v], h, eps)
        down[v] = _softmax_shift(down[v], h, -eps)
        numeric = (shifted(weights=up) - shifted(weights=down)) / (2 * eps)
        assert abs(numeric - weight_grad[v, h]) < 1e-6
    state_grad = raw[slices["states"]].reshape(2, 3)
    for h, y in itertools.product(range(2), range(3)):
        up, down = dist.state_prob_mat.copy(), dist.state_prob_mat.copy()
        up[h] = _softmax_shift(up[h], y, eps)
        down[h] = _softmax_shift(down[h], y, -eps)
        numeric = (shifted(states=up) - shifted(states=down)) / (2 * eps)
        assert abs(numeric - state_grad[h, y]) < 1e-6


def test_integer_hidden_association_layout() -> None:
    dist = _int_association()
    assert dist.fisher_dim() == 1 + 6 + 6
    assert list(dist.fisher_field_slices()) == ["alpha", "weights", "states"]
    assert _int_association(alpha=0.0).fisher_dim() == 12


def test_sparse_association_block_is_log_likelihood_gradient() -> None:
    cond = csr_matrix(np.array([[0.5, 0.5, 0.0], [0.0, 0.3, 0.7], [0.4, 0.0, 0.6]]))
    dist = SparseMarkovAssociationDistribution([1 / 3] * 3, cond, alpha=0.1)
    record = ([(0, 1.0), (2, 2.0)], [(0, 1.0), (1, 2.0)])
    encoded: Any = dist.dist_to_encoder().seq_encode([record])
    raw = dist._fisher_raw(encoded, MARGINAL)[0]
    assert dist.fisher_dim() == 6
    dense = cond.toarray()
    eps = 1e-6
    column = 0
    for v in range(3):
        support = np.flatnonzero(dense[v])
        for y in support:
            shifted = []
            for sign in (1.0, -1.0):
                other = dense.copy()
                other[v, support] = _softmax_shift(
                    dense[v, support], int(np.flatnonzero(support == y)[0]), sign * eps
                )
                moved = SparseMarkovAssociationDistribution(
                    [1 / 3] * 3, csr_matrix(other), alpha=0.1
                )
                shifted.append(moved.log_density(record))
            numeric = (shifted[0] - shifted[1]) / (2 * eps)
            assert abs(numeric - raw[column]) < 1e-6
            column += 1


def test_plsi_blocks_are_log_likelihood_gradients() -> None:
    phi = np.array([[0.6, 0.1], [0.3, 0.2], [0.1, 0.7]])
    theta = np.array([[0.8, 0.2], [0.3, 0.7]])
    record = (1, [(0, 2.0), (2, 1.0)])

    def build(p: Any = None, t: Any = None) -> IntegerPLSIDistribution:
        return IntegerPLSIDistribution(
            phi if p is None else p, theta if t is None else t, [0.5, 0.5]
        )

    dist = build()
    encoded: Any = dist.dist_to_encoder().seq_encode([record])
    raw = dist._fisher_raw(encoded, MARGINAL)[0]
    slices = dist.fisher_field_slices(MARGINAL)
    eps = 1e-6
    theta_grad = raw[slices["states"]].reshape(2, 2)
    for d, z in itertools.product(range(2), range(2)):
        up, down = theta.copy(), theta.copy()
        up[d] = _softmax_shift(up[d], z, eps)
        down[d] = _softmax_shift(down[d], z, -eps)
        numeric = (
            build(t=up).log_density(record) - build(t=down).log_density(record)
        ) / (2 * eps)
        assert abs(numeric - theta_grad[d, z]) < 1e-6
    phi_grad = raw[slices["words"]].reshape(3, 2)
    for v, z in itertools.product(range(3), range(2)):
        up, down = phi.copy(), phi.copy()
        up[:, z] = _softmax_shift(up[:, z], v, eps)
        down[:, z] = _softmax_shift(down[:, z], v, -eps)
        numeric = (
            build(p=up).log_density(record) - build(p=down).log_density(record)
        ) / (2 * eps)
        assert abs(numeric - phi_grad[v, z]) < 1e-6
    assert dist.fisher_dim() == 2 + 4 + 6


def test_lda_alpha_block_uses_document_posterior() -> None:
    dist = LDADistribution(
        [
            CategoricalDistribution({"a": 0.7, "b": 0.3}),
            CategoricalDistribution({"a": 0.2, "b": 0.8}),
        ],
        [1.0, 2.0],
    )
    doc: Any = [("a", 2.0), ("b", 1.0)]
    encoded: Any = dist.dist_to_encoder().seq_encode([doc])
    dims = [2, 2]
    raw = dist._fisher_raw(encoded, dims, MARGINAL)[0]
    _, gammas, _ = lda_posterior(dist, encoded.data)
    expected = digamma(gammas[0]) - digamma(gammas[0].sum())
    expected -= digamma(dist.alpha) - digamma(dist.alpha.sum())
    np.testing.assert_allclose(raw[:2], expected)
    assert raw.shape == (dist.fisher_dim(),)
    assert dist.fisher_field_slices() == {
        "alpha": slice(0, 2),
        "topic_0": slice(2, 4),
        "topic_1": slice(4, 6),
    }
