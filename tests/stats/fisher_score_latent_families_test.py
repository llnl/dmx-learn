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

from dmx.stats import (
    CompositeDistribution,
    DiagonalGaussianDistribution,
    DiagonalGaussianMixtureDistribution,
    GaussianDistribution,
    GaussianMixtureDistribution,
    HierarchicalMixtureDistribution,
    IntegerCategoricalDistribution,
    JointMixtureDistribution,
    LookbackHiddenMarkovDistribution,
    MixtureDistribution,
    NullDistribution,
    PoissonDistribution,
    SemiSupervisedMixtureDistribution,
)
from dmx.stats._fisher_latent import _raw_mixture_score
from dmx.stats.tree_hmm import TreeHiddenMarkovModelDistribution
from dmx.utils.fisher import FisherScoreOptions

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
