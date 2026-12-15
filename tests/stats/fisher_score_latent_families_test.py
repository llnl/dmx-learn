"""Value tests for Fisher scores of specialized mixtures (#315).

The Gaussian and diagonal Gaussian mixtures must score like the equivalent
:class:`~dmx.stats.MixtureDistribution`; the semi-supervised mixture must
follow its label priors. The shared contract cases are in ``fisher_score_test``.
"""

# pylint: disable=protected-access

from typing import Any

import numpy as np

from dmx.stats import (
    DiagonalGaussianDistribution,
    DiagonalGaussianMixtureDistribution,
    GaussianDistribution,
    GaussianMixtureDistribution,
    MixtureDistribution,
    SemiSupervisedMixtureDistribution,
)
from dmx.stats._fisher_latent import _raw_mixture_score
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
