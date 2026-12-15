r"""Provide von Mises--Fisher distributions and estimation utilities.

``VonMisesFisherDistribution`` models unit vectors on :math:`S^{p-1}` with
mean direction :math:`\mu` and concentration :math:`\kappa`. The module also
provides sampling, weighted sufficient statistics, maximum-likelihood
estimation, and sequence encoding for directional observations.
"""

import sys
from typing import Any, Dict, Optional, Sequence, Set, Tuple, Union

import numpy as np
import scipy.linalg
from numpy.random import RandomState

import dmx.utils.vector as vec
from dmx.arithmetic import exp, maxrandint, pi
from dmx.stats.pdist import (
    DataSequenceEncoder,
    DistributionSampler,
    EncodedDataSequence,
    ParameterEstimator,
    SequenceEncodableProbabilityDistribution,
    SequenceEncodableStatisticAccumulator,
    StatisticAccumulatorFactory,
)
from dmx.utils._fisher_kernels import vmf_score
from dmx.utils.fisher import FisherScoreArray, FisherScoreOptions
from dmx.utils.special import gammaln, ive


def lniv_z(v: float, ln_z: float) -> float:
    """Compute the modified Bessel approximation for large ``z``.

    Args:
        v (float): Order of the Bessel function.
        ln_z (float): Logarithm of z.

    Returns:
        float: Approximation of the modified Bessel function.
    """
    return float(v * (ln_z - np.log(2.0)) - gammaln(np.exp(ln_z) + 1.0))


def lniv_h(v: float, ln_z: float) -> float:
    """Compute the modified Bessel approximation for small ``z``.

    Args:
        v (float): Order of the Bessel function.
        ln_z (float): Logarithm of z.

    Returns:
        float: Approximation of the modified Bessel function.
    """
    pt = ln_z * 0.0
    cc = 1.0
    rv = 1.0
    for i in range(10):
        num = np.log(4.0 * v * v - (2 * i + 1) ** 2)
        den = np.log((i + 1) * 8) + ln_z
        cc *= 1.0
        pt += num - den
        rv += cc * np.exp(pt)
    rv = np.log(rv)
    rv += np.exp(ln_z) - 0.5 * (np.log(2.0 * np.pi) + ln_z)
    return float(rv)


def lniv(v: float, ln_z: float) -> float:
    """Compute the log modified Bessel function of the first kind.

    Args:
        v (float): Order of the Bessel function.
        ln_z (float): Logarithm of z.

    Returns:
        float: Logarithm of the modified Bessel function.
    """
    z = np.exp(ln_z)
    if np.isfinite(ln_z):
        rv0 = ive(v, z)
        if rv0 == 0:
            rv = lniv_z(v, ln_z)
        elif np.isposinf(rv0):
            rv = lniv_h(v, ln_z)
        else:
            rv = np.log(rv0) + z
    else:
        rv = 0
    return rv


class VonMisesFisherDistribution(SequenceEncodableProbabilityDistribution):
    r"""Represent a von Mises--Fisher distribution on the unit sphere.

    For unit vectors ``x`` and ``mu`` in :math:`\mathbb{R}^p`, the log density is

    .. math::

       \log p(x \mid \mu, \kappa) = \log C_p(\kappa)
       + \kappa\mu^\mathsf{T}x.

    ``kappa`` is the nonnegative concentration: zero gives the uniform density
    and larger values concentrate mass around ``mu``. The constructor records,
    but does not normalize or validate, the supplied direction and concentration.

    Attributes:
        name (Optional[str]): Name for the distribution instance.
        dim (int): Dimension of the mean direction vector.
        mu (np.ndarray): Mean direction vector (norm should be 1.0).
        kappa (float): Positive concentration parameter.
        log_const (float): Normalizing constant for the vmf distribution.
        keys (Optional[str]): Optional keys for the distribution instance.
    """

    def __init__(
        self,
        mu: Union[Sequence[float], np.ndarray],
        kappa: float,
        name: Optional[str] = None,
        keys: Optional[str] = None,
    ) -> None:
        """Initialize a von Mises--Fisher distribution.

        Args:
            mu: Mean direction vector of shape ``(p,)``, expected to have unit norm.
            kappa: Nonnegative concentration parameter.
            name: Optional instance name.
            keys: Optional key for sharing sufficient statistics.
        """
        super().__init__()
        dim = len(mu)
        mu = np.asarray(mu).copy()

        if kappa > 0:
            log_kappa = float(np.log(kappa))
            cc = log_kappa * ((dim / 2.0) - 1) - lniv((dim / 2.0) - 1.0, log_kappa)

            log_kappa0 = -10000
            # This is a hack to identify the limiting constant as k -> 0
            cc0 = log_kappa0 * ((dim / 2.0) - 1) - lniv((dim / 2.0) - 1.0, log_kappa0)
            cc = (cc - cc0) + gammaln(dim / 2.0)
        else:
            cc = gammaln(dim / 2.0)

        self.name = name
        self.dim = dim
        self.mu = mu
        self.kappa = kappa
        self.log_const = float(cc - np.log(2.0 * pi) * (dim / 2.0))
        self.keys = keys

    def __str__(self) -> str:
        """Return an evaluable representation of the distribution."""
        s1 = repr(list(self.mu))
        s2 = repr(self.kappa)
        s3 = repr(self.name)
        s4 = repr(self.keys)
        return f"VonMisesFisherDistribution({s1}, {s2}, name={s3}, keys={s4})"

    def density(self, x: Union[Sequence[float], np.ndarray]) -> float:
        """Evaluate the density at a unit vector of shape ``(p,)``."""
        return float(exp(self.log_density(x)))

    def log_density(self, x: Union[Sequence[float], np.ndarray]) -> float:
        """Evaluate the log density at a unit vector of shape ``(p,)``."""
        z = np.asarray(x).copy()
        return float(np.dot(z, self.mu) * self.kappa + self.log_const)

    def seq_log_density(self, x: "VonMisesFisherEncodedDataSequence") -> np.ndarray:
        """Evaluate log densities for an encoded ``(n, p)`` matrix."""
        if not isinstance(x, VonMisesFisherEncodedDataSequence):
            raise TypeError(
                "VonMisesFisherEncodedDataSequence required for seq_log_density()."
            )
        return np.asarray(np.dot(x.data, self.mu) * self.kappa + self.log_const)

    def seq_fisher_score(
        self,
        x: "VonMisesFisherEncodedDataSequence",
        options: Optional[FisherScoreOptions] = None,
    ) -> FisherScoreArray:
        r"""Return the whitened score of the unit vectors ``x``.

        The family is exponential in the natural parameter
        :math:`\theta = \kappa\mu` with sufficient statistic ``x``. Its mean
        is :math:`A\mu` with the Bessel ratio
        :math:`A = I_{p/2}(\kappa) / I_{p/2-1}(\kappa)`, and its covariance
        is :math:`(A/\kappa)(I - \mu\mu^\mathsf{T}) + (1 - A^2 - (p-1)A/\kappa)
        \mu\mu^\mathsf{T}`. The score is ``x - A mu`` multiplied by the inverse
        square root of that covariance, which has identity covariance under
        the distribution. ``mu`` is normalized first. At ``kappa = 0`` the
        score is ``sqrt(p) x``.

        Args:
            x: Encoded sequence containing ``N`` unit vectors.
            options: Accepted for the shared interface; unused.

        Returns:
            Array of shape ``(N, p)``.

        Raises:
            TypeError: If ``x`` is not a VonMisesFisherEncodedDataSequence.
        """
        if not isinstance(x, VonMisesFisherEncodedDataSequence):
            raise TypeError(
                "VonMisesFisherDistribution.seq_fisher_score() requires "
                "VonMisesFisherEncodedDataSequence."
            )
        return vmf_score(x.data, self.mu, self.kappa)

    def fisher_dim(self, options: Optional[FisherScoreOptions] = None) -> int:
        """Return the ambient dimension ``p``."""
        return int(self.dim)

    def sampler(self, seed: Optional[int] = None) -> "VonMisesFisherSampler":
        """Create a sampler, optionally initialized with ``seed``."""
        return VonMisesFisherSampler(self, seed)

    def estimator(
        self, pseudo_count: Optional[float] = None
    ) -> "VonMisesFisherEstimator":
        """Create an unregularized estimator.

        ``pseudo_count`` is accepted for protocol compatibility but is not used.
        """
        if pseudo_count is None:
            return VonMisesFisherEstimator(dim=self.dim, name=self.name, keys=self.keys)
        return VonMisesFisherEstimator(dim=self.dim, name=self.name, keys=self.keys)

    def _num_params(self, seen_keys: Set[str]) -> int:
        """Count free parameters for ``num_params()``.

        Returns ``dim``: ``dim - 1`` for the unit mean direction ``mu`` plus one
        for the concentration ``kappa``.

        Args:
            seen_keys (Set[str]): Keys whose parameters were already counted.

        Returns:
            int: Number of free parameters, or 0 if ``keys`` was already counted.

        """
        if not self._key_is_new(self.keys, seen_keys):
            return 0
        return int(self.dim)

    def dist_to_encoder(self) -> "VonMisesFisherDataEncoder":
        """Create an encoder for directional vectors."""
        return VonMisesFisherDataEncoder()


class VonMisesFisherSampler(DistributionSampler):
    """Sampler for the von Mises-Fisher distribution.

    Attributes:
        rng (RandomState): Random number generator.
        dist (VonMisesFisherDistribution): The vmf distribution instance.
    """

    def __init__(
        self, dist: "VonMisesFisherDistribution", seed: Optional[int] = None
    ) -> None:
        """Initialize the sampler.

        Args:
            dist (VonMisesFisherDistribution): The vmf distribution instance.
            seed (Optional[int]): Random seed for sampling.
        """
        super().__init__(dist, seed)

    def sample(self, size: Optional[int] = None) -> np.ndarray:
        """Generate samples from the von Mises--Fisher distribution.

        Args:
            size (Optional[int]): Number of samples to generate. If None, generates a
                single sample.

        Returns:
            np.ndarray: Generated samples.
        """
        rng1 = np.random.RandomState(self.rng.randint(maxrandint))
        rng2 = np.random.RandomState(self.rng.randint(maxrandint))
        rng3 = np.random.RandomState(self.rng.randint(maxrandint))

        d = self.dist.dim
        mu = self.dist.mu
        k = self.dist.kappa

        t1 = np.sqrt(4.0 * k * k + (d - 1.0) * (d - 1.0))
        # b = (d-1.0)/(t1 + 2*k)
        b = (t1 - 2 * k) / (d - 1.0)
        x0 = (1.0 - b) / (1.0 + b)

        m = (d - 1.0) / 2.0
        c = k * x0 + (d - 1.0) * np.log(1 - x0 * x0)

        sz = 1 if size is None else size
        rv = np.zeros((sz, d))

        QQ = np.zeros((d, d), dtype=float)
        QQ[0, :] = mu
        _, s, vh = scipy.linalg.svd(QQ)
        QQ = vh[np.abs(s) < 0.1, :].T

        for i in range(sz):

            t = c - 1.0
            u = 1.0

            while (t - c) < np.log(u):
                z = rng1.beta(m, m)
                u = rng2.rand()
                w = (1.0 - (1.0 + b) * z) / (1.0 - (1 - b) * z)
                t = k * w + (d - 1) * np.log(1.0 - x0 * w)

            v = rng3.randn(d - 1)
            v = np.dot(QQ, v)
            v /= np.sqrt(np.dot(v, v))
            rv[i, :] = np.sqrt(1 - w * w) * v + w * mu

        if size is None:
            return rv[0, :]
        return rv


class VonMisesFisherAccumulator(SequenceEncodableStatisticAccumulator):
    """Accumulator for sufficient statistics of the vmf distribution.

    Attributes:
        dim (Optional[int]): Dimension of the data.
        count (float): Total weight of observations.
        ssum (np.ndarray): Sum of weighted observations.
        key (Optional[str]): Key for the accumulator instance.
        name (Optional[str]): Name for the accumulator instance.
    """

    def __init__(
        self,
        dim: Optional[int] = None,
        name: Optional[str] = None,
        keys: Optional[str] = None,
    ) -> None:
        """Initialize an empty directional-statistic accumulator.

        Args:
            dim (Optional[int]): Dimension of the data.
            name (Optional[str]): Name for the accumulator instance.
            keys (Optional[str]): Key for the accumulator instance.
        """
        self.dim = dim
        self.count = 0.0
        self.ssum: Optional[np.ndarray]

        if dim is not None:
            self.ssum = vec.zeros(dim)
        else:
            self.ssum = None

        self.key = keys
        self.name = name

    def update(
        self,
        x: Union[Sequence[float], np.ndarray],
        weight: float,
        estimate: Optional[VonMisesFisherDistribution],
    ) -> None:
        """Add one weighted direction vector."""
        if self.dim is None:
            self.dim = len(x)
            self.ssum = vec.zeros(self.dim)

        assert self.ssum is not None
        self.ssum += np.asarray(x, dtype=float) * weight
        self.count += weight

    def initialize(
        self, x: Union[Sequence[float], np.ndarray], weight: float, rng: RandomState
    ) -> None:
        """Initialize from one direction vector; ``rng`` is unused."""
        del rng
        self.update(x, weight, None)

    def seq_update(
        self,
        x: "VonMisesFisherEncodedDataSequence",
        weights: np.ndarray,
        estimate: Optional[VonMisesFisherDistribution],
    ) -> None:
        """Add an encoded ``(n, p)`` matrix with weights of shape ``(n,)``."""
        if self.dim is None:
            self.dim = x.data.shape[1]
            self.ssum = vec.zeros(self.dim)

        assert self.ssum is not None
        good_w = np.bitwise_and(np.isfinite(weights), weights >= 0)
        if np.all(good_w):
            x_weight = np.multiply(x.data.T, weights)
        else:
            x_weight = np.multiply(x.data[good_w, :].T, weights[good_w])

        self.count += weights.sum()
        self.ssum += x_weight.sum(axis=1)

    def seq_initialize(
        self,
        x: "VonMisesFisherEncodedDataSequence",
        weights: np.ndarray,
        rng: RandomState,
    ) -> None:
        """Initialize from encoded observations; ``rng`` is unused."""
        self.seq_update(x, weights, None)

    def combine(
        self, suff_stat: Tuple[float, Optional[np.ndarray]]
    ) -> "VonMisesFisherAccumulator":
        """Add a ``(count, vector_sum)`` statistic to this accumulator."""
        if suff_stat[1] is not None and self.ssum is not None:
            self.ssum += suff_stat[1]
            self.count += suff_stat[0]

        elif suff_stat[1] is not None and self.ssum is None:
            self.ssum = suff_stat[1]
            self.count = suff_stat[0]

        return self

    def value(self) -> Tuple[float, Optional[np.ndarray]]:
        """Return the ``(count, vector_sum)`` sufficient statistic."""
        return self.count, self.ssum

    def from_value(
        self, x: Tuple[float, Optional[np.ndarray]]
    ) -> "VonMisesFisherAccumulator":
        """Replace this accumulator from a sufficient-statistic tuple."""
        self.ssum = x[1]
        self.count = x[0]

        return self

    def key_merge(self, stats_dict: Dict[str, Any]) -> None:
        """Merge this accumulator into ``stats_dict`` under its key."""
        if self.key is not None:
            if self.key in stats_dict:
                self.combine(stats_dict[self.key].value())
            else:
                stats_dict[self.key] = self

    def key_replace(self, stats_dict: Dict[str, Any]) -> None:
        """Replace this accumulator from ``stats_dict`` when keyed."""
        if self.key is not None:
            if self.key in stats_dict:
                self.from_value(stats_dict[self.key].value())

    def acc_to_encoder(self) -> "VonMisesFisherDataEncoder":
        """Create the matching directional data encoder."""
        return VonMisesFisherDataEncoder()


class VonMisesFisherAccumulatorFactory(StatisticAccumulatorFactory):
    """Factory class for creating VonMisesFisherAccumulator instances.

    Attributes:
        dim (Optional[int]): Dimension of the data.
        name (Optional[str]): Name for the factory instance.
        keys (Optional[str]): Key for the factory instance.
    """

    def __init__(
        self,
        dim: Optional[int] = None,
        name: Optional[str] = None,
        keys: Optional[str] = None,
    ) -> None:
        """Initialize the accumulator factory.

        Args:
            dim (Optional[int]): Dimension of the data.
            name (Optional[str]): Name for the factory instance.
            keys (Optional[str]): Key for the factory instance.
        """
        self.dim = dim
        self.keys = keys
        self.name = name

    def make(self) -> "SequenceEncodableStatisticAccumulator":
        """Create a new von Mises--Fisher accumulator.

        Returns:
            SequenceEncodableStatisticAccumulator: A new accumulator instance.
        """
        return VonMisesFisherAccumulator(dim=self.dim, name=self.name, keys=self.keys)


class VonMisesFisherEstimator(ParameterEstimator):
    """Estimate direction and concentration by weighted maximum likelihood.

    Estimation normalizes the weighted vector sum for the mean direction and
    solves the standard mean-resultant-length equation for concentration.
    ``pseudo_count`` is stored for protocol compatibility but is not applied.

    Attributes:
        dim (Optional[int]): Dimension of the data.
        pseudo_count (Optional[float]): Pseudo count for estimation.
        name (Optional[str]): Name for the estimator instance.
        keys (Optional[str]): Key for the estimator instance.
    """

    def __init__(
        self,
        dim: Optional[int] = None,
        pseudo_count: Optional[float] = None,
        name: Optional[str] = None,
        keys: Optional[str] = None,
    ) -> None:
        """Initialize the estimator.

        Args:
            dim (Optional[int]): Dimension of the data.
            pseudo_count (Optional[float]): Pseudo count for estimation.
            name (Optional[str]): Name for the estimator instance.
            keys (Optional[str]): Key for the estimator instance.
        """
        if isinstance(keys, str) or keys is None:
            self.keys = keys
        else:
            raise TypeError(
                "VonMisesFisherEstimator requires keys to be of type 'str'."
            )

        self.dim = dim
        self.pseudo_count = pseudo_count
        self.name = name
        self.keys = keys

    def accumulator_factory(self) -> VonMisesFisherAccumulatorFactory:
        """Create a matching accumulator factory.

        Returns:
            VonMisesFisherAccumulatorFactory: A factory instance.
        """
        return VonMisesFisherAccumulatorFactory(
            dim=self.dim, name=self.name, keys=self.keys
        )

    def estimate(
        self, nobs: Optional[float], suff_stat: Tuple[float, Optional[np.ndarray]]
    ) -> "VonMisesFisherDistribution":
        """Estimate parameters from ``(count, vector_sum)``.

        ``nobs`` is accepted for protocol compatibility. A zero resultant or
        nonpositive count yields the uniform distribution with a fixed default
        direction.

        Args:
            nobs (Optional[float]): Number of observations.
            suff_stat (Tuple[float, np.ndarray]): Sufficient statistics for estimation.

        Returns:
            VonMisesFisherDistribution: Estimated vmf distribution.
        """
        count, ssum = suff_stat
        assert ssum is not None
        dim = len(ssum)

        def _newton(p: int, r: float, k: float) -> float:
            """Newton's method for solving the concentration parameter."""
            k = max(sys.float_info.min, k)
            apk = float(
                np.exp(lniv(p / 2.0, np.log(k)) - lniv((p / 2.0) - 1.0, np.log(k)))
            )
            rv = k - (apk - r) / (1.0 - apk * apk - ((p - 1.0) / k) * apk)
            rv = max(sys.float_info.min, rv)
            return float(rv)

        ssum_norm = np.sqrt(np.dot(ssum, ssum))
        if ssum_norm > 0 and count > 0:
            rhat = ssum_norm / count
            mu = ssum / ssum_norm
            if rhat != 1.0:
                k = rhat * (dim - (rhat * rhat)) / (1.0 - (rhat * rhat))
            else:
                k = 1.1 * (dim - 1.1**2) / (1.0 - (1.1**2))
            for _ in range(3):  # Perform a fixed number of iterations
                k = _newton(dim, rhat, k)
        else:
            mu = np.ones(dim) / np.sqrt(dim)
            k = 0.0
        return VonMisesFisherDistribution(mu, k, name=self.name)


class VonMisesFisherDataEncoder(DataSequenceEncoder):
    """Encode direction vectors as an observation matrix of shape ``(n, p)``."""

    def __str__(self) -> str:
        """Return the encoder name."""
        return "VonMisesFisherDataEncoder"

    def __eq__(self, other: object) -> bool:
        """Check equality with another encoder.

        Args:
            other (Any): Another encoder instance.

        Returns:
            bool: True if equal, False otherwise.
        """
        return isinstance(other, VonMisesFisherDataEncoder)

    def seq_encode(
        self, x: Union[Sequence[float], np.ndarray]
    ) -> "VonMisesFisherEncodedDataSequence":
        """Encode a sequence of direction vectors.

        Args:
            x (Union[Sequence[float], np.ndarray]): Input data sequence.

        Returns:
            VonMisesFisherEncodedDataSequence: Encoded data sequence.
        """
        rv = np.asarray(x).copy()
        return VonMisesFisherEncodedDataSequence(data=rv)


class VonMisesFisherEncodedDataSequence(EncodedDataSequence):
    """Store an encoded directional matrix of shape ``(n, p)``.

    Attributes:
        data (np.ndarray): Encoded data array.
    """

    def __init__(self, data: np.ndarray) -> None:
        """Initialize the encoded directional matrix.

        Args:
            data (np.ndarray): Encoded data array.
        """
        super().__init__(data=data)

    def __repr__(self) -> str:
        """Return a representation containing the encoded matrix."""
        return f"VonMisesFisherEncodedDataSequence(data={self.data})"
