r"""Model sequences with outer clusters and shared inner topics.

An observation is a variable-length sequence ``x = (x_1, ..., x_N)``. A sequence-level
latent variable ``Z`` selects one of ``K`` outer mixtures with probability ``w[k]``.
Conditional on ``Z=k``, every item has its own topic variable ``U_i`` with probability
``taus[k, l]`` and is drawn from the shared topic distribution ``f_l``. An optional
length distribution models ``N``. Thus the component responsibility is
``p(Z=k | x)``, while topic responsibilities are item-specific and conditional on the
outer state.

Unlike :mod:`heterogeneous_mixture`, topics share one compatible observation type and
encoder. Unlike :mod:`jmixture`, this family models a sequence rather than two paired
views. Unlike :mod:`ss_mixture`, it accepts no label priors with an observation.
"""

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, TypeVar, Union

import numpy as np
from numpy.random import RandomState

import dmx.utils.vector as vec
from dmx.arithmetic import maxrandint
from dmx.stats._fisher_latent import hierarchical_raw_score, model_whitener
from dmx.stats._fisher_lengths import length_score_dim
from dmx.stats.mixture import MixtureDistribution
from dmx.stats.null_dist import (
    NullAccumulator,
    NullAccumulatorFactory,
    NullDistribution,
    NullEstimator,
)
from dmx.stats.pdist import (
    DataSequenceEncoder,
    DistributionSampler,
    EncodedDataSequence,
    ParameterEstimator,
    SequenceEncodableProbabilityDistribution,
    SequenceEncodableStatisticAccumulator,
    StatisticAccumulatorFactory,
)
from dmx.stats.sequence import SequenceDistribution
from dmx.utils.fisher import (
    FisherScoreOptions,
    component_score_dims,
    resolve_fisher_options,
    warn_unsupported,
)

T = TypeVar("T")  ## Data type for topics

SS1 = TypeVar("SS1")  ### Suff stat type for topics.
SS2 = TypeVar("SS2")  ## Suff stat type for length distribution.


class HierarchicalMixtureDistribution(SequenceEncodableProbabilityDistribution):
    """Define a sequence mixture whose outer components share topic distributions.

    Attributes:
        topics (Sequence[SequenceEncodableProbabilityDistribution]): Topic distributions
            shared in hierarchical
            mixture distribution.
        num_topics (int): Number of topic distributions (i.e. sets number of
            inner-mixture weights).
        num_mixtures (int): Number of weights in outter-mixture (i.e. sets numer of
            top-layer mixture weights.)
        w (np.ndarray): 1-d numpy array of outer-mixture weights. Should sum to 1.
        log_w (np.ndarray): Numpy array of the log of w above.
        taus (np.ndarray): 2-d array of dimension (num_mixtures by num_topics).
        log_taus (np.ndarray): 2-d array of the log of tau above.
        len_dist (SequenceEncodableProbabilityDistribution): Distribution for the
            sequence length on topics.
            Defaults to the NullDistribution if None is passed.
        name (Optional[str]): Name for object instance.
        keys (Tuple[Optional[str], Optional[str]]): Keys for the weights and topics.

    """

    def __init__(
        self,
        topics: Sequence[SequenceEncodableProbabilityDistribution],
        mixture_weights: Union[List[float], np.ndarray],
        topic_weights: Union[List[List[float]], np.ndarray],
        len_dist: Optional[
            SequenceEncodableProbabilityDistribution
        ] = NullDistribution(),
        name: Optional[str] = None,
        keys: Optional[Tuple[Optional[str], Optional[str]]] = (None, None),
    ) -> None:
        """Initialize a hierarchical mixture distribution.

        Args:
            topics (Sequence[SequenceEncodableProbabilityDistribution]): Topic
                distributions shared in hierarchical
                mixture distribution.
            mixture_weights (Union[List[float], np.ndarray]): One-d array of floats for
                weights on components
                of mixtures. Should sum to 1.0.
            topic_weights (Union[List[List[float]], np.ndarray]): 2-d array with rows
                containing weights for each
                component mixture distribution. All rows should sum to 1.0.
            len_dist (Optional[SequenceEncodableProbabilityDistribution]): Distribution
                for the length on the sequence
                distribution for the component mixtures
            name (Optional[str]): Set name for object instance.
            keys (Optional[Tuple[Optional[str], Optional[str]]]): Set keys for the
                weights and topics.

        """
        super().__init__()
        with np.errstate(divide="ignore"):
            self.topics = topics
            self.num_topics = len(topics)
            self.num_mixtures = len(mixture_weights)
            self.w = np.asarray(mixture_weights, dtype=np.float64)
            self.log_w = np.log(self.w)
            self.taus = np.asarray(topic_weights, dtype=np.float64)
            self.log_taus = np.log(self.taus)
            self.len_dist = len_dist if len_dist is not None else NullDistribution()
            self.name = name
            self.keys = keys if keys is not None else (None, None)

    def __str__(self) -> str:
        """Return a string representation for the object instance."""
        s1 = "[" + ",".join([str(u) for u in self.topics]) + "]"
        s2 = repr(list(self.w))
        s3 = repr(list(map(list, self.taus)))
        s4 = repr(self.len_dist) if self.len_dist is None else str(self.len_dist)
        s5 = repr(self.name)
        s6 = repr(self.keys)
        return (
            f"HierarchicalMixtureDistribution({s1}, {s2}, {s3}, len_dist={s4}, "
            f"name={s5}, keys={s6})"
        )

    def density(self, x: Sequence[T]) -> float:
        """Evaluate the density of one sequence observation.

        Args:
            x (Sequence[T]): A sequence of type data type T's.

        Returns:
            float: Density evaluated at x.

        """
        return float(np.exp(self.log_density(x)))

    def log_density(self, x: Sequence[T]) -> float:
        """Evaluate the log-density of one sequence observation.

        Note: Observation is a sequence.

        Args:
            x (Sequence[T]): A sequence of type data type T's.

        Returns:
            float: Log-density evaluated at x.

        """
        enc_x = self.dist_to_encoder().seq_encode([x])
        return float(self.seq_log_density(enc_x)[0])

    def posterior(self, x: Sequence[T]) -> np.ndarray:
        """Compute outer-component responsibilities for one sequence.

        Args:
            x (Sequence[T]): An observed sequence of data type T.

        Returns:
            np.ndarray: Numpy array of length 'num_mixtures'.

        """
        enc_x = self.dist_to_encoder().seq_encode([x])
        return np.asarray(self.seq_posterior(enc_x)[0], dtype=float)

    def component_log_density(self, x: Sequence[T]) -> np.ndarray:
        """Evaluate outer-component log-densities for one sequence.

        Args:
            x (Sequence[T]): An observation from a hierarchical mixture model.

        Returns:
            np.ndarray: Numpy array length of 'num_mixtures'.

        """
        n = len(x)
        ll_topic = np.zeros((n, self.num_topics))

        for i in range(n):
            ll_topic[i, :] = np.array(
                [self.topics[j].log_density(x[i]) for j in range(self.num_topics)]
            )

        ll_topic_max = np.max(ll_topic, axis=0, keepdims=True)
        ll_topic -= ll_topic_max
        np.exp(ll_topic, out=ll_topic)
        ll_topic = (
            np.log(np.sum(ll_topic, axis=0, keepdims=False)) + ll_topic_max.flatten()
        )

        rv = np.zeros(self.num_mixtures)
        for k in range(self.num_mixtures):
            ll_k = ll_topic + self.log_taus[k, :]
            ll_k[self.taus[k, :] == 0.0] = -np.inf

            max_k = np.max(ll_k)

            if max_k == -np.inf:
                rv[k] = -np.inf
            else:
                ll_k -= max_k
                rv[k] = np.log(np.sum(np.exp(ll_k))) + max_k

        return np.asarray(rv, dtype=float)

    def to_mixture(self) -> MixtureDistribution:
        """Returns a MixtureDistribution object created from object instance."""
        topics = [
            SequenceDistribution(
                MixtureDistribution(self.topics, self.taus[i, :]),
                len_dist=self.len_dist,
            )
            for i in range(self.num_mixtures)
        ]
        return MixtureDistribution(topics, self.w)

    def seq_component_log_density(
        self, x: "HierarchicalMixtureEncodedDataSequence"
    ) -> np.ndarray:
        """Evaluate outer-component log-densities for encoded observations.

        This returns a numpy array with shape (rv[0], 'num_mixtures').

        Note:
            This density is a Mixture of Sequence of Mixture, so the data must be
            bin-counted as last step in code.

        Args:
            x (HierarchicalMixtureEncodedDataSequence): EncodedDataSequence for
                Hierarchical mixture observations.

        Returns:
            np.ndarray: Numpy array of dimensions 'rv[0]' by 'num_mixtures', containing
            the log-density for each
            component of the outer mixture.

        """
        if not isinstance(x, HierarchicalMixtureEncodedDataSequence):
            raise TypeError("Requires HierarchicalMixtureEncodedDataSequence.")

        sz, idx, cnt, enc_data, _enc_len = x.data
        tsz = len(idx)

        if (sz > 0) and np.all(cnt == 0):
            return np.zeros(sz, dtype=np.float64)
        if sz == 0:
            return np.zeros(0, dtype=np.float64)

        # Compute p_mat(data|topic) for each topic
        ll_mat = np.zeros((tsz, self.num_topics), dtype=np.float64)
        rv = np.zeros((sz, self.num_mixtures), dtype=np.float64)

        for i in range(self.num_topics):
            ll_mat[:, i] = self.topics[i].seq_log_density(enc_data)

        ll_max = ll_mat.max(axis=1, keepdims=True)

        bad_rows = np.isinf(ll_max.flatten())
        ll_mat[bad_rows, :] = 0.0
        ll_max[bad_rows] = 0.0

        ll_mat -= ll_max
        np.exp(ll_mat, out=ll_mat)  ### (tsz,1)

        # Compute ln p_mat(data | mixture)
        ll_mat = np.dot(ll_mat, self.taus.T)  ### (tsz, num_mixtures)
        np.log(ll_mat, out=ll_mat)
        ll_mat += ll_max

        # Compute ln p_mat(bag of data | mixture)
        for i in range(self.num_mixtures):
            rv[:, i] = np.bincount(idx, weights=ll_mat[:, i], minlength=sz)

        return np.asarray(rv, dtype=float)

    def seq_log_density(
        self, x: "HierarchicalMixtureEncodedDataSequence"
    ) -> np.ndarray:
        """Evaluate log-densities for encoded sequence observations."""
        if not isinstance(x, HierarchicalMixtureEncodedDataSequence):
            raise TypeError("Requires HierarchicalMixtureEncodedDataSequence.")

        _sz, _idx, _cnt, _enc_data, enc_len = x.data

        # Compute ln p_mat(bag of data | mixture)
        rv = self.seq_component_log_density(x)

        # Compute ln p_mat(bag of data, mixture)
        rv += self.log_w

        # Compute ln p_mat(bag of data)
        ll_max2 = np.max(rv, axis=1, keepdims=True)
        rv -= ll_max2
        np.exp(rv, out=rv)
        ll_sum = rv.sum(axis=1, keepdims=True)
        np.log(ll_sum, out=ll_sum)
        ll_sum += ll_max2

        rv = ll_sum.flatten()

        if self.len_dist is not None:
            rv += self.len_dist.seq_log_density(enc_len)

        return np.asarray(rv, dtype=float)

    def seq_posterior(self, x: "HierarchicalMixtureEncodedDataSequence") -> np.ndarray:
        """Evaluate outer-component responsibilities for encoded observations.

        Args:
            x (HierarchicalMixtureEncodedDataSequence): EncodedDataSequence for
                Hierarchical mixture observations.

        Returns:
            np.ndarray: dimension (x[0], 'num_mixtures') containing posteriors for each
            observation.

        """
        if not isinstance(x, HierarchicalMixtureEncodedDataSequence):
            raise TypeError(
                "Requires HierarchicalMixtureEncodedDataSequence for seq_posterior()."
            )

        _sz, _idx, _cnt, _enc_data, _enc_len = x.data

        # Compute ln p_mat(bag of data | mixture)
        rv = self.seq_component_log_density(x)

        # Compute ln p_mat(bag of data, mixture)
        rv += self.log_w

        # Compute ln p_mat(bag of data)
        ll_max2 = np.max(rv, axis=1, keepdims=True)
        rv -= ll_max2
        np.exp(rv, out=rv)
        rv /= np.sum(rv, axis=1, keepdims=True)

        return rv

    def seq_fisher_score(
        self,
        x: "HierarchicalMixtureEncodedDataSequence",
        options: Optional[FisherScoreOptions] = None,
    ) -> np.ndarray:
        """Return the whitened score of each sequence.

        The raw score stacks the outer block ``(z_m - w_m) / sqrt(w_m)``, the
        topic-weight block (expected topic counts per outer component minus
        their model mean), the emission block ``sum_e gamma_et s_t(x_e)`` of
        each topic, and the length score. With
        ``options.sequence_scaling == "conditional"`` the topic-weight and
        emission blocks are divided by ``sqrt(n)`` for a sequence of ``n``
        items. The result is whitened with its covariance over
        ``options.whitening_samples`` draws from this model (seed
        ``options.whitening_seed``), so it depends only on the model.

        Args:
            x: Encoded sequence containing ``N`` sequences.
            options: Score options, also passed to the topics and the length
                distribution.

        Returns:
            Array of shape ``(N, fisher_dim(options))``.

        Raises:
            TypeError: If ``x`` is not a HierarchicalMixtureEncodedDataSequence.
            NotImplementedError: If a topic has no score and
                ``options.on_missing == "raise"``.
        """
        if not isinstance(x, HierarchicalMixtureEncodedDataSequence):
            raise TypeError(
                "HierarchicalMixtureDistribution.seq_fisher_score() requires "
                "HierarchicalMixtureEncodedDataSequence."
            )
        opts = resolve_fisher_options(options)
        dims, unsupported = component_score_dims(self.topics, opts)
        warn_unsupported(unsupported)
        has_length = length_score_dim(self.len_dist, opts) > 0

        def raw_score(encoded: "HierarchicalMixtureEncodedDataSequence") -> np.ndarray:
            _sz, idx, cnt, enc_data, enc_len = encoded.data
            outer, item_topics = self._fisher_posteriors(encoded)
            emissions = [
                topic.seq_fisher_score(enc_data, opts) if dim else None
                for topic, dim in zip(self.topics, dims)
            ]
            length_block = (
                self.len_dist.seq_fisher_score(enc_len, opts) if has_length else None
            )
            return hierarchical_raw_score(
                outer,
                item_topics,
                np.asarray(idx, dtype=np.intp),
                np.asarray(cnt),
                self.w,
                self.taus,
                emissions,
                length_block,
                opts,
            )

        return model_whitener(self, raw_score, opts).transform(raw_score(x))

    def _fisher_posteriors(
        self, x: "HierarchicalMixtureEncodedDataSequence"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return outer posteriors ``(N, M)`` and item topic posteriors.

        The item posteriors ``r_emt`` have shape ``(E, M, T)``: the posterior
        of topic ``t`` for item ``e`` given outer component ``m``.
        """
        sz, idx, _cnt, enc_data, _enc_len = x.data
        idx = np.asarray(idx, dtype=np.intp)
        ll = np.column_stack([t.seq_log_density(enc_data) for t in self.topics])
        if ll.shape[0] == 0:
            ll = ll.reshape(0, self.num_topics)
        peak = ll.max(axis=1, keepdims=True) if ll.shape[0] else ll[:, :1]
        peak[~np.isfinite(peak)] = 0.0
        f = np.exp(ll - peak)
        joint = f[:, None, :] * self.taus[None]
        item_mix = joint.sum(axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            item_topics = np.where(
                item_mix[:, :, None] > 0.0,
                joint / item_mix[:, :, None],
                self.taus[None],
            )
            log_item = np.log(item_mix) + peak
        log_seq = np.zeros((sz, self.num_mixtures))
        np.add.at(log_seq, idx, log_item)
        log_seq += self.log_w[None, :]
        top = log_seq.max(axis=1, keepdims=True)
        top[~np.isfinite(top)] = 0.0
        outer = np.exp(log_seq - top)
        outer /= outer.sum(axis=1, keepdims=True)
        return outer, item_topics

    def fisher_dim(self, options: Optional[FisherScoreOptions] = None) -> int:
        """Return ``M + M T`` plus the topic and length dimensions."""
        opts = resolve_fisher_options(options)
        dims, _ = component_score_dims(self.topics, opts)
        return (
            self.num_mixtures
            + self.num_mixtures * self.num_topics
            + sum(dim or 0 for dim in dims)
            + length_score_dim(self.len_dist, opts)
        )

    def fisher_field_slices(
        self, options: Optional[FisherScoreOptions] = None
    ) -> Dict[str, slice]:
        """Map ``outer``, ``topic_weights``, ``topic_<t>`` and ``length``."""
        opts = resolve_fisher_options(options)
        dims, _ = component_score_dims(self.topics, opts)
        parts = [("outer", self.num_mixtures)]
        parts.append(("topic_weights", self.num_mixtures * self.num_topics))
        parts += [(f"topic_{t}", dim) for t, dim in enumerate(dims) if dim]
        parts.append(("length", length_score_dim(self.len_dist, opts)))
        slices: Dict[str, slice] = {}
        offset = 0
        for name, dim in parts:
            if dim:
                slices[name] = slice(offset, offset + dim)
                offset += dim
        return slices

    def sampler(self, seed: Optional[int] = None) -> "HierarchicalMixtureSampler":
        """Return a sampler for this hierarchical mixture."""
        return HierarchicalMixtureSampler(self, seed)

    def estimator(
        self, pseudo_count: Optional[float] = None
    ) -> "HierarchicalMixtureEstimator":
        """Return an estimator using one shared estimator per topic."""
        len_est = self.len_dist.estimator(pseudo_count=pseudo_count)
        comp_est = [u.estimator(pseudo_count=pseudo_count) for u in self.topics]

        return HierarchicalMixtureEstimator(
            comp_est,
            self.num_mixtures,
            len_estimator=len_est,
            pseudo_count=pseudo_count,
            name=self.name,
            keys=self.keys,
        )

    def _num_params(self, seen_keys: Set[str]) -> int:
        """Count weights, topic weights, topics, and the length distribution.

        With ``M`` mixtures and ``T`` topics the weights contribute ``M - 1`` and
        the per-mixture topic weights ``M * (T - 1)``. ``keys[0]`` ties both
        weight blocks and ``keys[1]`` ties all topics.
        """
        weight_key, comp_key = self.keys
        rv = 0
        if self._key_is_new(weight_key, seen_keys):
            rv += (self.num_mixtures - 1) + self.num_mixtures * (self.num_topics - 1)
        if self._key_is_new(comp_key, seen_keys):
            rv += sum(self._child_num_params(c, seen_keys) for c in self.topics)
        rv += self._child_num_params(self.len_dist, seen_keys)
        return rv

    def dist_to_encoder(self) -> "HierarchicalMixtureDataEncoder":
        """Return an encoder for flattened items and sequence lengths."""
        topic_encoder = self.topics[0].dist_to_encoder()
        len_encoder = self.len_dist.dist_to_encoder()
        return HierarchicalMixtureDataEncoder(
            topic_encoder=topic_encoder, len_encoder=len_encoder
        )


class HierarchicalMixtureSampler(DistributionSampler):
    """HierarchicalMixtureSampler object for sampling from a hierarchical mixture model.

    Attributes:
        rng (RandomState): RandomState object with seed set is passed as arg.
        dist (HierarchicalMixtureDistribution): HierarchicalMixtureDistribution instance
            to sample from.
        sampler (MixtureDistributionSampler): Convert 'dist' to a MixtureDistribution
            for sampling.

    """

    def __init__(
        self, dist: HierarchicalMixtureDistribution, seed: Optional[int] = None
    ) -> None:
        """Initialize a hierarchical mixture sampler.

        Args:
            dist (HierarchicalMixtureDistribution): HierarchicalMixtureDistribution
                instance to sample from.
            seed (Optional[int]): Set seed for random number generator used in sampling.

        """
        super().__init__(dist, seed)
        self.sampler = dist.to_mixture().sampler(self.seed)

    def sample(self, size: Optional[int] = None) -> Union[Sequence[Any], Any]:
        """Draw one sequence or a collection of sequences."""
        return self.sampler.sample(size=size)


class HierarchicalMixtureEstimatorAccumulator(SequenceEncodableStatisticAccumulator):
    """Accumulate hierarchical-mixture sufficient statistics.

    The count matrix has shape ``(num_mixtures, num_topics)``. Its cells aggregate
    joint outer-state and item-topic responsibilities; child accumulators aggregate
    topic-weighted items, and the length accumulator receives sequence weights.

    Attributes:
        accumulators (Sequence[SequenceEncodableStatisticAccumulator]): Accumulators for
            the topic distributions.
            Each SequenceEncodableStatisticAccumulator should be compatible with data
            type T.
        num_topics (int): Number of topic distributions. Length of accumulators above.
        num_mixtures (int): Number of outer mixture components.
        comp_counts (ndarray): Numpy array of shape ('num_mixtures', 'num_topics') for
            tracking component counts,
            used to estimate the weights.
        len_accumulator (Optional[SequenceEncodableStatisticAccumulator]): Optional
            accumulator object for the
            length of the topic distributions.
        name (Optional[str]): Name for object.
        weight_key (Optional[str]): If set, comp_counts are merged with objects
            containing matching weight_key.
        comp_key (Optional[str]): If set, the components of the outer-mixture are merged
            with objects containing
            a matching comp_key.
        _init_rng (bool): False if rng for accumulators has not been set.
        _topic_rng (Optional[List[RandomState]]): List of RandomState objects for
            setting seed on topic accumulator
            initialization.
        _w_rng (Optional[RandomState]): RandomState for initializing draws from
            components.
        _tau_rng (Optional[RandomState]): RandomState for initializing draws from
            sequence of mixture component.
        _len_rng (Optional[RandomState]): RandomState for setting seed on length
            accumulator.

    """

    def __init__(
        self,
        accumulators: Sequence[SequenceEncodableStatisticAccumulator],
        num_mixtures: int,
        len_accumulator: Optional[
            SequenceEncodableStatisticAccumulator
        ] = NullAccumulator(),
        keys: Optional[Tuple[Optional[str], Optional[str]]] = (None, None),
        name: Optional[str] = None,
    ) -> None:
        """Initialize a hierarchical-mixture accumulator.

        Args:
            accumulators (Sequence[SequenceEncodableStatisticAccumulator]): Accumulators
                for the topic distributions.
                Each SequenceEncodableStatisticAccumulator should be compatible with
                data type T.
            num_mixtures (int): Number of outer mixture components.
            len_accumulator (Optional[SequenceEncodableStatisticAccumulator]): Optional
                accumulator object for the
                length of the topic distributions.
            keys (Optional[Tuple[Optional[str], Optional[str]]]): Keys for merging
                sufficient statistics of
                weights and topics with matching objects containing matching keys.
            name (Optional[str]): Name for object.

        """
        self.accumulators = accumulators
        self.num_topics = len(accumulators)
        self.num_mixtures = num_mixtures
        self.comp_counts = vec.zeros((self.num_mixtures, self.num_topics))
        self.len_accumulator = (
            len_accumulator if len_accumulator is not None else NullAccumulator()
        )
        keys_temp = keys if keys is not None else (None, None)
        self.weight_key = keys_temp[0]
        self.comp_key = keys_temp[1]
        self.name = name

        # Initializer seeds
        self._init_rng: bool = False
        self._topic_rng: Optional[List[RandomState]] = None
        self._w_rng: Optional[RandomState] = None
        self._tau_rng: Optional[RandomState] = None
        self._len_rng: Optional[RandomState] = None

    def update(self, x: Any, weight: float, estimate: Any) -> None:
        """Leave scalar updating unsupported; use :meth:`seq_update`."""

    def _rng_initialize(self, rng: RandomState) -> None:
        self._len_rng = RandomState(seed=rng.randint(maxrandint))
        self._w_rng = RandomState(seed=rng.randint(maxrandint))
        self._tau_rng = RandomState(seed=rng.randint(maxrandint))
        self._topic_rng = [
            RandomState(seed=rng.randint(maxrandint)) for i in range(self.num_topics)
        ]
        self._init_rng = True

    def initialize(self, x: Sequence[T], weight: float, rng: RandomState) -> None:
        """Leave scalar initialization unsupported; use :meth:`seq_initialize`."""
        # if not self._init_rng:
        #     self._rng_initialize(rng)
        #
        # idx1 = self._w_rng.choice(self.num_mixtures)
        #
        # for j in range(len(x)):
        #     idx2 = self._tau_rng.choice(self.num_topics)
        #
        #     for i in range(self.num_topics):
        #         w = weight if i == idx2 else 0.0
        #         self.accumulators[i].initialize(x[j], w, self._topic_rng[i])
        #         self.comp_counts[idx1, i] += w
        #
        # self.len_accumulator.initialize(len(x), weight, self._len_rng)

    def seq_initialize(
        self,
        x: "HierarchicalMixtureEncodedDataSequence",
        weights: np.ndarray,
        rng: RandomState,
    ) -> None:
        """Vectorized initialization for encoded hierarchical-mixture data.

        Initialization randomly assigns each sequence to an outer mixture and each
        encoded item to a topic, then accumulates the outer-mixture by topic count
        matrix and delegates topic initialization to the child topic accumulators.
        Length statistics are initialized through the length accumulator. This is a
        randomized start, not a posterior update from a fitted hierarchical mixture.

        Args:
            x (HierarchicalMixtureEncodedDataSequence): Encoded sequence data.
            weights (np.ndarray): Weights for each sequence.
            rng (RandomState): Random number generator.
        """
        sz, idx, _cnt, enc_data, enc_len = x.data
        tsz = len(idx)

        if not self._init_rng:
            self._rng_initialize(rng)

        assert self._w_rng is not None
        assert self._tau_rng is not None
        assert self._topic_rng is not None
        assert self._len_rng is not None

        idx1 = self._w_rng.choice(
            self.num_mixtures, size=sz, replace=True
        )  # draw component
        idx2 = self._tau_rng.choice(
            self.num_topics, size=tsz, replace=True
        )  # draw seqeucne mixture in component
        ww = weights[idx]

        for i in range(self.num_topics):
            w = np.zeros_like(ww)
            w_nz = idx2 == i
            w[w_nz] = ww[w_nz]

            self.accumulators[i].seq_initialize(enc_data, w, self._topic_rng[i])
            self.comp_counts[:, i] = np.bincount(idx1[idx], w)
            # self.comp_counts[idx1, i] += np.sum(w)

        self.len_accumulator.seq_initialize(enc_len, weights, self._len_rng)

    def seq_update(
        self,
        x: "HierarchicalMixtureEncodedDataSequence",
        weights: np.ndarray,
        estimate: HierarchicalMixtureDistribution,
    ) -> None:
        """Accumulate posterior-weighted outer and topic statistics."""
        sz, idx, _cnt, enc_data, enc_len = x.data
        tsz = len(idx)

        ll_mat = np.zeros((tsz, self.num_topics))
        ll_mat.fill(-np.inf)
        rv = np.zeros((sz, self.num_mixtures))
        rv3 = np.zeros((tsz, self.num_topics))

        for i in range(self.num_topics):
            ll_mat[:, i] = estimate.topics[i].seq_log_density(enc_data)

        ll_max = ll_mat.max(axis=1, keepdims=True)

        bad_rows = np.isinf(ll_max.flatten())
        ll_mat[bad_rows, :] = 0.0
        ll_max[bad_rows] = 0.0

        ll_mat -= ll_max

        np.exp(ll_mat, out=ll_mat)

        ll_mat_t = np.dot(ll_mat, estimate.taus.T)
        ll_mat_t2 = np.log(ll_mat_t)

        ll_max = np.bincount(idx, weights=ll_max.flatten(), minlength=sz)
        for i in range(self.num_mixtures):
            rv[:, i] = np.bincount(idx, weights=ll_mat_t2[:, i], minlength=sz)

        rv += estimate.log_w
        rv += ll_max[:, None]
        ll_max2 = np.max(rv, axis=1, keepdims=True)
        rv -= ll_max2

        np.exp(rv, out=rv)
        ll_sum = rv.sum(axis=1, keepdims=True)
        rv /= ll_sum
        rv = rv[idx, :]
        ww = np.reshape(weights[idx], (-1, 1))

        for i in range(self.num_mixtures):
            temp = estimate.taus[i, None, :] * (rv[:, i, None] / ll_mat_t[:, i, None])
            temp *= ll_mat
            temp *= ww
            rv3 += temp
            self.comp_counts[i, :] += temp.sum(axis=0)

        for i in range(self.num_topics):
            self.accumulators[i].seq_update(enc_data, rv3[:, i], estimate.topics[i])

        if self.len_accumulator is not None:
            len_est = None if estimate is None else estimate.len_dist
            self.len_accumulator.seq_update(enc_len, weights, len_est)

    def combine(
        self, suff_stat: Tuple[np.ndarray, Tuple[SS1, ...], Optional[SS2]]
    ) -> "HierarchicalMixtureEstimatorAccumulator":
        """Merge another hierarchical-mixture sufficient statistic."""
        self.comp_counts += suff_stat[0]
        for i in range(self.num_topics):
            self.accumulators[i].combine(suff_stat[1][i])

        self.len_accumulator.combine(suff_stat[2])

        return self

    def value(self) -> Tuple[np.ndarray, Tuple[Any, ...], Optional[Any]]:
        """Return counts, topic statistics, and length statistics."""
        return (
            self.comp_counts,
            tuple(u.value() for u in self.accumulators),
            self.len_accumulator.value(),
        )

    def from_value(
        self, x: Tuple[np.ndarray, Tuple[SS1, ...], Optional[SS2]]
    ) -> "HierarchicalMixtureEstimatorAccumulator":
        """Replace accumulated statistics from a serialized value."""
        self.comp_counts = x[0]
        for i in range(self.num_topics):
            self.accumulators[i].from_value(x[1][i])

        self.len_accumulator.from_value(x[2])

        return self

    def key_merge(self, stats_dict: Dict[str, Any]) -> None:
        """Merge keyed count and topic statistics into a shared dictionary."""
        if self.weight_key is not None:
            if self.weight_key in stats_dict:
                stats_dict[self.weight_key] += self.comp_counts
            else:
                stats_dict[self.weight_key] = self.comp_counts

        if self.comp_key is not None:
            if self.comp_key in stats_dict:
                acc = stats_dict[self.comp_key]
                for i, acc_i in enumerate(acc):
                    acc_i = acc_i.combine(self.accumulators[i].value())
            else:
                stats_dict[self.comp_key] = self.accumulators

        for u in self.accumulators:
            u.key_merge(stats_dict)

        self.len_accumulator.key_merge(stats_dict)

    def key_replace(self, stats_dict: Dict[str, Any]) -> None:
        """Replace count and topic statistics from shared keyed values."""
        if self.weight_key is not None:
            if self.weight_key in stats_dict:
                self.comp_counts = stats_dict[self.weight_key]

        if self.comp_key is not None:
            if self.comp_key in stats_dict:
                acc = stats_dict[self.comp_key]
                self.accumulators = acc

        for u in self.accumulators:
            u.key_replace(stats_dict)

        self.len_accumulator.key_replace(stats_dict)

    def acc_to_encoder(self) -> "HierarchicalMixtureDataEncoder":
        """Return the encoder required by the child accumulators."""
        topic_encoder = self.accumulators[0].acc_to_encoder()
        len_encoder = self.len_accumulator.acc_to_encoder()
        return HierarchicalMixtureDataEncoder(
            topic_encoder=topic_encoder, len_encoder=len_encoder
        )


class HierarchicalMixtureEstimatorAccumulatorFactory(StatisticAccumulatorFactory):
    """Create hierarchical-mixture accumulators.

    Attributes:
        factories (Sequence[StatisticAccumulatorFactory]): StatisticAccumulatorFactory
            objects for the topics.
        num_mixtures (int): Number of outer mixture components.
        dim (int): Number of topics.
        len_factory (StatisticAccumulatorFactory): StatisticAccumulatorFactory for the
            length distribution.
            Defaults to the NullAccumulatorFactory.
        name (Optional[str]): Name for object.
        keys (Optional[Tuple[Optional[str], Optional[str]]]): Keys for merging
            sufficient statistics of weights and
            topics with matching objects containing matching keys.

    """

    def __init__(
        self,
        factories: Sequence[StatisticAccumulatorFactory],
        num_mixtures: int,
        len_factory: Optional[StatisticAccumulatorFactory] = NullAccumulatorFactory(),
        name: Optional[str] = None,
        keys: Optional[Tuple[Optional[str], Optional[str]]] = (None, None),
    ):
        """Initialize a hierarchical-mixture accumulator factory.

        Args:
            factories (Sequence[StatisticAccumulatorFactory]):
                StatisticAccumulatorFactory objects for the topics.
            num_mixtures (int): Number of outer mixture components.
            len_factory (Optional[StatisticAccumulatorFactory]): Optional
                StatisticAccumulatorFactory for the length
                distribution.
            name (Optional[str]): Name for object.
            keys (Optional[Tuple[Optional[str], Optional[str]]]): Keys for merging
                sufficient statistics of weights and
                topics with matching objects containing matching keys.

        """
        self.factories = factories
        self.num_mixtures = num_mixtures
        self.dim = len(factories)
        self.len_factory = (
            len_factory if len_factory is not None else NullAccumulatorFactory()
        )
        self.name = name
        self.keys = keys if keys is not None else (None, None)

    def make(self) -> "HierarchicalMixtureEstimatorAccumulator":
        """Create a hierarchical-mixture accumulator."""
        return HierarchicalMixtureEstimatorAccumulator(
            accumulators=[self.factories[i].make() for i in range(self.dim)],
            num_mixtures=self.num_mixtures,
            len_accumulator=self.len_factory.make(),
            name=self.name,
            keys=self.keys,
        )


class HierarchicalMixtureEstimator(ParameterEstimator):
    """Estimate a hierarchical mixture from sufficient statistics.

    Notes:
        The accumulated count matrix has shape ``(num_mixtures, num_components)``:
        rows correspond to outer mixtures and columns correspond to topic
        distributions. If ``pseudo_count`` is provided without ``suff_stat``, the
        count matrix is smoothed uniformly across all cells before being normalized
        into outer mixture weights and per-outer-mixture topic weights. If both are
        provided, ``suff_stat`` is treated as a prior target for that same matrix.
        The target affects both the outer weights and the conditional topic weights
        after normalization, so its shape and topic ordering must match the estimator.

        ``keys`` controls sharing for two statistic blocks:

        - ``keys[0]`` shares the outer-mixture by topic count matrix, which drives
          both the outer mixture weights and the per-outer-mixture topic weights.
        - ``keys[1]`` shares the topic sufficient statistics by topic index.

        The length estimator is not controlled by this tuple; use keys on the length
        estimator itself if length statistics should be shared. Shared topic keys
        assume topic index ``i`` has the same meaning across the hierarchical
        mixtures being fit. If topic roles are not aligned, keyed sharing will
        over-pool statistics.

    Attributes:
        num_components (int): Number of topic distributions (inner-mixture).
        num_mixtures (int): Number of outer-mixture components.
        estimators (Sequence[ParameterEstimator]): ParameterEstimator objects for the
            topics.
        pseudo_count (Optional[float]): Pseudo-count mass for the outer-mixture by
            topic count matrix.
        suff_stat (Optional[np.ndarray]): 2-d numpy array of dimension
            (num_mixtures, num_components). Prior target for the outer-mixture by
            topic count matrix.
        len_estimator (Optional[ParameterEstimator]): Estimator for the length of inner
            mixture sequences.
        keys (Optional[Tuple[Optional[str], Optional[str]]]): Keys for the
            mixture-by-topic count matrix and the topic sufficient statistics.
        len_dist (Optional[SequenceEncodableProbabilityDistribution]): Fix the length on
            inner-mixture sequence
            distribution.
        name (Optional[str]): Name for object instance.

    """

    def __init__(
        self,
        estimators: Sequence[ParameterEstimator],
        num_mixtures: int,
        len_estimator: Optional[ParameterEstimator] = NullEstimator(),
        len_dist: Optional[SequenceEncodableProbabilityDistribution] = None,
        suff_stat: Optional[np.ndarray] = None,
        pseudo_count: Optional[float] = None,
        name: Optional[str] = None,
        keys: Optional[Tuple[Optional[str], Optional[str]]] = (None, None),
    ) -> None:
        """Initialize a hierarchical-mixture estimator.

        Args:
            estimators (Sequence[ParameterEstimator]): ParameterEstimator objects for
                the topics.
            num_mixtures (int): Number of outer-mixture components.
            len_estimator (Optional[ParameterEstimator]): Estimator for the length of
                inner mixture sequences.
            len_dist (Optional[SequenceEncodableProbabilityDistribution]): Fix the
                length on inner-mixture sequence
                distribution.
            suff_stat (Optional[np.ndarray]): 2-d numpy array of dimension
                (num_mixtures, num_components). Prior target for the outer-mixture by
                topic count matrix. The target is normalized into both outer weights
                and per-outer-mixture topic weights during estimation.
            pseudo_count (Optional[float]): Pseudo-count mass applied to the
                outer-mixture by topic count matrix. With no ``suff_stat`` it smooths
                uniformly across all cells; with ``suff_stat`` it shrinks toward that
                target.
            name (Optional[str]): Set a name to object instance.
            keys (Optional[Tuple[Optional[str], Optional[str]]]): Keys that control
                sharing of sufficient statistics across HierarchicalMixture
                estimators with matching key values. ``keys[0]`` shares the
                outer-mixture by topic count matrix. ``keys[1]`` shares topic
                sufficient statistics by topic index. The tuple does not control the
                length estimator.

        """
        if (
            isinstance(keys, tuple)
            and len(keys) == 2
            and all(isinstance(k, (str, type(None))) for k in keys)
        ):
            self.keys = keys
        else:
            raise TypeError(
                "HierarchialMixtureEstimator requires keys (Tuple[Optional[str], "
                "Optional[str]])."
            )

        self.num_components = len(estimators)
        self.num_mixtures = num_mixtures
        self.estimators = estimators
        self.pseudo_count = pseudo_count
        self.suff_stat = suff_stat
        self.len_estimator = (
            len_estimator if len_estimator is not None else NullEstimator()
        )
        self.keys = keys if keys is not None else (None, None)
        self.len_dist = len_dist if len_dist is not None else NullDistribution()
        self.name = name

    def accumulator_factory(self) -> "HierarchicalMixtureEstimatorAccumulatorFactory":
        """Return a factory sharing one child estimator per topic."""
        est_factories = [u.accumulator_factory() for u in self.estimators]
        len_factory = self.len_estimator.accumulator_factory()
        return HierarchicalMixtureEstimatorAccumulatorFactory(
            factories=est_factories,
            num_mixtures=self.num_mixtures,
            len_factory=len_factory,
            name=self.name,
            keys=self.keys,
        )

    def estimate(
        self,
        nobs: Optional[float],
        suff_stat: Tuple[np.ndarray, Sequence[Any], Optional[Any]],
    ) -> "HierarchicalMixtureDistribution":
        """Estimate a HierarchicalMixtureDistribution from sufficient statistics.

        Args:
            nobs (Optional[float]): Number of observations (not used).
            suff_stat (Tuple[np.ndarray, Sequence[Any], Optional[Any]]): Count matrix,
                topic sufficient statistics, and optional length sufficient statistics.

        Returns:
            HierarchicalMixtureDistribution: Estimated distribution.
        """
        num_components = self.num_components
        num_mixtures = self.num_mixtures
        counts, comp_suff_stats, len_suff_stats = suff_stat
        len_dist = (
            self.len_estimator.estimate(None, len_suff_stats)
            if len_suff_stats is not None
            else self.len_dist
        )

        components = [
            self.estimators[i].estimate(None, comp_suff_stats[i])
            for i in range(num_components)
        ]

        if self.pseudo_count is not None and self.suff_stat is None:
            p = self.pseudo_count / (num_components * num_mixtures)
            taus = counts + p
            w = taus.sum(axis=1, keepdims=True)
            taus /= w
            w /= w.sum()
            w = w.flatten()

        elif self.pseudo_count is not None and self.suff_stat is not None:
            taus = (counts + self.suff_stat * self.pseudo_count) / (
                counts.sum() + self.pseudo_count
            )
            w = taus.sum(axis=1, keepdims=True)
            taus /= w
            w /= w.sum()
            w = w.flatten()

        else:
            taus = counts
            w = taus.sum(axis=1, keepdims=True)
            taus /= w
            w /= w.sum()
            w = w.flatten()

        return HierarchicalMixtureDistribution(
            components, w, taus, len_dist=len_dist, name=self.name, keys=self.keys
        )


class HierarchicalMixtureDataEncoder(DataSequenceEncoder):
    """Encode variable-length hierarchical-mixture observations.

    For ``B`` sequences containing ``M`` total items, the encoded tuple is
    ``(B, idx, cnt, enc_data, enc_len)``. ``idx`` has shape ``(M,)`` and maps each
    flattened item to its sequence; ``cnt`` has shape ``(B,)``; ``enc_data`` encodes
    the flattened items; and ``enc_len`` encodes the ``B`` sequence lengths.

    Attributes:
        topic_encoder (DataSequenceEncoder): DataSequenceEncoder for topic
            distributions. Must be compatible with
            data type T.
        len_encoder (DataSequenceEncoder): DataSequenceEncoder for length of sequences.

    """

    def __init__(
        self, topic_encoder: DataSequenceEncoder, len_encoder: DataSequenceEncoder
    ) -> None:
        """Initialize a hierarchical-mixture data encoder.

        Args:
            topic_encoder (DataSequenceEncoder): DataSequenceEncoder for topic
                distributions. Must be compatible with
                data type T.
            len_encoder (DataSequenceEncoder): DataSequenceEncoder for length of
                sequences.

        """
        self.topic_encoder = topic_encoder
        self.len_encoder = len_encoder

    def __str__(self) -> str:
        """Return a string representation of the encoder."""
        rv = (
            "HierarchicalMixtureDataEncoder(topic_encoder="
            + str(self.topic_encoder)
            + ","
        )
        rv += "len_encoder=" + str(self.len_encoder) + ")"
        return rv

    def __eq__(self, other: object) -> bool:
        """Return whether both child encoders are equal."""
        if isinstance(other, HierarchicalMixtureDataEncoder):
            return (
                other.topic_encoder == self.topic_encoder
                and other.len_encoder == self.len_encoder
            )
        return False

    def seq_encode(
        self, x: Sequence[Sequence[T]]
    ) -> "HierarchicalMixtureEncodedDataSequence":
        """Flatten and encode a batch of sequence observations."""
        sx: List[T] = []
        idx: List[int] = []
        cnt: List[int] = []

        for i, x_i in enumerate(x):
            idx.extend([i] * len(x_i))
            sx.extend(x_i)
            cnt.append(len(x_i))

        enc_len = self.len_encoder.seq_encode(cnt)
        idx_arr = np.asarray(idx, dtype=np.int32)
        cnt_arr = np.asarray(cnt, dtype=np.int32)

        enc_data = self.topic_encoder.seq_encode(sx)

        return HierarchicalMixtureEncodedDataSequence(
            data=(len(x), idx_arr, cnt_arr, enc_data, enc_len)
        )


class HierarchicalMixtureEncodedDataSequence(EncodedDataSequence):
    """Store flattened items, sequence membership, counts, and encoded lengths."""

    def __init__(
        self,
        data: Tuple[
            int, np.ndarray, np.ndarray, EncodedDataSequence, EncodedDataSequence
        ],
    ):
        """Initialize an encoded hierarchical-mixture batch."""
        super().__init__(data=data)

    def __repr__(self) -> str:
        """Return a representation of the encoded batch."""
        return f"HierarchicalMixtureDataEncoder(data={self.data})"
