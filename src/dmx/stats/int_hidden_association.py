r"""Provide low-rank hidden-association models for paired integer bags.

An observation is ``(source, target)``; each bag contains ``(value, count)``
pairs.  Source values lie in :math:`\{0,\ldots,V_1-1\}`, target values in
:math:`\{0,\ldots,V_2-1\}`, and latent states in
:math:`\{0,\ldots,K-1\}`.  Write source counts as :math:`c_v`, target counts as
:math:`d_y`, and :math:`M=\sum_v c_v`.  For every target occurrence, a latent
assignment selects source value :math:`v` with probability :math:`c_v/M`, then
a latent state :math:`H` and target value are drawn using
``cond_weights[v, h]`` and ``state_prob_mat[h, y]``.  With uniform-mixture
weight ``alpha``, the marginalized target probability is

.. math::

   q(y\mid source)=\frac{\alpha}{V_2}+(1-\alpha)
     \sum_v\frac{c_v}{M}\sum_h W_{vh}Q_{hy}.

The joint log density adds ``prev_dist.log_density(source)`` and the log
density of the total target count under ``len_dist``.  EM updates accumulate
expected ``(source value, latent state)`` and ``(latent state, target value)``
counts for the low-rank association term.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, TypeVar, Union, cast

import numba
import numpy as np

from dmx.arithmetic import exp, maxrandint
from dmx.stats._fisher_latent import model_whitener
from dmx.stats._fisher_lengths import length_score_dim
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
from dmx.utils._fisher_kernels import length_weights
from dmx.utils._fisher_mixture import dense_scores
from dmx.utils.fisher import FisherScoreOptions, resolve_fisher_options
from dmx.utils.optsutil import count_by_value

E0 = Tuple[List[Tuple[np.ndarray, ...]], EncodedDataSequence, EncodedDataSequence]
E1 = Tuple[
    Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ],
    EncodedDataSequence,
    EncodedDataSequence,
]

SS1 = TypeVar("SS1")  # suff stat prev
SS2 = TypeVar("SS2")  # suff stat len


class IntegerHiddenAssociationDistribution(SequenceEncodableProbabilityDistribution):
    """Model associations between finite-domain source and target bags.

    ``cond_weights`` has shape ``(V1, K)`` and contains latent-state
    probabilities given source values.  ``state_prob_mat`` has shape ``(K, V2)``
    and contains target probabilities given latent states.

    Attributes:
        cond_weights (np.ndarray): States given words in S1.
        state_prob_mat (np.ndarray): Words in S2 given States.
        len_dist (SequenceEncodableProbabilityDistribution): Distribution for length of
            observations.
            Should be compatible with type Tuple[int, int].
        prev_dist (SequenceEncodableProbabilityDistribution): Distribution for given
            P(S1).
            Should be compatible with Tuple[int, float].
        has_prev_dist (bool): True is there is a non-null prev_dist specified.
        num_vals2 (int): Number of values in S2.
        num_vals1 (int): Number of values in S1.
        num_states (int): Number of hidden states.
        alpha (float): Probability of drawing from uniform vs transition density.
        name (Optional[str]): Set name for object.
        keys (Tuple[Optional[str], Optional[str]): Keys for the weights and states.
        init_prob_vec (np.ndarray): initial prob vector.
        use_numba (bool): If True, numba is used for encoding and estimation.

    """

    def __init__(
        self,
        state_prob_mat: Union[List[List[float]], np.ndarray],
        cond_weights: Union[List[List[float]], np.ndarray],
        alpha: float = 0.0,
        prev_dist: Optional[
            SequenceEncodableProbabilityDistribution
        ] = NullDistribution(),
        len_dist: Optional[
            SequenceEncodableProbabilityDistribution
        ] = NullDistribution(),
        name: Optional[str] = None,
        keys: Tuple[Optional[str], Optional[str]] = (None, None),
        use_numba: bool = False,
    ) -> None:
        """Initialize an integer hidden-association distribution.

        Args:
            state_prob_mat (Union[List[List[float]], np.ndarray]): Target probabilities
                given latent states, with shape ``(K, V2)``.
            cond_weights (Union[List[List[float]], np.ndarray]): Latent-state
                probabilities given source values, with shape ``(V1, K)``.
            alpha (float): Probability of drawing from uniform vs transition density.
            prev_dist (Optional[SequenceEncodableProbabilityDistribution]): Distribution
                for given P(S1).
                Should be compatible with Tuple[int, float].
            len_dist (Optional[SequenceEncodableProbabilityDistribution]): Distribution
                for length of observations.
                Should be compatible with type Tuple[int, int].
            name (Optional[str]): Set name for object.
            keys (Tuple[Optional[str], Optional[str]): Keys for the weights and states.
            use_numba (bool): If True, numba is used for encoding and estimation.

        """
        self.cond_weights = np.asarray(cond_weights, dtype=np.float64)
        super().__init__()
        self.state_prob_mat = np.asarray(state_prob_mat, dtype=np.float64)
        self.len_dist = len_dist if len_dist is not None else NullDistribution()
        self.prev_dist = prev_dist if prev_dist is not None else NullDistribution()
        self.has_prev_dist = not isinstance(self.prev_dist, NullDistribution)
        self.num_vals2 = self.state_prob_mat.shape[1]
        self.num_vals1 = self.cond_weights.shape[0]
        self.num_states = self.state_prob_mat.shape[0]
        self.alpha = alpha
        self.name = name
        self.keys = keys
        self.init_prob_vec = np.empty(0, dtype=np.float64)
        self.use_numba = use_numba

    def __str__(self) -> str:
        """Return an evaluable representation of the distribution."""
        s1 = ",".join(
            [
                "[" + ",".join(map(str, self.state_prob_mat[i, :])) + "]"
                for i in range(len(self.state_prob_mat))
            ]
        )
        s2 = ",".join(
            [
                "[" + ",".join(map(str, self.cond_weights[i, :])) + "]"
                for i in range(len(self.cond_weights))
            ]
        )
        s3 = str(self.alpha)
        s4 = repr(self.prev_dist) if self.prev_dist is None else str(self.prev_dist)
        s5 = str(self.len_dist)
        s6 = repr(self.name)
        s7 = repr(self.keys)

        return (
            f"IntegerHiddenAssociationDistribution([{s1}], [{s2}], alpha={s3}, "
            f"prev_dist={s4}, len_dist={s5}, name={s6}, keys={s7})"
        )

    def density(
        self, x: Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]
    ) -> float:
        """Evaluate the density of a paired source and target bag."""
        return float(exp(self.log_density(x)))

    def log_density(
        self, x: Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]
    ) -> float:
        """Evaluate log density after marginalizing assignments and latent states."""
        nw = self.num_vals2
        a = self.alpha / nw
        b = 1 - self.alpha

        cx = np.asarray([u[1] for u in x[0]])
        vx = np.asarray([u[0] for u in x[0]])
        cy = np.asarray([u[1] for u in x[1]])
        vy = np.asarray([u[0] for u in x[1]])

        n2 = np.sum(cy)

        ll = self.cond_weights[vx, :].T * (cx / np.sum(cx))
        ll = np.dot(ll.T, self.state_prob_mat[:, vy]) * b + a
        log_sum_x = np.log(np.sum(ll, axis=0))
        rv = float(np.dot(log_sum_x, cy))
        # rv += np.dot(np.log(self.init_prob_vec[vx]), cx)

        rv += self.prev_dist.log_density(x[0])
        rv += self.len_dist.log_density(n2)

        return rv

    def seq_log_density(
        self, x: "IntegerHiddenAssociationEncodedDataSequence"
    ) -> np.ndarray:
        """Evaluate log densities for an encoded batch of paired integer bags.

        The regular encoding follows :meth:`log_density`.  The historical Numba
        kernel evaluates only the low-rank association term and does not apply
        the ``alpha`` uniform mixture.
        """
        if not isinstance(x, IntegerHiddenAssociationEncodedDataSequence):
            raise TypeError("Requires IntegerHiddenAssociationEncodedDataSequence.")

        nw = self.num_vals2
        a = self.alpha / nw
        b = 1 - self.alpha

        if not x.numba_enc:

            xx = x.data
            rv = np.zeros(len(xx[0]), dtype=np.float64)

            for i, entry in enumerate(xx[0]):
                vx, cx, vy, cy = entry

                x_mat = self.cond_weights[vx, :].T * (cx / np.sum(cx))
                x_mat = np.dot(x_mat.T, self.state_prob_mat[:, vy]) * b + a
                rv[i] = np.dot(np.log(np.sum(x_mat, axis=0)), cy)
                # rv[i] += np.dot(np.log(self.init_prob_vec[vx]), cx)

            rv += self.prev_dist.seq_log_density(xx[1])
            rv += self.len_dist.seq_log_density(xx[2])

        else:
            (s0, s1, x0, x1, c0, c1, w0), xv, nn = x.data

            rv = np.zeros(len(s0), dtype=np.float64)
            t0 = np.concatenate([[0], s0]).cumsum().astype(np.int32)
            t1 = np.concatenate([[0], s1]).cumsum().astype(np.int32)
            max_len = s0.max()
            numba_seq_log_density(
                self.num_states,
                max_len,
                t0,
                t1,
                x0,
                x1,
                c0,
                c1,
                w0,
                self.cond_weights,
                self.state_prob_mat,
                self.init_prob_vec,
                a,
                b,
                rv,
            )

            rv += self.prev_dist.seq_log_density(xv)
            rv += self.len_dist.seq_log_density(nn)

        return rv

    def _fisher_parts(self, options: FisherScoreOptions) -> List[Tuple[str, int]]:
        """Return ``(name, width)`` of each score block in column order."""
        if not 0.0 <= self.alpha < 1.0:
            raise ValueError(f"alpha must be in [0, 1), got {self.alpha!r}.")
        return [
            ("given", length_score_dim(self.prev_dist, options)),
            ("alpha", 1 if self.alpha > 0.0 else 0),
            ("weights", self.num_vals1 * self.num_states),
            ("states", self.num_states * self.num_vals2),
            ("length", length_score_dim(self.len_dist, options)),
        ]

    def seq_fisher_score(
        self,
        x: "IntegerHiddenAssociationEncodedDataSequence",
        options: Optional[FisherScoreOptions] = None,
    ) -> np.ndarray:
        """Return the whitened score of each paired integer bag.

        Per target occurrence the latent variable is either the uniform
        background (probability ``alpha``) or a pair (source value ``v``,
        state ``h``) with probability ``(1 - alpha) c_v / M * W_vh``. With
        ``r`` the posterior of that latent variable, the raw score stacks the
        source-bag score, the background block ``sum d_y r_uniform - N alpha``
        (omitted if ``alpha == 0``), the weight block
        ``n_vh - (sum_h n_vh) W_vh`` over ``(V1, K)``, the state block
        ``m_hy - (sum_y m_hy) Q_hy`` over ``(K, V2)``, and the length score.
        Here ``n`` and ``m`` are expected assignment counts. With
        ``options.sequence_scaling == "conditional"`` the alpha, weight and
        state blocks are divided by ``sqrt(N)``, ``N`` being the total target
        count. The result is whitened with its covariance over
        ``options.whitening_samples`` draws from this model (seed
        ``options.whitening_seed``). The score follows :meth:`log_density`,
        so for a Numba encoding it includes the ``alpha`` background that the
        Numba density kernel omits.

        Args:
            x: Encoded sequence containing ``N`` paired bags (either encoding).
            options: Score options, also passed to the source and length
                distributions.

        Returns:
            Array of shape ``(N, fisher_dim(options))``.

        Raises:
            TypeError: If ``x`` is not an IntegerHiddenAssociationEncodedDataSequence.
        """
        if not isinstance(x, IntegerHiddenAssociationEncodedDataSequence):
            raise TypeError(
                "IntegerHiddenAssociationDistribution.seq_fisher_score() requires "
                "IntegerHiddenAssociationEncodedDataSequence."
            )
        opts = resolve_fisher_options(options)
        parts = dict(self._fisher_parts(opts))

        def raw_score(
            encoded: "IntegerHiddenAssociationEncodedDataSequence",
        ) -> np.ndarray:
            return self._fisher_raw(encoded, parts, opts)

        return model_whitener(self, raw_score, opts).transform(raw_score(x))

    @staticmethod
    def _fisher_records(
        x: "IntegerHiddenAssociationEncodedDataSequence",
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Return ``(source values, counts, target values, counts)`` per bag."""
        if not x.numba_enc:
            return [(r[0], r[1], r[2], r[3]) for r in x.data[0]]
        (s0, s1, x0, x1, c0, c1, _w0), _xv, _nn = x.data
        t0 = np.concatenate([[0], np.cumsum(s0)])
        t1 = np.concatenate([[0], np.cumsum(s1)])
        return [
            (
                x0[t0[i] : t0[i + 1]],
                c0[t0[i] : t0[i + 1]],
                x1[t1[i] : t1[i + 1]],
                c1[t1[i] : t1[i + 1]],
            )
            for i in range(len(s0))
        ]

    def _fisher_raw(
        self,
        x: "IntegerHiddenAssociationEncodedDataSequence",
        parts: Dict[str, int],
        options: FisherScoreOptions,
    ) -> np.ndarray:
        """Return the unwhitened score of an encoded batch."""
        records = self._fisher_records(x)
        n = len(records)
        k, v1, v2 = self.num_states, self.num_vals1, self.num_vals2
        a = self.alpha / v2
        b = 1.0 - self.alpha
        alpha_block = np.zeros((n, 1))
        w_block = np.zeros((n, v1, k))
        q_block = np.zeros((n, k, v2))
        totals = np.zeros(n)
        for i, (vx, cx, vy, cy) in enumerate(records):
            totals[i] = cy.sum()
            joint = (
                (b * cx / cx.sum())[:, None, None]
                * self.cond_weights[vx, :][:, :, None]
                * self.state_prob_mat[:, vy][None, :, :]
            )
            total = a + joint.sum(axis=(0, 1))
            post = joint / total
            alpha_block[i, 0] = float(np.dot(cy, a / total)) - totals[i] * self.alpha
            counts = np.einsum("y,vhy->vh", cy, post)
            w_block[i, vx, :] = (
                counts - counts.sum(axis=1, keepdims=True) * self.cond_weights[vx, :]
            )
            emitted = cy[None, :] * post.sum(axis=0)
            q_block[i][:, vy] += emitted
            q_block[i] -= emitted.sum(axis=1, keepdims=True) * self.state_prob_mat
        scale = (
            length_weights(totals, "conditional")
            if options.sequence_scaling == "conditional"
            else np.ones(n)
        )
        blocks: List[np.ndarray] = []
        xv, nn = x.data[1], x.data[2]
        if parts["given"]:
            blocks.append(dense_scores(self.prev_dist.seq_fisher_score(xv, options)))
        if parts["alpha"]:
            blocks.append(alpha_block * scale[:, None])
        blocks.append(w_block.reshape(n, -1) * scale[:, None])
        blocks.append(q_block.reshape(n, -1) * scale[:, None])
        if parts["length"]:
            blocks.append(dense_scores(self.len_dist.seq_fisher_score(nn, options)))
        return np.ascontiguousarray(np.hstack(blocks))

    def fisher_dim(self, options: Optional[FisherScoreOptions] = None) -> int:
        """Return the given, ``alpha``, weight, state and length dimensions."""
        return sum(w for _, w in self._fisher_parts(resolve_fisher_options(options)))

    def fisher_field_slices(
        self, options: Optional[FisherScoreOptions] = None
    ) -> Dict[str, slice]:
        """Map ``given``, ``alpha``, ``weights``, ``states``, ``length`` to columns."""
        slices: Dict[str, slice] = {}
        offset = 0
        for name, width in self._fisher_parts(resolve_fisher_options(options)):
            if width:
                slices[name] = slice(offset, offset + width)
                offset += width
        return slices

    def sampler(self, seed: Optional[int] = None) -> "IntegerHiddenAssociationSampler":
        """Create a sampler, requiring non-null source and length models."""
        if isinstance(self.prev_dist, NullDistribution):
            raise RuntimeError(
                "HiddenAssociationSampler requires attribute dist.prev_dist."
            )
        if isinstance(self.len_dist, NullDistribution):
            raise RuntimeError(
                "HiddenAssociationSampler requires attribute dist.size_dist."
            )
        return IntegerHiddenAssociationSampler(self, seed)

    def estimator(
        self, pseudo_count: Optional[float] = None
    ) -> "IntegerHiddenAssociationEstimator":
        """Create an estimator with matching domains and latent-state count."""
        n_vals = (self.num_vals1, self.num_vals2)
        prev_est = self.prev_dist.estimator()
        len_est = self.len_dist.estimator()

        return IntegerHiddenAssociationEstimator(
            num_vals=n_vals,
            num_states=self.num_states,
            alpha=self.alpha,
            prev_estimator=prev_est,
            len_estimator=len_est,
            name=self.name,
            keys=self.keys,
            use_numba=self.use_numba,
        )

    def _num_params(self, seen_keys: Set[str]) -> int:
        """Count ``V1*(K-1) + K*(V2-1)`` plus the ``prev_dist`` and ``len_dist``.

        Rows of ``cond_weights`` and ``state_prob_mat`` are probability vectors.
        ``alpha`` is fixed by the estimator and contributes nothing.
        """
        weight_key, state_key = self.keys
        rv = 0
        if self._key_is_new(weight_key, seen_keys):
            rv += self.num_vals1 * (self.num_states - 1)
        if self._key_is_new(state_key, seen_keys):
            rv += self.num_states * (self.num_vals2 - 1)
        rv += self._child_num_params(self.prev_dist, seen_keys)
        return int(rv + self._child_num_params(self.len_dist, seen_keys))

    def dist_to_encoder(self) -> "IntegerHiddenAssociationDataEncoder":
        """Create an encoder with this distribution's component encoders."""
        prev_encoder = self.prev_dist.dist_to_encoder()
        len_encoder = self.len_dist.dist_to_encoder()
        return IntegerHiddenAssociationDataEncoder(
            prev_encoder, len_encoder, self.use_numba
        )


class IntegerHiddenAssociationSampler(DistributionSampler):
    """Sample paired bags or target bags conditional on a source bag."""

    def __init__(
        self, dist: IntegerHiddenAssociationDistribution, seed: Optional[int] = None
    ) -> None:
        """Initialize an integer hidden-association sampler."""
        super().__init__(dist, seed)
        self.dist = dist

        if isinstance(self.dist.prev_dist, NullDistribution):
            raise RuntimeError(
                "HiddenAssociationSampler requires attribute dist.prev_dist."
            )
        self.prev_sampler = self.dist.prev_dist.sampler(
            seed=self.rng.randint(0, maxrandint)
        )

        if isinstance(self.dist.len_dist, NullDistribution):
            raise RuntimeError(
                "HiddenAssociationSampler requires attribute dist.size_dist."
            )
        self.size_sampler = self.dist.len_dist.sampler(
            seed=self.rng.randint(0, maxrandint)
        )

    def sample_given(self, x: List[Tuple[int, float]]) -> List[Tuple[int, float]]:
        """Draw a grouped target bag conditional on source bag ``x``."""
        slen = int(self.size_sampler.sample())
        rng = np.random.RandomState(self.rng.randint(0, maxrandint))

        x0 = np.asarray([xx[0] for xx in x])
        x1 = np.asarray([xx[1] for xx in x], dtype=float)
        s1 = np.sum(x1)

        if s1 > 0:
            x1 /= s1
        else:
            return []

        v2: List[int] = []
        z1 = rng.choice(len(x0), p=x1, replace=True, size=slen)
        ns = self.dist.num_states
        nw = self.dist.num_vals2

        for zz1 in z1:

            if rng.rand() >= self.dist.alpha:
                u = int(rng.choice(ns, p=self.dist.cond_weights[x0[int(zz1)], :]))
                v2.append(int(rng.choice(nw, p=self.dist.state_prob_mat[u, :])))
            else:
                v2.append(int(rng.choice(nw)))

        return [(int(k), float(v)) for k, v in count_by_value(v2).items()]

    def _sample_single(
        self,
    ) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
        x = cast(List[Tuple[int, float]], self.prev_sampler.sample())
        return x, self.sample_given(x)

    def sample(self, size: Optional[int] = None) -> Union[
        Sequence[Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]],
        Tuple[List[Tuple[int, float]], List[Tuple[int, float]]],
    ]:
        """Draw one paired-bag observation or a batch of observations."""
        if size is None:
            return self._sample_single()
        return [self._sample_single() for i in range(size)]


# pylint: disable-next=too-many-instance-attributes
class IntegerHiddenAssociationAccumulator(SequenceEncodableStatisticAccumulator):
    """Accumulate expected latent assignments and component statistics.

    ``weight_count[v, h]`` records expected source-to-state assignments and
    ``state_count[h, y]`` records expected state-to-target assignments.
    ``init_count`` records source counts but is not used by the estimator.
    Source-bag and target-length statistics are delegated to their component
    accumulators.

    Update responsibilities are normalized over source values and latent states
    for each target value.  They describe the low-rank association component;
    the fixed uniform component selected by ``alpha`` is not included in these
    responsibilities.
    """

    def __init__(
        self,
        num_vals1: int,
        num_vals2: int,
        num_states: int,
        prev_acc: Optional[SequenceEncodableStatisticAccumulator] = NullAccumulator(),
        size_acc: Optional[SequenceEncodableStatisticAccumulator] = NullAccumulator(),
        use_numba: bool = False,
        keys: Optional[Tuple[Optional[str], Optional[str]]] = (None, None),
    ) -> None:
        """Initialize an integer hidden-association accumulator."""
        self.init_count = np.zeros(num_vals1, dtype=np.float64)
        self.weight_count = np.zeros((num_vals1, num_states), dtype=np.float64)
        self.state_count = np.zeros((num_states, num_vals2), dtype=np.float64)
        self.size_accumulator = size_acc if size_acc is not None else NullAccumulator()
        self.prev_accumulator = prev_acc if prev_acc is not None else NullAccumulator()
        self.num_vals1 = num_vals1
        self.num_vals2 = num_vals2
        self.num_states = num_states
        self.use_numba = use_numba
        self.weight_key, self.state_key = keys if keys is not None else (None, None)

        self._init_rng = False
        self._rng_prev: Optional[np.random.RandomState] = None
        self._rng_size: Optional[np.random.RandomState] = None
        self._rng_weight: Optional[np.random.RandomState] = None
        self._rng_state: Optional[np.random.RandomState] = None

    def update(
        self,
        x: Tuple[List[Tuple[int, float]], List[Tuple[int, float]]],
        weight: float,
        estimate: IntegerHiddenAssociationDistribution,
    ) -> None:
        """Add a weighted paired bag using posterior assignment counts."""
        vx = np.asarray([u[0] for u in x[0]], dtype=int)
        cx = np.asarray([u[1] for u in x[0]], dtype=float)
        vy = np.asarray([u[0] for u in x[1]], dtype=int)
        cy = np.asarray([u[1] for u in x[1]], dtype=float)
        nx = np.sum(cx)

        x_mat = (estimate.cond_weights[vx, :].T * (cx / nx)).T
        y_mat = estimate.state_prob_mat[:, vy]
        z_mat = x_mat[:, :, None] * y_mat[None, :, :]

        # [old word] x [state] x [new word]

        ss = np.sum(np.sum(z_mat, axis=0, keepdims=True), axis=1, keepdims=True)
        z_mat /= ss

        self.weight_count[vx, :] += np.dot(z_mat, cy) * weight
        self.state_count[:, vy] += np.sum(z_mat, axis=0) * cy * weight
        self.init_count[vx] += cx

        self.prev_accumulator.update(
            x[0], weight, None if estimate is None else estimate.prev_dist
        )
        self.size_accumulator.update(
            cy.sum(), weight, None if estimate is None else estimate.len_dist
        )

    def _rng_initialize(self, rng: np.random.RandomState) -> None:
        if not self._init_rng:
            seeds = rng.randint(low=0, high=maxrandint, size=4)
            self._rng_state = np.random.RandomState(seed=seeds[0])
            self._rng_weight = np.random.RandomState(seed=seeds[1])
            self._rng_prev = np.random.RandomState(seed=seeds[2])
            self._rng_size = np.random.RandomState(seed=seeds[3])
            self._init_rng = True

    def initialize(
        self,
        x: Tuple[List[Tuple[int, float]], List[Tuple[int, float]]],
        weight: float,
        rng: np.random.RandomState,
    ) -> None:
        """Initialize association statistics with random latent allocations."""
        if not self._init_rng:
            self._rng_initialize(rng)
        assert self._rng_weight is not None
        assert self._rng_state is not None
        assert self._rng_prev is not None
        assert self._rng_size is not None

        vx = np.asarray([u[0] for u in x[0]], dtype=int)
        cx = np.asarray([u[1] for u in x[0]], dtype=float)
        vy = np.asarray([u[0] for u in x[1]], dtype=int)
        cy = np.asarray([u[1] for u in x[1]], dtype=float)

        self.weight_count[vx, :] += (
            self._rng_weight.dirichlet(np.ones(self.num_states), size=len(vx)) * weight
        )
        self.state_count[:, vy] += (
            self._rng_state.dirichlet(np.ones(self.num_states), size=len(vy)).T
            * cy
            * weight
        )
        self.init_count[vx] += cx

        self.prev_accumulator.initialize(x[0], weight, self._rng_prev)
        self.size_accumulator.initialize(cy.sum(), weight, self._rng_size)

    def seq_initialize(
        self,
        x: "IntegerHiddenAssociationEncodedDataSequence",
        weights: np.ndarray,
        rng: np.random.RandomState,
    ) -> None:
        """Initialize statistics from an encoded weighted batch."""
        if not self._init_rng:
            self._rng_initialize(rng)
        assert self._rng_weight is not None
        assert self._rng_state is not None
        assert self._rng_prev is not None
        assert self._rng_size is not None

        if not x.numba_enc:
            xx = x.data

            for i, (entry, weight) in enumerate(zip(xx[0], weights)):
                vx, cx, vy, cy = entry

                self.weight_count[vx, :] += (
                    self._rng_weight.dirichlet(np.ones(self.num_states), size=len(vx))
                    * weight
                )
                self.state_count[:, vy] += (
                    self._rng_state.dirichlet(np.ones(self.num_states), size=len(vy)).T
                    * cy
                    * weight
                )
                self.init_count[vx] += cx

            self.prev_accumulator.seq_initialize(xx[1], weights, self._rng_prev)
            self.size_accumulator.seq_initialize(xx[2], weights, self._rng_size)

        else:

            (s0, s1, x0, x1, c0, c1, _w0), xv, nn = x.data
            weights_0: List[float] = []
            weights_1: List[float] = []

            for i, s0_i in enumerate(s0):
                weights_0.extend([weights[i]] * s0_i * self.num_states)
                weights_1.extend([weights[i]] * s1[i])

            weights_0_arr = np.asarray(weights_0, dtype=np.float64)
            weights_1_arr = np.asarray(weights_1, dtype=np.float64)
            ww0 = (
                self._rng_weight.dirichlet(
                    np.ones(self.num_states), size=len(x0)
                ).flatten()
                * weights_0_arr
            )
            ww0 = np.reshape(ww0, (len(x0), self.num_states))

            self.weight_count += vec_bincount1(
                x=x0, w=ww0, out=np.zeros_like(self.weight_count, dtype=np.float64)
            )

            ww1 = self._rng_state.dirichlet(np.ones(self.num_states), size=len(x1)).T
            ww1 *= np.reshape(c1 * weights_1_arr, (-1, len(x1)))

            self.state_count += vec_bincount2(
                x=x1, w=ww1, out=np.zeros_like(self.state_count, dtype=np.float64)
            )

            self.init_count += np.bincount(
                x0,
                weights=c0
                * weights_0_arr[np.arange(0, len(weights_0_arr), self.num_states)],
                minlength=len(self.init_count),
            )

            self.prev_accumulator.seq_initialize(xv, weights, self._rng_prev)
            self.size_accumulator.seq_initialize(nn, weights, self._rng_size)

    def seq_update(
        self,
        x: "IntegerHiddenAssociationEncodedDataSequence",
        weights: np.ndarray,
        estimate: IntegerHiddenAssociationDistribution,
    ) -> None:
        """Add an encoded weighted batch using posterior assignment counts."""
        if not x.numba_enc:
            xx = x.data

            for _i, (entry, weight) in enumerate(zip(xx[0], weights)):
                vx, cx, vy, cy = entry
                nx = np.sum(cx)
                x_mat = (estimate.cond_weights[vx, :].T * (cx / nx)).T
                y_mat = estimate.state_prob_mat[:, vy]
                z_mat = x_mat[:, :, None] * y_mat[None, :, :]

                # [old word] x [state] x [new word]

                ss = np.sum(np.sum(z_mat, axis=0, keepdims=True), axis=1, keepdims=True)
                z_mat /= ss

                self.weight_count[vx, :] += np.dot(z_mat, cy) * weight
                self.state_count[:, vy] += np.sum(z_mat, axis=0) * cy * weight
                self.init_count[vx] += cx

            self.prev_accumulator.seq_update(
                xx[1], weights, None if estimate is None else estimate.prev_dist
            )
            self.size_accumulator.seq_update(
                xx[2], weights, None if estimate is None else estimate.len_dist
            )
        else:

            (s0, s1, x0, x1, c0, c1, w0), xv, nn = x.data

            t0 = np.concatenate([[0], s0]).cumsum().astype(np.int32)
            t1 = np.concatenate([[0], s1]).cumsum().astype(np.int32)
            max_len = s0.max()

            numba_seq_update(
                self.num_states,
                max_len,
                t0,
                t1,
                x0,
                x1,
                c0,
                c1,
                w0,
                estimate.cond_weights,
                estimate.state_prob_mat,
                self.weight_count,
                self.state_count,
                self.init_count,
                weights,
            )

            self.prev_accumulator.seq_update(
                xv, weights, None if estimate is None else estimate.prev_dist
            )
            self.size_accumulator.seq_update(
                nn, weights, None if estimate is None else estimate.len_dist
            )

    def combine(
        self,
        suff_stat: Tuple[
            np.ndarray, np.ndarray, np.ndarray, Optional[SS1], Optional[SS2]
        ],
    ) -> "IntegerHiddenAssociationAccumulator":
        """Merge association, source-bag, and length statistics."""
        init_count, weight_count, state_count, prev_acc, size_acc = suff_stat

        self.prev_accumulator.combine(prev_acc)
        self.size_accumulator.combine(size_acc)

        self.init_count += init_count
        self.weight_count += weight_count
        self.state_count += state_count

        return self

    def value(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[Any], Optional[Any]]:
        """Return all association and component sufficient statistics."""
        pval = self.prev_accumulator.value()
        sval = self.size_accumulator.value()

        return self.init_count, self.weight_count, self.state_count, pval, sval

    def from_value(
        self, x: Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[SS1], Optional[SS2]]
    ) -> "IntegerHiddenAssociationAccumulator":
        """Replace all sufficient statistics with ``x``."""
        init_count, weight_count, state_count, prev_acc, size_acc = x

        self.init_count = init_count
        self.weight_count = weight_count
        self.state_count = state_count

        self.prev_accumulator.from_value(prev_acc)
        self.size_accumulator.from_value(size_acc)

        return self

    def key_merge(self, stats_dict: Dict[str, Any]) -> None:
        """Merge keyed association and component statistics."""
        if self.weight_key is not None:
            if self.weight_key in stats_dict:
                stats_dict[self.weight_key] += self.weight_count
            else:
                stats_dict[self.weight_key] = self.weight_count.copy()

        if self.state_key is not None:
            if self.state_key in stats_dict:
                stats_dict[self.state_key] += self.state_count
            else:
                stats_dict[self.state_key] = self.state_count.copy()

        self.prev_accumulator.key_merge(stats_dict)
        self.size_accumulator.key_merge(stats_dict)

    def key_replace(self, stats_dict: Dict[str, Any]) -> None:
        """Replace keyed association and component statistics."""
        if self.weight_key is not None:
            if self.weight_key in stats_dict:
                self.weight_count = stats_dict[self.weight_key].copy()

        if self.state_key is not None:
            if self.state_key in stats_dict:
                self.state_count = stats_dict[self.state_key].copy()

        self.prev_accumulator.key_replace(stats_dict)
        self.size_accumulator.key_replace(stats_dict)

    def acc_to_encoder(self) -> "DataSequenceEncoder":
        """Create an encoder compatible with this accumulator."""
        prev_encoder = self.prev_accumulator.acc_to_encoder()
        len_encoder = self.size_accumulator.acc_to_encoder()
        return IntegerHiddenAssociationDataEncoder(
            prev_encoder, len_encoder, self.use_numba
        )


class IntegerHiddenAssociationAccumulatorFactory(StatisticAccumulatorFactory):
    """Create integer hidden-association accumulators."""

    def __init__(
        self,
        num_vals1: int,
        num_vals2: int,
        num_states: int,
        prev_factory: Optional[StatisticAccumulatorFactory] = NullAccumulatorFactory(),
        len_factory: Optional[StatisticAccumulatorFactory] = NullAccumulatorFactory(),
        use_numba: bool = False,
        keys: Tuple[Optional[str], Optional[str]] = (None, None),
    ) -> None:
        """Initialize an integer hidden-association accumulator factory."""
        self.len_factory = (
            len_factory if len_factory is not None else NullAccumulatorFactory()
        )
        self.prev_factory = (
            prev_factory if prev_factory is not None else NullAccumulatorFactory()
        )
        self.keys = keys
        self.use_numba = use_numba
        self.num_vals1 = num_vals1
        self.num_vals2 = num_vals2
        self.num_states = num_states

    def make(self) -> "IntegerHiddenAssociationAccumulator":
        """Create a new accumulator with fresh component accumulators."""
        len_acc = self.len_factory.make()
        prev_acc = self.prev_factory.make()
        return IntegerHiddenAssociationAccumulator(
            num_vals1=self.num_vals1,
            num_vals2=self.num_vals2,
            num_states=self.num_states,
            prev_acc=prev_acc,
            size_acc=len_acc,
            use_numba=self.use_numba,
            keys=self.keys,
        )


class IntegerHiddenAssociationEstimator(ParameterEstimator):
    """Estimate an integer hidden-association distribution.

    Rows of the source-to-state and state-to-target expected-count matrices are
    normalized independently.  If ``pseudo_count`` is set, uniform mass is
    added to both matrices in place before normalization.  Source-bag and
    target-length distributions are estimated from their component statistics;
    ``init_count`` and ``suff_stat`` are retained for compatibility but do not
    affect the fitted distribution.

    Attributes:
        num_vals (Union[List[int], Tuple[int, int], int]): Number of values in S1 and
            S2. Either length 2, if int
            value is set to num_vals1 and num_vals2.
        num_states (int): Number of hidden states.
        alpha (float): Prob of drawing from uniform, (1-alpha) draw from transition
            density.
        prev_estimator (ParameterEstimator): Estimator for the previous word set. Must
            be compatible with
            Tuple[int, float]. Defaults to NullEstimator().
        len_estimator (ParameterEstimator): Estimator for the length of observations.
            Must be compatible
            with Tuple[int, int]. Defaults to NullEstimator().
        suff_stat (Optional[Any]): Kept for consistency.
        pseudo_count (Optional[float]): Kept for consistency.
        use_numba (bool): If true Numba is used for encoding and vectorized function
            calls.
        name (Optional[str]): Set a name to the object instance.
        keys (Tuple[Optional[str], Optional[str]]): Set the keys for weights and
            transitions.
        num_vals1 (int): Number of values in set 1.
        num_vals2 (int): Number of values in set 2.

    """

    # This estimator preserves a long-standing public constructor shape.
    # pylint: disable-next=too-many-positional-arguments
    def __init__(
        self,
        num_vals: Union[List[int], Tuple[int, int], int],
        num_states: int,
        alpha: float = 0.0,
        prev_estimator: Optional[ParameterEstimator] = NullEstimator(),
        len_estimator: Optional[ParameterEstimator] = NullEstimator(),
        suff_stat: Optional[Any] = None,
        pseudo_count: Optional[float] = None,
        use_numba: bool = False,
        name: Optional[str] = None,
        keys: Optional[Tuple[Optional[str], Optional[str]]] = (None, None),
    ) -> None:
        """Initialize an integer hidden-association estimator.

        Args:
            num_vals (Union[List[int], Tuple[int, int], int]): Number of values in S1
                and S2. Either length 2, if int
                value is set to num_vals1 and num_vals2.
            num_states (int): Number of hidden states.
            alpha (float): Prob of drawing from uniform, (1-alpha) draw from transition
                density.
            prev_estimator (Optional[ParameterEstimator]): Estimator for the previous
                word set. Must be compatible with
                Tuple[int, float].
            len_estimator (Optional[ParameterEstimator]): Estimator for the length of
                observations. Must be compatible
                with Tuple[int, int].
            suff_stat (Optional[Any]): Kept for consistency.
            pseudo_count (Optional[float]): Kept for consistency.
            use_numba (bool): If true Numba is used for encoding and vectorized function
                calls.
            name (Optional[str]): Set a name to the object instance.
            keys (Optional[Tuple[Optional[str], Optional[str]]]): Set the keys for
                weights and transitions.

        """
        self.prev_estimator = (
            prev_estimator if prev_estimator is not None else NullEstimator()
        )
        self.len_estimator = (
            len_estimator if len_estimator is not None else NullEstimator()
        )
        self.pseudo_count = pseudo_count
        self.suff_stat = suff_stat
        self.num_vals = num_vals
        self.num_states = num_states
        self.alpha = alpha
        self.use_numba = use_numba
        self.name = name
        self.keys = keys if keys is not None else (None, None)

        if isinstance(num_vals, (tuple, list)):
            if len(num_vals) >= 2:
                self.num_vals1 = num_vals[0]
                self.num_vals2 = num_vals[1]
            elif len(num_vals) == 1:
                self.num_vals1 = num_vals[0]
                self.num_vals2 = num_vals[0]
        else:
            self.num_vals1 = num_vals
            self.num_vals2 = num_vals

    def accumulator_factory(self) -> "IntegerHiddenAssociationAccumulatorFactory":
        """Create a factory for compatible sufficient-statistic accumulators."""
        len_factory = self.len_estimator.accumulator_factory()
        prev_factory = self.prev_estimator.accumulator_factory()

        return IntegerHiddenAssociationAccumulatorFactory(
            self.num_vals1,
            self.num_vals2,
            self.num_states,
            prev_factory,
            len_factory,
            self.use_numba,
            self.keys,
        )

    def estimate(
        self,
        nobs: Optional[float],
        suff_stat: Tuple[
            np.ndarray, np.ndarray, np.ndarray, Optional[SS1], Optional[SS2]
        ],
    ) -> "IntegerHiddenAssociationDistribution":
        """Estimate model matrices and component distributions."""
        init_count, weight_count, state_count, prev_stats, size_stats = suff_stat

        len_dist = self.len_estimator.estimate(nobs, size_stats)
        prev_dist = self.prev_estimator.estimate(nobs, prev_stats)

        if self.pseudo_count is not None:
            init_count += self.pseudo_count / len(init_count)
            state_count += self.pseudo_count / (self.num_states * self.num_vals2)
            weight_count += self.pseudo_count / (self.num_states * self.num_vals1)

        # init_prob = init_count / np.sum(init_count)

        wsum = np.sum(weight_count, axis=1, keepdims=True)
        ssum = np.sum(state_count, axis=1, keepdims=True)
        ssum[ssum == 0] = 1.0
        wsum[wsum == 0] = 1.0

        weight_prob = weight_count / wsum
        state_prob = state_count / ssum

        # return IntegerHiddenAssociationDistribution(init_prob, state_prob,
        # weight_prob, self.alpha, len_dist)
        return IntegerHiddenAssociationDistribution(
            state_prob_mat=state_prob,
            cond_weights=weight_prob,
            alpha=self.alpha,
            prev_dist=prev_dist,
            use_numba=self.use_numba,
            len_dist=len_dist,
            name=self.name,
            keys=self.keys,
        )


class IntegerHiddenAssociationDataEncoder(DataSequenceEncoder):
    """Encode paired integer bags for vectorized or Numba-backed operations.

    The regular representation stores four arrays per observation.  The Numba
    representation flattens values and counts across observations and records
    per-observation unique-value counts and total source counts.  Both forms
    also carry encoded source bags and target-count totals.
    """

    def __init__(
        self,
        prev_encoder: DataSequenceEncoder,
        len_encoder: DataSequenceEncoder,
        use_numba: bool,
    ) -> None:
        """Initialize an integer hidden-association encoder."""
        self.prev_encoder = prev_encoder
        self.len_encoder = len_encoder
        self.use_numba = use_numba

    def __str__(self) -> str:
        """Return a representation of the encoder."""
        s = (
            "IntegerHiddenAssociationDataEncoder(prev_encoder="
            + str(self.prev_encoder)
            + ",len_encoder="
        )
        s += str(self.len_encoder) + ",use_numba=" + str(self.use_numba) + ")"
        return s

    def __eq__(self, other: object) -> bool:
        """Return whether two encoders have equal configuration."""
        if isinstance(other, IntegerHiddenAssociationDataEncoder):
            cond0 = self.prev_encoder == other.prev_encoder
            cond1 = self.len_encoder == other.len_encoder
            cond2 = self.use_numba == other.use_numba
            return cond0 and cond1 and cond2
        return False

    def _seq_encode(
        self, x: Sequence[Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]]
    ) -> "IntegerHiddenAssociationEncodedDataSequence":
        """Sequence encoding for use with without numba.

        Returns 'rv' Tuple of
            rv[0] (List[Tuple[ndarray[int], ndarray[float], ndarray[int],
            ndarray[float]]]): List of Tuples containing
                Flattened numpy arrays of x0 values, x0 counts, x1 values, x1 counts.
            rv[1] (E1): Sequence encoded output from list of Tuples containing sum of
            counts for
                x0 and x1.
            rv[2] (E2): Sequence encoding of x0 from prev_encoder.

        Args:
            x: Sequence of iid integer hidden association observations.

        Returns:
            See rv above.

        """
        rv: List[Tuple[np.ndarray, ...]] = []
        nn: List[float] = []

        for xx in x:
            rv0: List[np.ndarray] = []
            for c_vec in xx:
                rv0.append(np.asarray([v for v, c in c_vec], dtype=int))
                rv0.append(np.asarray([c for v, c in c_vec], dtype=float))
            nn0 = np.sum(rv0[-1])

            rv.append(tuple(rv0))
            nn.append(nn0)

        nn_enc = self.len_encoder.seq_encode(nn)
        xv = self.prev_encoder.seq_encode([x[0] for x in x])

        return IntegerHiddenAssociationEncodedDataSequence(
            data=(rv, xv, nn_enc), use_numba=False
        )

    def seq_encode(
        self, x: Sequence[Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]]
    ) -> "IntegerHiddenAssociationEncodedDataSequence":
        """Sequence encoding for integer hidden association observations.

        If numba is not used see _seq_encode(). Else the following is returned a Tuple
        of the following form is returned
        None, ((s0, s1, x0, x1, c0, c1, w0), xv, nn) with,

            s0 (np.ndarray): Numpy array of lengths for length of x[i][0]
            s1 (np.ndarray): Numpy array of lengths for length of x[i][1].
            x0 (np.ndarray): Flattened numpy array of values from x[i][0].
            x1 (np.ndarray): Flattened numpy array of values from x[i][1].
            c0 (np.ndarray): Flattened numpy array of counts from x[i][0].
            c1 (np.ndarray): Flattened numpy array of counts from x[i][1].
            w0 (np.ndarray): Numpy array of sum of counts for each x[i][0].
            xv (E1): Sequence encoded flattened values of x[i][0].
            nn (E2): Sequence encoded values of lengths (counts).

        Args:
            x: Sequence of iid integer hidden association observations.

        Returns:
            See above.

        """
        if not self.use_numba:
            return self._seq_encode(x)
        x1: List[int] = []
        x0: List[int] = []
        s1: List[int] = []
        s0: List[int] = []
        c0: List[float] = []
        c1: List[float] = []
        w0: List[float] = []
        nn: List[float] = []

        for _i, xx in enumerate(x):
            xx0 = [v for v, c in xx[0]]
            cc0 = [c for v, c in xx[0]]
            xx1 = [v for v, c in xx[1]]
            cc1 = [c for v, c in xx[1]]

            x0.extend(xx0)
            x1.extend(xx1)
            c0.extend(cc0)
            c1.extend(cc1)
            w0.append(sum(cc0))
            s1.append(len(xx1))
            s0.append(len(xx0))
            nn.append(sum(cc1))

        nn_enc = self.len_encoder.seq_encode(nn)
        xv = self.prev_encoder.seq_encode([x[0] for x in x])

        x0_arr = np.asarray(x0, dtype=np.int32)
        x1_arr = np.asarray(x1, dtype=np.int32)
        c0_arr = np.asarray(c0, dtype=np.float64)
        c1_arr = np.asarray(c1, dtype=np.float64)
        s0_arr = np.asarray(s0, dtype=np.int32)
        s1_arr = np.asarray(s1, dtype=np.int32)
        w0_arr = np.asarray(w0, dtype=np.float64)

        return IntegerHiddenAssociationEncodedDataSequence(
            data=((s0_arr, s1_arr, x0_arr, x1_arr, c0_arr, c1_arr, w0_arr), xv, nn_enc),
            use_numba=True,
        )


class IntegerHiddenAssociationEncodedDataSequence(EncodedDataSequence):
    """Store an encoded batch of paired integer-bag observations.

    Notes:
        E0 = Tuple[List[Tuple[np.ndarray, ...]], EncodedDataSequence,
        EncodedDataSequence]
        E1 = Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
        np.ndarray, np.ndarray],
        EncodedDataSequence, EncodedDataSequence]

    Attributes:
        data (Union[E0, E1]): Encoded data. E1 is for numba use.
        numba_enc (bool): If True, a numba encoding was passed.

    """

    def __init__(self, data: Union[E0, E1], use_numba: bool = False) -> None:
        """Initialize an encoded integer hidden-association batch.

        Args:
            data (Union[E0, E1]): Encoded data; ``E1`` is the Numba form.
            use_numba (bool): If True, a numba encoding was passed.

        """
        super().__init__(data=data)
        self.numba_enc = use_numba

    def __repr__(self) -> str:
        """Return a representation of the encoded batch."""
        return (
            f"IntegerHiddenAssociationEncodedDataSequence(data={self.data}, "
            f"use_numba={self.numba_enc})"
        )


@numba.njit(
    "void(int64, int64, int32[:], int32[:], int32[:], int32[:], float64[:], "
    "float64[:], "
    "float64[:], float64[:,:], "
    "float64[:,:], float64[:], float64, float64, float64[:])"
)
def numba_seq_log_density(  # pylint: disable=too-many-positional-arguments,unused-argument
    num_states: int,
    max_len1: int,
    t0: np.ndarray,
    t1: np.ndarray,
    x0: np.ndarray,
    x1: np.ndarray,
    c0: np.ndarray,
    c1: np.ndarray,
    w0: np.ndarray,
    cond_weights: np.ndarray,
    state_prob_mat: np.ndarray,
    init_prob_vec: np.ndarray,
    a: float,
    b: float,
    out: np.ndarray,
) -> None:
    """Evaluate low-rank association log densities into ``out``."""
    x_mat = np.zeros((max_len1, num_states), dtype=np.float64)

    for i in range(len(t0) - 1):

        vx = x0[t0[i] : t0[i + 1]]
        cx = c0[t0[i] : t0[i + 1]]
        vy = x1[t1[i] : t1[i + 1]]
        cy = c1[t1[i] : t1[i + 1]]
        sx = w0[i]

        l1 = t0[i + 1] - t0[i]
        l2 = t1[i + 1] - t1[i]

        for j in range(l1):
            temp = cx[j] / sx
            # out[i] += math.log(init_prob_vec[vx[j]])*cx[j]
            for k in range(num_states):
                x_mat[j, k] = cond_weights[vx[j], k] * temp

        for w in range(l2):
            wid = vy[w]
            temp_sum = 0
            for j in range(l1):
                for k in range(num_states):
                    temp_sum += x_mat[j, k] * state_prob_mat[k, wid]
            out[i] += math.log(temp_sum) * cy[w]


@numba.njit(
    "void(int64, int64, int32[:], int32[:], int32[:], int32[:], float64[:], "
    "float64[:], "
    "float64[:], float64[:,:], "
    "float64[:,:], float64[:,:], float64[:,:], float64[:], float64[:])"
)
def numba_seq_update(  # pylint: disable=too-many-positional-arguments,unused-argument
    num_states: int,
    max_len1: int,
    t0: np.ndarray,
    t1: np.ndarray,
    x0: np.ndarray,
    x1: np.ndarray,
    c0: np.ndarray,
    c1: np.ndarray,
    w0: np.ndarray,
    cond_weights: np.ndarray,
    state_prob_mat: np.ndarray,
    weight_count: np.ndarray,
    state_count: np.ndarray,
    init_count: np.ndarray,
    weights: np.ndarray,
) -> None:
    """Accumulate Numba-backed expected association counts in place."""
    x_mat = np.zeros((max_len1, num_states), dtype=np.float64)
    z_mat = np.zeros((max_len1, num_states), dtype=np.float64)

    for i in range(len(t0) - 1):

        weight = weights[i]
        vx = x0[t0[i] : t0[i + 1]]
        cx = c0[t0[i] : t0[i + 1]]
        vy = x1[t1[i] : t1[i + 1]]
        cy = c1[t1[i] : t1[i + 1]]

        l1 = t0[i + 1] - t0[i]
        l2 = t1[i + 1] - t1[i]

        nx = w0[i]

        for j in range(l1):
            temp = cx[j] / nx
            # init_count[vx[j]] += cx[j] * weight
            for k in range(num_states):
                x_mat[j, k] = cond_weights[vx[j], k] * temp

        for w in range(l2):
            wid = vy[w]
            temp_sum = 0
            for j in range(l1):
                for k in range(num_states):
                    temp = x_mat[j, k] * state_prob_mat[k, wid]
                    z_mat[j, k] = temp
                    temp_sum += temp

            temp_weight = cy[w] * weight / temp_sum
            for j in range(l1):
                for k in range(num_states):
                    temp = temp_weight * z_mat[j, k]
                    weight_count[vx[j], k] += temp
                    state_count[k, wid] += temp


@numba.njit("float64[:,:](int32[:], float64[:,:], float64[:,:])")
def vec_bincount1(x: np.ndarray, w: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Numba bincount on the rows of matrix w for groups x.

    Args:
        x (np.ndarray[np.float64]): Group ids of rows
        w (np.ndarray[np.float64]): N by S numpy array with rows corresponding to x
        out (np.ndarray[np.float64]): Unique values in support of x by S.

    Returns:
        Numpy 2-d array.

    """
    for i, x_i in enumerate(x):
        out[x_i, :] += w[i, :]
    return out


@numba.njit("float64[:,:](int32[:], float64[:,:], float64[:,:])")
def vec_bincount2(x: np.ndarray, w: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Numba bincount on the rows of matrix w for groups x.

    N = len(x)
    S = number of states.
    U = unique values in x can take on.

    Args:
        x (np.ndarray[np.float64]): Group ids of columns of w.
        w (np.ndarray[np.float64]): S by N numpy array with cols corresponding to x
        out (np.ndarray[np.float64]): S by U matrix.

    Returns:
        Numpy 2-d array.

    """
    for j, x_j in enumerate(x):
        out[:, x_j] += w[:, j]
    return out
