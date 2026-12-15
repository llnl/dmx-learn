"""Provide a sparse lexical association model for two weighted token bags.

Defines the SparseMarkovAssociationDistribution, SparseMarkovAssociationSampler,
SparseMarkovAssociationAccumulatorFactory, SparseMarkovAssociationAccumulator,
SparseMarkovAssociationEstimator, and
the SparseMarkovAssociationDataEncoder classes for use with dmx-learn.

Data type:  Tuple[List[Tuple[int, float]], List[Tuple[int, float]]].

The SparseMarkovAssociation model is a generative model for two sets of words S_1
={w_{1,1},...,w_{1,n}} and
S_2 ={w_{2,1},...,w_{2,m}} over W possible words. The model assumes a hidden set of
assignments
A_2 = {a_{2,1},...,a_{2,m}} where a_{2,j} takes on values in {1,2,...,m}. The observed
likelihood function is
computed from P(S_1, S_2) = P(S_2 | S_1) P(S_1), where

    (1) log(P(S_2|S_1)) = sum_{i=1}^{m} log(P(w_{2,i}|w_{1,1},...,w_{1,n})
                        = sum_{i=1}^{m} log( (1/m)*sum_{j=1}^{n} (1-alpha)*P(w_{2,i} |
                        w_{1,j}) + alpha/W).
    (2) log(P(S_1)) = sum_{j=1}^{n} log( (1-alpha)*P(w_{1,j} + alpha/W ).

An observation is ``(S1, S2)``, where each bag contains ``(token_id, weight)``
pairs. ``init_prob_vec`` scores tokens in ``S1`` and sparse
``cond_prob_mat[target, source]`` maps source tokens to target tokens. For
each target token, the likelihood averages its conditional probability across
the source bag and mixes it with a uniform ``alpha`` background. The model is
an alignment-marginal approximation: it does not retain an explicit alignment
variable in its public input. Estimation accumulates expected sparse
source-target associations and normalizes rows into conditional probabilities.
``low_memory`` selects an equivalent encoded representation that trades memory
for repeated sparse operations.
"""

import itertools
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, TypeVar, Union, cast

import numpy as np
from scipy.sparse import csr_matrix, lil_matrix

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

T = Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]
SS1 = TypeVar("SS1")
E0 = List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
E1 = Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]


class SparseMarkovAssociationDistribution(SequenceEncodableProbabilityDistribution):
    """Represent a sparse source-to-target bag association distribution.

    Attributes:
        init_prob_vec (np.ndarray): Probabilities for the first set of words S1.
        cond_prob_mat (csr_matrix): Sparse matrix defining the probabilities for mapping
            words in S1 to S2. Its dimensions are the S2 vocabulary size by the S1
            vocabulary size.
        alpha (float): Regularization parameter (should be between 0 and 1).
        len_dist (SequenceEncodableProbabilityDistribution): Distribution for length of
            words. Must be
            compatible with Tuple[int, int]
        low_memory (bool): If True, uses low_memory function calls.

    """

    def __init__(
        self,
        init_prob_vec: Union[Sequence[float], np.ndarray],
        cond_prob_mat: csr_matrix,
        alpha: float = 0.0,
        len_dist: Optional[
            SequenceEncodableProbabilityDistribution
        ] = NullDistribution(),
        low_memory: bool = False,
    ) -> None:
        """Initialize a sparse source-to-target association distribution.

        Args:
            init_prob_vec (Union[Sequence[float], np.ndarray]): Probabilities for the
                first set of words S1.
            cond_prob_mat (csr_matrix): Sparse matrix defining the probabilities for
                mapping words in S1 to S2. Its dimensions are the S2 vocabulary size by
                the S1 vocabulary size.
            alpha (float): Regularization parameter (should be between 0 and 1).
            len_dist (Optional[SequenceEncodableProbabilityDistribution]): Distribution
                for length of words. Must be
                compatible with Tuple[int, int].
            low_memory (bool): If True, uses low_memory function calls.

        """
        super().__init__()
        self.init_prob_vec = np.asarray(init_prob_vec, dtype=np.float64)
        self.cond_prob_mat = csr_matrix(cond_prob_mat, dtype=np.float64)
        self.len_dist = len_dist if len_dist is not None else NullDistribution()
        self.num_vals = len(init_prob_vec)
        self.alpha = alpha
        self.low_memory = low_memory

    def __str__(self) -> str:
        """Return an evaluable distribution representation."""
        s1 = ",".join(map(str, self.init_prob_vec))
        temp = self.cond_prob_mat.nonzero()
        tt = np.asarray(self.cond_prob_mat[temp[0], temp[1]]).flatten()
        s20 = ",".join(map(str, tt))
        s21 = ",".join(map(str, temp[0]))
        s22 = ",".join(map(str, temp[1]))
        s2 = f"([{s20}], ([{s21}],[{s22}]))"
        s3 = str(self.alpha)
        s4 = str(self.len_dist)
        return (
            f"SparseMarkovAssociationDistribution([{s1}], {s2}, alpha={s3}, "
            f"len_dist={s4})"
        )

    def density(
        self, x: Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]
    ) -> float:
        """Return the density of one weighted source-target bag pair."""
        return float(exp(self.log_density(x)))

    def log_density(
        self, x: Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]
    ) -> float:
        """Return the log density of one weighted source-target bag pair."""
        nw = self.num_vals
        a = self.alpha / nw
        b = 1 - self.alpha

        vx = np.asarray([u[0] for u in x[0]], dtype=int)
        cx = np.asarray([u[1] for u in x[0]], dtype=float)
        vy = np.asarray([u[0] for u in x[1]], dtype=int)
        cy = np.asarray([u[1] for u in x[1]], dtype=float)

        nx = np.sum(cx)
        ny = np.sum(cy)

        temp = self.cond_prob_mat[vx[:, None], vy].toarray()
        ll2 = np.dot(np.log(np.dot((temp * b + a).T, cx / nx)), cy)
        rv = ll2  # + ll2
        rv += self.len_dist.log_density([nx, ny])

        return float(rv)

    def seq_log_density(
        self, x: "SparseMarkovAssociationEncodedDataSequence"
    ) -> np.ndarray:
        """Return log densities for an encoded batch of bag pairs."""
        if not isinstance(x, SparseMarkovAssociationEncodedDataSequence):
            raise TypeError(
                "Requires SparseMarkovAssociationEncodedDataSequence for `seq_` calls."
            )

        nw = self.num_vals
        a = self.alpha / nw
        b = 1 - self.alpha

        xlen = len(x.data[0])

        if x.data[3] is not None:

            (
                _obsidx,
                seqidx,
                pairidx,
                cxvec,
                _cyvec,
                _fsqxvec,
                _fvxvec,
                _fcxvec,
                fsqyvec,
                fcyvec,
            ) = x.data[3]

            vv = x.data[2]

            p = np.asarray(self.cond_prob_mat[vv[:, 0], vv[:, 1]]).flatten()
            p = p * b + a
            sval = np.bincount(seqidx, weights=p[pairidx] * cxvec)
            np.log(sval, out=sval)
            sval *= fcyvec
            rv = np.bincount(fsqyvec, weights=sval, minlength=xlen)

        else:
            rv = np.zeros(len(x.data[0]), dtype=np.float64)

            for i, entry in enumerate(x.data[0]):
                xx, cx, yy, cy = entry
                nx = np.sum(cx)

                temp = self.cond_prob_mat[xx[:, None], yy].toarray()
                ll2 = np.dot(np.log(np.dot((temp * b + a).T, cx / nx)), cy)
                rv[i] = ll2  # + ll2

        if not isinstance(self.len_dist, NullDistribution):
            lln = self.len_dist.seq_log_density(x.data[1])
            rv += lln

        return rv

    def seq_fisher_score(
        self,
        x: "SparseMarkovAssociationEncodedDataSequence",
        options: Optional[FisherScoreOptions] = None,
    ) -> np.ndarray:
        """Return the whitened score of each source-target bag pair.

        The density is conditional on the source bag, so ``init_prob_vec`` and
        the fixed ``alpha`` carry no score. Per target occurrence the latent
        variable is the uniform background (probability ``alpha``) or a source
        token ``j`` with probability ``(1 - alpha) c_j / M``. With ``r_jy`` the
        posterior of source ``j`` for target ``y``, the raw score has, for each
        stored entry ``(v, y)`` of ``cond_prob_mat``, the column
        ``n_vy - (sum_y n_vy) P_vy`` with ``n_vy`` the expected number of
        transitions from ``v`` to ``y``, followed by the length score. With
        ``options.sequence_scaling == "conditional"`` the transition block is
        divided by ``sqrt(N)``, ``N`` being the total target count. The result
        is whitened with its covariance over ``options.whitening_samples``
        draws from this model (seed ``options.whitening_seed``). The block has
        one column per stored entry, so it is dense and large for big
        vocabularies.

        Args:
            x: Encoded sequence containing ``N`` bag pairs (either encoding).
            options: Score options, also passed to the length distribution.

        Returns:
            Array of shape ``(N, fisher_dim(options))``.

        Raises:
            TypeError: If ``x`` is not a SparseMarkovAssociationEncodedDataSequence.
        """
        if not isinstance(x, SparseMarkovAssociationEncodedDataSequence):
            raise TypeError(
                "SparseMarkovAssociationDistribution.seq_fisher_score() requires "
                "SparseMarkovAssociationEncodedDataSequence."
            )
        opts = resolve_fisher_options(options)

        def raw_score(
            encoded: "SparseMarkovAssociationEncodedDataSequence",
        ) -> np.ndarray:
            return self._fisher_raw(encoded, opts)

        return model_whitener(self, raw_score, opts).transform(raw_score(x))

    def _fisher_raw(
        self,
        x: "SparseMarkovAssociationEncodedDataSequence",
        options: FisherScoreOptions,
    ) -> np.ndarray:
        """Return the unwhitened score of an encoded batch."""
        cond = self.cond_prob_mat.copy()
        cond.sort_indices()
        a = self.alpha / self.num_vals
        b = 1.0 - self.alpha
        records = x.data[0]
        n = len(records)
        block = np.zeros((n, cond.nnz))
        totals = np.zeros(n)
        for i, (vx, cx, vy, cy) in enumerate(records):
            totals[i] = cy.sum()
            probs = np.asarray(cond[vx][:, vy].todense())
            joint = (b * cx / cx.sum())[:, None] * probs
            post = joint / (a + joint.sum(axis=0))
            emitted = post * cy[None, :]
            for j, v in enumerate(vx):
                start, stop = cond.indptr[v], cond.indptr[v + 1]
                row = slice(start, stop)
                block[i, row] -= emitted[j].sum() * cond.data[row]
                hit = np.searchsorted(cond.indices[row], vy)
                hit[hit >= stop - start] = 0
                match = cond.indices[row][hit] == vy
                block[i, start + hit[match]] += emitted[j, match]
        if options.sequence_scaling == "conditional":
            block *= length_weights(totals, "conditional")[:, None]
        blocks = [block]
        if length_score_dim(self.len_dist, options) > 0:
            blocks.append(
                dense_scores(self.len_dist.seq_fisher_score(x.data[1], options))
            )
        return np.ascontiguousarray(np.hstack(blocks))

    def fisher_dim(self, options: Optional[FisherScoreOptions] = None) -> int:
        """Return the stored entries of ``cond_prob_mat`` plus the length."""
        opts = resolve_fisher_options(options)
        return int(self.cond_prob_mat.nnz + length_score_dim(self.len_dist, opts))

    def fisher_field_slices(
        self, options: Optional[FisherScoreOptions] = None
    ) -> Dict[str, slice]:
        """Map ``transitions`` and ``length`` to their columns."""
        opts = resolve_fisher_options(options)
        nnz = int(self.cond_prob_mat.nnz)
        slices = {"transitions": slice(0, nnz)}
        length = length_score_dim(self.len_dist, opts)
        if length:
            slices["length"] = slice(nnz, nnz + length)
        return slices

    def sampler(self, seed: Optional[int] = None) -> "SparseMarkovAssociationSampler":
        """Create a sampler for sparse source-target associations."""
        return SparseMarkovAssociationSampler(self, seed)

    def estimator(
        self, pseudo_count: Optional[float] = None
    ) -> "SparseMarkovAssociationEstimator":
        """Create an estimator for initial and conditional probabilities."""
        return SparseMarkovAssociationEstimator(
            num_vals=self.num_vals,
            alpha=self.alpha,
            len_estimator=self.len_dist.estimator(),
            low_memory=self.low_memory,
        )

    def _num_params(self, seen_keys: Set[str]) -> int:
        """Count free parameters.

        The count is ``num_vals - 1`` for the initial probabilities, plus
        ``n_i - 1`` for each source row ``i`` of ``cond_prob_mat`` with ``n_i > 0``
        stored nonzero entries, plus ``len_dist``. ``alpha`` is fixed and not
        counted.
        """
        row_nnz = np.diff(self.cond_prob_mat.indptr)
        rv = max(self.num_vals - 1, 0)
        rv += int(np.sum(row_nnz[row_nnz > 0] - 1))
        rv += self._child_num_params(self.len_dist, seen_keys)
        return int(rv)

    def dist_to_encoder(self) -> "SparseMarkovAssociationDataEncoder":
        """Return an encoder using this distribution's memory mode."""
        return SparseMarkovAssociationDataEncoder(
            len_encoder=self.len_dist.dist_to_encoder(), low_memory=self.low_memory
        )


class SparseMarkovAssociationSampler(DistributionSampler):
    """Sample weighted token-bag association observations."""

    def __init__(
        self, dist: SparseMarkovAssociationDistribution, seed: Optional[int] = None
    ) -> None:
        """Initialize sparse association sampling state."""
        super().__init__(dist, seed)
        self.dist = dist
        self.size_sampler = self.dist.len_dist.sampler(
            seed=self.rng.randint(0, maxrandint)
        )

    def _sample_single(self) -> T:
        """Draw one source-target observation pair."""
        slens = cast(Sequence[int], self.size_sampler.sample())
        rng = np.random.RandomState(self.rng.randint(0, maxrandint))

        v1 = [
            int(v)
            for v in rng.choice(
                len(self.dist.init_prob_vec),
                p=self.dist.init_prob_vec,
                replace=True,
                size=int(slens[0]),
            )
        ]
        v2: List[int] = []

        z1 = [int(v) for v in rng.choice(len(v1), replace=True, size=int(slens[1]))]
        nw = self.dist.num_vals

        for zz1 in z1:

            if rng.rand() > self.dist.alpha:
                p = self.dist.cond_prob_mat[v1[zz1], :].toarray().flatten()
                v2.append(int(rng.choice(nw, p=p)))
            else:
                v2.append(int(rng.choice(nw)))

        return (
            [(int(k), float(v)) for k, v in count_by_value(v1).items()],
            [(int(k), float(v)) for k, v in count_by_value(v2).items()],
        )

    def sample(self, size: Optional[int] = None) -> Union[T, Sequence[T]]:
        """Draw one observation pair, or ``size`` independent pairs."""
        if size is None:
            return self._sample_single()

        return [self._sample_single() for i in range(size)]


class SparseMarkovAssociationAccumulator(SequenceEncodableStatisticAccumulator):
    """Accumulate sparse expected association and initial-token counts."""

    def __init__(
        self,
        num_vals: int,
        size_acc: Optional[SequenceEncodableStatisticAccumulator] = NullAccumulator(),
        keys: Tuple[Optional[str], Optional[str]] = (None, None),
        low_memory: bool = True,
    ) -> None:
        """Initialize sparse sufficient statistics and component accumulators."""
        self.init_count = np.zeros(num_vals)
        self.trans_count: Optional[Union[lil_matrix, csr_matrix]] = None
        self.size_accumulator = size_acc if size_acc is not None else NullAccumulator()
        self.num_vals = num_vals
        self.init_key = keys[0]
        self.trans_key = keys[1]
        self.low_memory = low_memory

        self._init_rng = False
        self._size_rng: Optional[np.random.RandomState] = None

    def update(
        self, x: T, weight: float, estimate: SparseMarkovAssociationDistribution
    ) -> None:
        """Accumulate statistics from one weighted source-target bag pair."""
        if self.trans_count is None:
            num_vals = self.num_vals
            self.trans_count = lil_matrix((num_vals, num_vals))

        vx = np.asarray([u[0] for u in x[0]], dtype=int)
        cx = np.asarray([u[1] for u in x[0]], dtype=float)
        vy = np.asarray([u[0] for u in x[1]], dtype=int)
        cy = np.asarray([u[1] for u in x[1]], dtype=float)

        temp = estimate.cond_prob_mat[vx[:, None], vy].toarray()

        loc_cprob = temp * cx[:, None]
        w = loc_cprob.sum(axis=0)
        loc_cprob *= (cy / w) * weight

        self.trans_count[vx[:, None], vy] += loc_cprob
        self.init_count[vx] += cx

        self.size_accumulator.update((cx.sum(), cy.sum()), weight, estimate.len_dist)

    def initialize_rng(self, rng: np.random.RandomState) -> None:
        """Initialize independent random streams for component statistics."""
        if not self._init_rng:
            self._size_rng = np.random.RandomState(seed=rng.randint(2**31))
            self._init_rng = True

    def initialize(self, x: T, weight: float, rng: np.random.RandomState) -> None:
        """Initialize statistics from one observation pair."""
        if not self._init_rng:
            self.initialize_rng(rng)
        assert self._size_rng is not None

        if self.trans_count is None:
            num_vals = self.num_vals
            self.trans_count = lil_matrix((num_vals, num_vals))

        vx = np.asarray([u[0] for u in x[0]], dtype=int)
        cx = np.asarray([u[1] for u in x[0]], dtype=float)
        vy = np.asarray([u[0] for u in x[1]], dtype=int)
        cy = np.asarray([u[1] for u in x[1]], dtype=float)

        self.trans_count[vx[:, None], vy] += np.outer(cx / np.sum(cx), cy) * weight
        self.init_count[vx] += cx * weight

        self.size_accumulator.initialize((cx.sum(), cy.sum()), weight, self._size_rng)

    def seq_initialize(
        self,
        x: "SparseMarkovAssociationEncodedDataSequence",
        weights: np.ndarray,
        rng: np.random.RandomState,
    ) -> None:
        """Initialize statistics from an encoded observation batch."""
        if not self._init_rng:
            self.initialize_rng(rng)
        assert self._size_rng is not None

        if self.trans_count is None:
            num_vals = self.num_vals
            self.trans_count = csr_matrix((num_vals, num_vals))
        assert self.trans_count is not None

        nw = self.num_vals

        if x.data[3] is not None:

            (
                _obsidx,
                seqidx,
                pairidx,
                cxvec,
                _cyvec,
                _fsqxvec,
                fvxvec,
                fcxvec,
                fsqyvec,
                fcyvec,
            ) = x.data[3]

            vv = x.data[2]

            p = np.asarray(self.trans_count[vv[:, 0], vv[:, 1]]).flatten()
            pp = p[pairidx] * cxvec
            sval = np.bincount(seqidx, weights=pp)
            np.divide(weights[fsqyvec], sval, out=sval)
            sval *= fcyvec
            pp *= sval[seqidx]
            pp = np.bincount(pairidx, weights=pp)

            umat = csr_matrix((pp, (vv[:, 0], vv[:, 1])), shape=(nw, nw))
            self.trans_count += umat
            self.init_count += np.bincount(fvxvec, weights=fcxvec, minlength=nw)

        else:

            for _i, (entry, weight) in enumerate(zip(x.data[0], weights)):

                vx, cx, vy, cy = entry

                self.trans_count[vx[:, None], vy] += (
                    np.outer(cx / np.sum(cx), cy) * weight
                )
                self.init_count[vx] += cx * weight

        self.size_accumulator.seq_initialize(x.data[1], weights, self._size_rng)

    def seq_update(
        self,
        x: "SparseMarkovAssociationEncodedDataSequence",
        weights: np.ndarray,
        estimate: SparseMarkovAssociationDistribution,
    ) -> None:
        """Accumulate expected sparse alignments for an encoded batch."""
        if self.trans_count is None:
            num_vals = self.num_vals
            self.trans_count = csr_matrix((num_vals, num_vals))
        assert self.trans_count is not None

        nw = self.num_vals

        if x.data[3] is not None:

            (
                _obsidx,
                seqidx,
                pairidx,
                cxvec,
                _cyvec,
                _fsqxvec,
                fvxvec,
                fcxvec,
                fsqyvec,
                fcyvec,
            ) = x.data[3]

            vv = x.data[2]

            p = np.asarray(estimate.cond_prob_mat[vv[:, 0], vv[:, 1]]).flatten()
            pp = p[pairidx] * cxvec
            sval = np.bincount(seqidx, weights=pp)
            np.divide(weights[fsqyvec], sval, out=sval)
            sval *= fcyvec
            pp *= sval[seqidx]
            pp = np.bincount(pairidx, weights=pp)

            umat = csr_matrix((pp, (vv[:, 0], vv[:, 1])), shape=(nw, nw))
            self.trans_count += umat
            self.init_count += np.bincount(fvxvec, weights=fcxvec, minlength=nw)

        else:

            nzv = x.data[2]
            umat = csr_matrix(
                (np.zeros(nzv.shape[0]), (nzv[:, 0], nzv[:, 1])), shape=(nw, nw)
            )

            for _i, (entry, weight) in enumerate(zip(x.data[0], weights)):

                vx, cx, vy, cy = entry

                temp = estimate.cond_prob_mat[vx[:, None], vy].toarray()

                loc_cprob = temp * cx[:, None]
                w = loc_cprob.sum(axis=0)
                loc_cprob *= (cy / w) * weight

                umat[vx[:, None], vy] += loc_cprob
                self.init_count[vx] += cx

            self.trans_count += umat

        self.size_accumulator.seq_update(x.data[1], weights, estimate.len_dist)

    def combine(
        self, suff_stat: Tuple[np.ndarray, Optional[Union[lil_matrix, csr_matrix]], SS1]
    ) -> "SparseMarkovAssociationAccumulator":
        """Combine initial, sparse association, and length statistics."""
        init_count, trans_count, size_acc = suff_stat

        self.size_accumulator.combine(size_acc)
        self.init_count += init_count
        if trans_count is not None:
            if self.trans_count is None:
                self.trans_count = trans_count.copy()
            else:
                self.trans_count += trans_count

        return self

    def value(self) -> Tuple[np.ndarray, Optional[Union[lil_matrix, csr_matrix]], Any]:
        """Return sufficient statistics for sparse association estimation."""
        return self.init_count, self.trans_count, self.size_accumulator.value()

    def from_value(
        self, x: Tuple[np.ndarray, Optional[Union[lil_matrix, csr_matrix]], SS1]
    ) -> "SparseMarkovAssociationAccumulator":
        """Restore sufficient statistics from a tuple."""
        init_count, trans_count, size_acc = x

        self.init_count = init_count
        self.trans_count = trans_count
        self.size_accumulator.from_value(size_acc)

        return self

    def key_merge(self, stats_dict: Dict[str, Any]) -> None:
        """Merge keyed sparse association statistics."""
        if self.init_key is not None:
            if self.init_key in stats_dict:
                stats_dict[self.init_key] += self.init_count
            else:
                stats_dict[self.init_key] = self.init_count

        if self.trans_key is not None:
            if self.trans_key in stats_dict:
                stats_dict[self.trans_key] += self.trans_count
            else:
                stats_dict[self.trans_key] = self.trans_count

        self.size_accumulator.key_merge(stats_dict)

    def key_replace(self, stats_dict: Dict[str, Any]) -> None:
        """Replace keyed sparse association statistics."""
        if self.init_key is not None:
            if self.init_key in stats_dict:
                self.init_count = stats_dict[self.init_key]

        if self.trans_key is not None:
            if self.trans_key in stats_dict:
                self.trans_count = stats_dict[self.trans_key]

        self.size_accumulator.key_replace(stats_dict)

    def acc_to_encoder(self) -> "SparseMarkovAssociationDataEncoder":
        """Return the encoder corresponding to this accumulator."""
        return SparseMarkovAssociationDataEncoder(
            len_encoder=self.size_accumulator.acc_to_encoder(),
            low_memory=self.low_memory,
        )


class SparseMarkovAssociationAccumulatorFactory(StatisticAccumulatorFactory):
    """Create sparse association statistic accumulators."""

    def __init__(
        self,
        num_vals: int,
        len_factory: Optional[StatisticAccumulatorFactory] = NullAccumulatorFactory(),
        low_memory: bool = True,
        keys: Tuple[Optional[str], Optional[str]] = (None, None),
    ) -> None:
        """Initialize factories for sparse association statistics."""
        self.len_factory = (
            len_factory if len_factory is not None else NullAccumulatorFactory()
        )
        self.low_memory = low_memory
        self.keys = keys
        self.num_vals = num_vals

    def make(self) -> "SparseMarkovAssociationAccumulator":
        """Create a fresh sparse association accumulator."""
        return SparseMarkovAssociationAccumulator(
            self.num_vals,
            size_acc=self.len_factory.make(),
            keys=self.keys,
            low_memory=self.low_memory,
        )


class SparseMarkovAssociationEstimator(ParameterEstimator):
    """Estimate sparse initial and conditional association probabilities.

    Attributes:
        num_vals (int): Number of values in S1.
        alpha (float): Regularization parameter (should be between 0 and 1).
        len_estimator (ParameterEstimator): ParameterEstimator object for the length of
            observations.
        suff_stat (Optional[Any]): Kept for consistency with estimate function.
        pseudo_count (Optional[float]): Regularize sufficient statistics.
        low_memory (bool): If True, use low_memory options.
        keys (Tuple[Optional[str], Optional[str]]): Keys for initial distribution and
            state transition stats.

    """

    def __init__(
        self,
        num_vals: int,
        alpha: float = 0.0,
        len_estimator: Optional[ParameterEstimator] = NullEstimator(),
        suff_stat: Optional[Any] = None,
        pseudo_count: Optional[float] = None,
        low_memory: bool = True,
        keys: Tuple[Optional[str], Optional[str]] = (None, None),
    ) -> None:
        """Initialize sparse association estimation parameters.

        Args:
            num_vals (int): Number of values in S1.
            alpha (float): Regularization parameter (should be between 0 and 1).
            len_estimator (Optional[ParameterEstimator]): ParameterEstimator object for
                the length of observations.
            suff_stat (Optional[Any]): Kept for consistency with estimate function.
            pseudo_count (Optional[float]): Regularize sufficient statistics.
            low_memory (bool): If True, use low_memory options.
            keys (Tuple[Optional[str], Optional[str]]): Keys for initial distribution
                and state transition stats.

        """
        self.keys = keys
        self.len_estimator = (
            len_estimator if len_estimator is not None else NullEstimator()
        )
        self.pseudo_count = pseudo_count
        self.suff_stat = suff_stat
        self.num_vals = num_vals
        self.alpha = alpha
        self.low_memory = low_memory

    def accumulator_factory(self) -> "SparseMarkovAssociationAccumulatorFactory":
        """Return a factory for sparse association sufficient statistics."""
        return SparseMarkovAssociationAccumulatorFactory(
            self.num_vals,
            self.len_estimator.accumulator_factory(),
            self.low_memory,
            self.keys,
        )

    def estimate(
        self,
        nobs: Optional[float],
        suff_stat: Tuple[np.ndarray, Optional[Union[lil_matrix, csr_matrix]], SS1],
    ) -> "SparseMarkovAssociationDistribution":
        """Normalize accumulated sparse counts into a distribution."""
        init_count, trans_count, size_stats = suff_stat
        len_dist = self.len_estimator.estimate(nobs, size_stats)

        assert trans_count is not None
        trans_count = trans_count.tocsr()
        row_sum = trans_count.sum(axis=1)
        row_sum = csr_matrix(row_sum)
        row_sum.eliminate_zeros()
        row_sum.data = 1.0 / row_sum.data

        init_prob = init_count / np.sum(init_count)
        trans_prob = trans_count.multiply(row_sum)

        return SparseMarkovAssociationDistribution(
            init_prob, trans_prob, self.alpha, len_dist, self.low_memory
        )


class SparseMarkovAssociationDataEncoder(DataSequenceEncoder):
    """Encode weighted source-target bags for sparse association inference."""

    def __init__(self, len_encoder: DataSequenceEncoder, low_memory: bool) -> None:
        """Initialize bag-length encoding and memory mode."""
        self.len_encoder = len_encoder
        self.low_memory = low_memory

    def __eq__(self, other: object) -> bool:
        """Return whether ``other`` uses the same memory mode."""
        if isinstance(other, SparseMarkovAssociationDataEncoder):
            return (
                other.len_encoder == self.len_encoder
                and self.low_memory == other.low_memory
            )
        return False

    def __str__(self) -> str:
        """Return an evaluable encoder representation."""
        return (
            "SparseMarkovAssociationDataEncoder(len_encoder="
            + str(self.len_encoder)
            + ",low_memory="
            + str(self.low_memory)
            + ")"
        )

    def seq_encode(
        self, x: Sequence[Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]]
    ) -> "SparseMarkovAssociationEncodedDataSequence":
        """Encode a batch of weighted source-target bag pairs."""
        if self.low_memory:

            rv: E0 = []
            nn: List[Tuple[float, float]] = []
            vset: set[Tuple[int, int]] = set()

            for k, xx in enumerate(x):

                vx = np.asarray([u[0] for u in xx[0]], dtype=int)
                cx = np.asarray([u[1] for u in xx[0]], dtype=float)
                vy = np.asarray([u[0] for u in xx[1]], dtype=int)
                cy = np.asarray([u[1] for u in xx[1]], dtype=float)
                nx = np.sum(cx)

                vset.update(
                    (int(vvx), int(vvy)) for vvx, vvy in itertools.product(vx, vy)
                )
                rv.append((vx, cx, vy, cy))
                nn.append((cx.sum(), cy.sum()))

            nn_enc = self.len_encoder.seq_encode(nn)

            vv = np.zeros((len(vset), 2), dtype=np.int32)
            for i, vvv in enumerate(vset):
                vv[i, :] = vvv[:]

            qq: Optional[E1] = None

        else:
            rv = []
            nn = []
            vmap: Dict[Tuple[int, int], int] = {}

            obsidx: List[int] = []
            pairidx: List[int] = []
            seqidx: List[int] = []
            cxvec: List[float] = []
            cyvec: List[float] = []

            fcyvec: List[float] = []
            fcxvec: List[float] = []
            fvxvec: List[int] = []
            fsqxvec: List[int] = []
            fsqyvec: List[int] = []

            ridx = -1
            for k, xx in enumerate(x):

                vx = np.asarray([u[0] for u in xx[0]], dtype=int)
                cx = np.asarray([u[1] for u in xx[0]], dtype=float)
                vy = np.asarray([u[0] for u in xx[1]], dtype=int)
                cy = np.asarray([u[1] for u in xx[1]], dtype=float)
                nx = np.sum(cx)

                fcyvec.extend(cy)
                fcxvec.extend(cx)
                fvxvec.extend(vx)
                fsqxvec.extend([k] * len(vx))
                fsqyvec.extend([k] * len(vy))

                for i, vvy in enumerate(vy):
                    ridx += 1
                    for j, vvx in enumerate(vx):

                        vv_key = (int(vvx), int(vvy))
                        if vv_key not in vmap:
                            vmap[vv_key] = len(vmap)
                        widx = vmap[vv_key]
                        obsidx.append(k)
                        seqidx.append(ridx)
                        pairidx.append(widx)
                        cxvec.append(cx[j] / nx)
                        cyvec.append(cy[i])

                rv.append((vx, cx, vy, cy))
                nn.append((cx.sum(), cy.sum()))

            nn_enc = self.len_encoder.seq_encode(nn)

            vv = np.zeros((len(vmap), 2), dtype=np.int32)
            for vvv, i in vmap.items():
                vv[i, :] = vvv[:]

            obsidx_arr = np.asarray(obsidx, dtype=np.int32)
            seqidx_arr = np.asarray(seqidx, dtype=np.int32)
            cxvec_arr = np.asarray(cxvec, dtype=np.float64)
            cyvec_arr = np.asarray(cyvec, dtype=np.float64)
            pairidx_arr = np.asarray(pairidx, dtype=np.int32)

            fcxvec_arr = np.asarray(fcxvec, dtype=np.float64)
            fcyvec_arr = np.asarray(fcyvec, dtype=np.float64)
            fvxvec_arr = np.asarray(fvxvec, dtype=np.int32)
            fsqxvec_arr = np.asarray(fsqxvec, dtype=np.int32)
            fsqyvec_arr = np.asarray(fsqyvec, dtype=np.int32)

            qq = (
                obsidx_arr,
                seqidx_arr,
                pairidx_arr,
                cxvec_arr,
                cyvec_arr,
                fsqxvec_arr,
                fvxvec_arr,
                fcxvec_arr,
                fsqyvec_arr,
                fcyvec_arr,
            )

        return SparseMarkovAssociationEncodedDataSequence(data=(rv, nn_enc, vv, qq))


class SparseMarkovAssociationEncodedDataSequence(EncodedDataSequence):
    """Hold sparse association batch indices, weights, and length encodings."""

    def __init__(self, data: Tuple[E0, EncodedDataSequence, np.ndarray, Optional[E1]]):
        """Initialize encoded sparse association data."""
        super().__init__(data=data)

    def __repr__(self) -> str:
        """Return a representation containing encoded sparse association data."""
        return f"SparseMarkovAssociationEncodedDataSequence(data={self.data})"
