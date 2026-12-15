"""Fisher score contract for every dmx.stats family in the humap-fisher plan.

Each :class:`~tests.fisher_contract.FisherCase` names the GitHub issue that
implements its family. Unimplemented families are skipped with that issue, so
this file tracks progress through roadmap phases B (leaves), C (observed
combinators), and D (latent-variable components). Implementations make their
cases pass without editing the shared checks in ``tests/fisher_contract.py``.

Per-family hand-computed value tests live with each family's implementation,
not here.
"""

from typing import Any

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from dmx.stats import (
    BernoulliSetDistribution,
    BinomialDistribution,
    CategoricalDistribution,
    CompositeDistribution,
    ConditionalDistribution,
    DiagonalGaussianDistribution,
    DiagonalGaussianMixtureDistribution,
    DiracMixtureDistribution,
    DirichletDistribution,
    ExponentialDistribution,
    GammaDistribution,
    GaussianDistribution,
    GaussianMixtureDistribution,
    GeometricDistribution,
    HeterogeneousMixtureDistribution,
    HiddenAssociationDistribution,
    HiddenMarkovModelDistribution,
    HierarchicalMixtureDistribution,
    ICLTreeDistribution,
    IgnoredDistribution,
    IntegerBernoulliEditDistribution,
    IntegerBernoulliSetDistribution,
    IntegerCategoricalDistribution,
    IntegerHiddenAssociationDistribution,
    IntegerHiddenMarkovModelDistribution,
    IntegerMarkovChainDistribution,
    IntegerMultinomialDistribution,
    IntegerPLSIDistribution,
    IntegerStepBernoulliEditDistribution,
    JointMixtureDistribution,
    LDADistribution,
    LogGaussianDistribution,
    LookbackHiddenMarkovDistribution,
    MarkovChainDistribution,
    MixtureDistribution,
    MultinomialDistribution,
    MultivariateGaussianDistribution,
    OptionalDistribution,
    PoissonDistribution,
    SemiSupervisedMixtureDistribution,
    SequenceDistribution,
    SparseMarkovAssociationDistribution,
    SpearmanRankingDistribution,
    SpikeAndSlabDistribution,
    VonMisesFisherDistribution,
)
from dmx.stats.tree_hmm import TreeHiddenMarkovModelDistribution
from dmx.utils.fisher import FisherScoreOptions
from dmx.utils.optsutil import count_by_value
from tests.fisher_contract import (
    FisherCase,
    case_seed,
    run_fisher_contract,
    sample_encoded,
)

# GitHub issues (llnl/dmx-learn) implementing each group of families.
CONTINUOUS = 279
COUNT = 280
CATEGORICAL = 281
MULTIVARIATE = 282
COMBINATORS = 283
VARIABLE_LENGTH = 284
NESTED_MIXTURES = 285
HMM = 286
REMAINING_OBSERVED = 314
LATENT_REMAINING = 315

LOCATION_ONLY = FisherScoreOptions(location_only=True)
MARGINAL = FisherScoreOptions(sequence_scaling="marginal")
# Forces the sparse categorical and set forms on small supports.
SPARSE_CATEGORIES = FisherScoreOptions(dense_category_limit=2)

ABC = {"a": 0.5, "b": 0.3, "c": 0.2}


# A 5-dimensional mean and a well-conditioned covariance with correlations.
_MVN_5D = (
    [0.0, 1.0, -1.0, 2.0, 0.5],
    (0.5 * np.eye(5) + 0.5 * np.full((5, 5), 0.3) + np.diag([0.5, 1.0, 1.5, 2.0, 2.5]))
    .round(6)
    .tolist(),
)


def _tree_hmm(use_numba: bool) -> TreeHiddenMarkovModelDistribution:
    """Return a two-state tree HMM with Gaussian emissions."""
    return TreeHiddenMarkovModelDistribution(
        [GaussianDistribution(0.0, 1.0), GaussianDistribution(4.0, 1.0)],
        [0.5, 0.5],
        [[0.8, 0.2], [0.3, 0.7]],
        len_dist=IntegerCategoricalDistribution(1, [0.6, 0.4]),
        terminal_level=3,
        use_numba=use_numba,
    )


def _lookback_hmm() -> LookbackHiddenMarkovDistribution:
    """Return a two-state, lag-1 look-back HMM over three integer values.

    Windows are scored by integer Markov chains, which need an initial and a
    length distribution to be sampled; the window length is always 2, so
    those blocks carry no information.
    """

    def window(cond: Any) -> IntegerMarkovChainDistribution:
        return IntegerMarkovChainDistribution(
            3,
            cond,
            lag=1,
            init_dist=CompositeDistribution(
                (IntegerCategoricalDistribution(0, [0.4, 0.3, 0.3]),)
            ),
            len_dist=IntegerCategoricalDistribution(1, [0.5, 0.5]),
        )

    return LookbackHiddenMarkovDistribution(
        [
            window([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]]),
            window([[0.1, 0.1, 0.8], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1]]),
        ],
        np.asarray([0.5, 0.5]),
        [[0.8, 0.2], [0.3, 0.7]],
        lag=1,
        init_dist=[
            CompositeDistribution((IntegerCategoricalDistribution(0, p),))
            for p in ([0.6, 0.3, 0.1], [0.1, 0.3, 0.6])
        ],
        len_dist=IntegerCategoricalDistribution(10, [0.3, 0.4, 0.3]),
    )


def _icl_tree() -> ICLTreeDistribution:
    """Return a three-feature Chow-Liu tree rooted at feature 0."""
    return ICLTreeDistribution(
        [(0, None), (1, 0), (2, 0)],
        [
            np.log([0.5, 0.3, 0.2]),
            np.log([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5]]),
            np.log([[0.6, 0.4], [0.3, 0.7], [0.1, 0.9]]),
        ],
    )


def _hidden_association() -> HiddenAssociationDistribution:
    """Return a hidden association over three string tokens."""
    cond = ConditionalDistribution(
        {
            "a": CategoricalDistribution({"a": 0.7, "b": 0.2, "c": 0.1}),
            "b": CategoricalDistribution({"a": 0.1, "b": 0.2, "c": 0.7}),
            "c": CategoricalDistribution({"a": 0.3, "b": 0.4, "c": 0.3}),
        }
    )
    given = MultinomialDistribution(
        CategoricalDistribution({"a": 0.3, "b": 0.3, "c": 0.4}),
        len_dist=CategoricalDistribution({3: 0.5, 4: 0.5}),
    )
    return HiddenAssociationDistribution(
        cond, given, BinomialDistribution(p=0.4, n=8, min_val=3)
    )


def _int_hidden_association(use_numba: bool) -> IntegerHiddenAssociationDistribution:
    """Return a two-state integer hidden association with a uniform background."""
    return IntegerHiddenAssociationDistribution(
        np.array([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7]]),
        np.array([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5], [0.1, 0.9]]),
        alpha=0.2,
        prev_dist=MultinomialDistribution(
            IntegerCategoricalDistribution(0, [0.3, 0.3, 0.2, 0.2]),
            len_dist=IntegerCategoricalDistribution(2, [0.5, 0.5]),
        ),
        len_dist=IntegerCategoricalDistribution(3, [0.3, 0.4, 0.3]),
        use_numba=use_numba,
    )


def _sparse_association(low_memory: bool) -> SparseMarkovAssociationDistribution:
    """Return a four-token sparse association with a uniform background."""
    cond = csr_matrix(
        np.array(
            [
                [0.5, 0.5, 0.0, 0.0],
                [0.0, 0.3, 0.7, 0.0],
                [0.2, 0.0, 0.3, 0.5],
                [0.4, 0.0, 0.0, 0.6],
            ]
        )
    )
    lengths = CompositeDistribution(
        (
            IntegerCategoricalDistribution(2, [0.4, 0.3, 0.3]),
            IntegerCategoricalDistribution(3, [0.3, 0.4, 0.3]),
        )
    )
    return SparseMarkovAssociationDistribution(
        [0.25] * 4, cond, alpha=0.1, len_dist=lengths, low_memory=low_memory
    )


def _count_tokens(document: Any) -> Any:
    """Return a sampled token list as counted ``(token, count)`` pairs."""
    return [(token, float(count)) for token, count in count_by_value(document).items()]


def _lda() -> LDADistribution:
    """Return a two-topic LDA over three tokens."""
    return LDADistribution(
        [
            CategoricalDistribution({"a": 0.7, "b": 0.2, "c": 0.1}),
            CategoricalDistribution({"a": 0.1, "b": 0.2, "c": 0.7}),
        ],
        [1.0, 2.0],
        len_dist=IntegerCategoricalDistribution(3, [0.3, 0.4, 0.3]),
    )


def _plsi() -> IntegerPLSIDistribution:
    """Return a two-topic PLSI over three tokens and two documents."""
    return IntegerPLSIDistribution(
        np.array([[0.6, 0.1], [0.3, 0.2], [0.1, 0.7]]),
        np.array([[0.8, 0.2], [0.3, 0.7]]),
        [0.5, 0.5],
        len_dist=IntegerCategoricalDistribution(3, [0.3, 0.4, 0.3]),
    )


def _lengths() -> IntegerCategoricalDistribution:
    """Return a length distribution on 1..3, so no sequence is empty."""
    return IntegerCategoricalDistribution(1, [0.3, 0.4, 0.3])


def _markov_chain(len_dist: Any) -> MarkovChainDistribution:
    """Return a well-mixed 3-state chain, so every transition is frequent."""
    return MarkovChainDistribution(
        dict(ABC),
        {
            "a": {"a": 0.3, "b": 0.4, "c": 0.3},
            "b": {"a": 0.4, "b": 0.2, "c": 0.4},
            "c": {"a": 0.35, "b": 0.35, "c": 0.3},
        },
        len_dist=len_dist,
    )


def _long_chain() -> MarkovChainDistribution:
    """Return the 3-state chain with lengths 40..42."""
    return _markov_chain(IntegerCategoricalDistribution(40, [0.3, 0.4, 0.3]))


# P(present | absent), P(present | present) for four integers.
_EDIT_PMAT = np.log([[0.2, 0.7], [0.5, 0.4], [0.3, 0.6], [0.4, 0.5]])


def _edit_set() -> IntegerBernoulliEditDistribution:
    """Return an edit distribution whose initial set is Bernoulli."""
    return IntegerBernoulliEditDistribution(
        _EDIT_PMAT,
        init_dist=IntegerBernoulliSetDistribution(np.log([0.4, 0.5, 0.6, 0.5])),
    )


def _int_chain(lag: int = 1) -> IntegerMarkovChainDistribution:
    """Return a well-mixed 3-state integer chain of the given lag.

    The length distribution sees ``n - lag + 1``, so for ``lag = 2`` the
    support starts one below the sampled lengths.
    """
    rng = np.random.RandomState(7)
    cond = rng.dirichlet([4.0, 4.0, 4.0], size=3**lag)
    init = CompositeDistribution(
        tuple(IntegerCategoricalDistribution(0, [0.3, 0.4, 0.3]) for _ in range(lag))
    )
    return IntegerMarkovChainDistribution(
        3,
        cond,
        lag=lag,
        init_dist=init,
        len_dist=IntegerCategoricalDistribution(39, [0.2, 0.3, 0.3, 0.2]),
    )


STATS_CASES = [
    # Phase B: continuous scalar leaves.
    FisherCase("gaussian", lambda: GaussianDistribution(1.0, 4.0), CONTINUOUS),
    FisherCase(
        "gaussian_small_variance",
        lambda: GaussianDistribution(-3.0, 1.0e-4),
        CONTINUOUS,
    ),
    FisherCase("log_gaussian", lambda: LogGaussianDistribution(0.5, 0.25), CONTINUOUS),
    FisherCase("exponential", lambda: ExponentialDistribution(2.0), CONTINUOUS),
    FisherCase(
        "exponential_small_mean", lambda: ExponentialDistribution(0.05), CONTINUOUS
    ),
    FisherCase("gamma_small_shape", lambda: GammaDistribution(0.7, 2.0), CONTINUOUS),
    FisherCase("gamma_large_shape", lambda: GammaDistribution(20.0, 0.5), CONTINUOUS),
    FisherCase("gamma_unit_shape", lambda: GammaDistribution(1.0, 3.0), CONTINUOUS),
    # Large enough to use the series for trigamma(k) - 1/k.
    FisherCase(
        "gamma_huge_shape", lambda: GammaDistribution(1.0e4, 1.0e-2), CONTINUOUS
    ),
    # Phase B: count leaves.
    FisherCase("poisson", lambda: PoissonDistribution(3.5), COUNT),
    FisherCase("poisson_small_rate", lambda: PoissonDistribution(0.8), COUNT),
    # Near-degenerate: about 50 nonzero counts in 1000 draws.
    FisherCase("poisson_tiny_rate", lambda: PoissonDistribution(0.05), COUNT),
    FisherCase("geometric", lambda: GeometricDistribution(0.3), COUNT),
    FisherCase("geometric_near_one", lambda: GeometricDistribution(0.95), COUNT),
    FisherCase(
        "binomial_shifted", lambda: BinomialDistribution(0.3, 10, min_val=2), COUNT
    ),
    FisherCase("binomial_rare", lambda: BinomialDistribution(0.02, 20), COUNT),
    # Phase B: categorical leaves. A one-hot score has one linear constraint.
    FisherCase(
        "categorical",
        lambda: CategoricalDistribution(dict(ABC)),
        CATEGORICAL,
        rank_deficit=1,
    ),
    FisherCase(
        "categorical_sparse",
        lambda: CategoricalDistribution({"a": 0.3, "b": 0.3, "c": 0.2, "d": 0.2}),
        CATEGORICAL,
        options=SPARSE_CATEGORIES,
        rank_deficit=1,
        centered=False,
    ),
    FisherCase(
        "integer_categorical",
        lambda: IntegerCategoricalDistribution(3, [0.2, 0.5, 0.3]),
        CATEGORICAL,
        rank_deficit=1,
    ),
    FisherCase(
        "integer_categorical_sparse",
        lambda: IntegerCategoricalDistribution(3, [0.2, 0.5, 0.3]),
        CATEGORICAL,
        options=SPARSE_CATEGORIES,
        rank_deficit=1,
        centered=False,
    ),
    # Phase B: multivariate leaves.
    FisherCase(
        "mvn",
        lambda: MultivariateGaussianDistribution([0.0, 1.0], [[2.0, 0.5], [0.5, 1.0]]),
        MULTIVARIATE,
    ),
    FisherCase(
        "mvn_location_only",
        lambda: MultivariateGaussianDistribution([0.0, 1.0], [[2.0, 0.5], [0.5, 1.0]]),
        MULTIVARIATE,
        options=LOCATION_ONLY,
    ),
    FisherCase(
        "diagonal_gaussian",
        lambda: DiagonalGaussianDistribution([0.0, 1.0, -1.0], [1.0, 2.0, 0.5]),
        MULTIVARIATE,
    ),
    FisherCase(
        "diagonal_gaussian_location_only",
        lambda: DiagonalGaussianDistribution([0.0, 1.0, -1.0], [1.0, 2.0, 0.5]),
        MULTIVARIATE,
        options=LOCATION_ONLY,
    ),
    FisherCase(
        "dirichlet", lambda: DirichletDistribution([2.0, 3.0, 5.0]), MULTIVARIATE
    ),
    # Dimensions 1 and 5 for each multivariate family.
    FisherCase(
        "mvn_1d",
        lambda: MultivariateGaussianDistribution([2.0], [[0.5]]),
        MULTIVARIATE,
    ),
    FisherCase(
        "mvn_5d", lambda: MultivariateGaussianDistribution(*_MVN_5D), MULTIVARIATE
    ),
    FisherCase(
        "mvn_5d_location_only",
        lambda: MultivariateGaussianDistribution(*_MVN_5D),
        MULTIVARIATE,
        options=LOCATION_ONLY,
    ),
    FisherCase(
        "diagonal_gaussian_1d",
        lambda: DiagonalGaussianDistribution([-1.0], [3.0]),
        MULTIVARIATE,
    ),
    FisherCase(
        "diagonal_gaussian_5d",
        lambda: DiagonalGaussianDistribution(
            [0.0, 1.0, 2.0, 3.0, 4.0], [0.5, 1.0, 2.0, 4.0, 8.0]
        ),
        MULTIVARIATE,
    ),
    FisherCase("dirichlet_2d", lambda: DirichletDistribution([1.5, 4.0]), MULTIVARIATE),
    FisherCase(
        "dirichlet_5d",
        lambda: DirichletDistribution([1.0, 2.0, 3.0, 4.0, 5.0]),
        MULTIVARIATE,
    ),
    # Phase C: observed combinators.
    FisherCase(
        "optional",
        lambda: OptionalDistribution(GaussianDistribution(0.0, 1.0), p=0.25),
        COMBINATORS,
    ),
    FisherCase(
        "ignored",
        lambda: IgnoredDistribution(GaussianDistribution(0.0, 1.0)),
        COMBINATORS,
    ),
    FisherCase(
        "composite_mixed",
        lambda: CompositeDistribution(
            (
                GaussianDistribution(0.0, 1.0, name="height"),
                CategoricalDistribution(dict(ABC), name="color"),
                OptionalDistribution(PoissonDistribution(2.0), p=0.25, name="visits"),
                IgnoredDistribution(GaussianDistribution(0.0, 1.0)),
            )
        ),
        COMBINATORS,
        rank_deficit=1,
    ),
    FisherCase(
        "composite_nested",
        lambda: CompositeDistribution(
            (
                ExponentialDistribution(1.5, name="wait"),
                CompositeDistribution(
                    (
                        PoissonDistribution(3.0, name="count"),
                        IntegerCategoricalDistribution(
                            0, [0.3, 0.3, 0.4], name="level"
                        ),
                    ),
                    name="inner",
                ),
            )
        ),
        COMBINATORS,
        rank_deficit=1,
    ),
    FisherCase(
        "composite_sparse_field",
        lambda: CompositeDistribution(
            (
                GaussianDistribution(0.0, 2.0, name="x"),
                CategoricalDistribution(dict(ABC), name="color"),
            )
        ),
        COMBINATORS,
        options=SPARSE_CATEGORIES,
        rank_deficit=1,
        centered=False,
    ),
    FisherCase(
        "optional_unmodeled_missing",
        lambda: OptionalDistribution(PoissonDistribution(2.5)),
        COMBINATORS,
    ),
    # Phase C: variable-length observed data.
    FisherCase(
        "sequence_conditional",
        lambda: SequenceDistribution(
            GaussianDistribution(0.0, 1.0), len_dist=_lengths()
        ),
        VARIABLE_LENGTH,
        rank_deficit=1,
    ),
    FisherCase(
        "sequence_marginal",
        lambda: SequenceDistribution(
            GaussianDistribution(0.0, 1.0), len_dist=_lengths()
        ),
        VARIABLE_LENGTH,
        options=MARGINAL,
        rank_deficit=1,
    ),
    # Poisson lengths include empty sequences: under conditional scaling their
    # zero element block makes that block's covariance (1 - P(n = 0)) I, here
    # within tolerance; marginal scaling is exactly whitened.
    FisherCase(
        "sequence_poisson_conditional",
        lambda: SequenceDistribution(
            PoissonDistribution(1.5), len_dist=PoissonDistribution(4.0)
        ),
        VARIABLE_LENGTH,
    ),
    FisherCase(
        "sequence_poisson_marginal",
        lambda: SequenceDistribution(
            PoissonDistribution(1.5), len_dist=PoissonDistribution(4.0)
        ),
        VARIABLE_LENGTH,
        options=MARGINAL,
    ),
    FisherCase(
        "integer_multinomial_marginal",
        lambda: IntegerMultinomialDistribution(
            0, [0.2, 0.3, 0.5], len_dist=IntegerCategoricalDistribution(2, [0.5, 0.5])
        ),
        VARIABLE_LENGTH,
        options=MARGINAL,
        rank_deficit=2,
    ),
    FisherCase(
        "integer_multinomial",
        lambda: IntegerMultinomialDistribution(
            0, [0.2, 0.3, 0.5], len_dist=IntegerCategoricalDistribution(2, [0.5, 0.5])
        ),
        VARIABLE_LENGTH,
        rank_deficit=2,
    ),
    FisherCase(
        "multinomial",
        lambda: MultinomialDistribution(
            CategoricalDistribution(dict(ABC)),
            len_dist=IntegerCategoricalDistribution(2, [0.5, 0.5]),
        ),
        VARIABLE_LENGTH,
        rank_deficit=2,
    ),
    FisherCase(
        "bernoulli_set",
        lambda: BernoulliSetDistribution({"a": 0.3, "b": 0.6, "c": 0.15}),
        VARIABLE_LENGTH,
    ),
    FisherCase(
        "bernoulli_set_sparse",
        lambda: BernoulliSetDistribution({"a": 0.3, "b": 0.6, "c": 0.15}),
        VARIABLE_LENGTH,
        options=SPARSE_CATEGORIES,
        centered=False,
    ),
    FisherCase(
        "integer_bernoulli_set",
        lambda: IntegerBernoulliSetDistribution(np.log([0.3, 0.6, 0.15, 0.5])),
        REMAINING_OBSERVED,
    ),
    FisherCase(
        "integer_bernoulli_set_sparse",
        lambda: IntegerBernoulliSetDistribution(np.log([0.3, 0.6, 0.15, 0.5])),
        REMAINING_OBSERVED,
        options=SPARSE_CATEGORIES,
        centered=False,
    ),
    FisherCase(
        "integer_bernoulli_edit",
        _edit_set,
        REMAINING_OBSERVED,
    ),
    FisherCase(
        "integer_bernoulli_edit_sparse",
        _edit_set,
        REMAINING_OBSERVED,
        options=SPARSE_CATEGORIES,
        centered=False,
    ),
    FisherCase(
        "integer_step_bernoulli_edit",
        lambda: IntegerStepBernoulliEditDistribution(
            _EDIT_PMAT,
            init_dist=IntegerBernoulliSetDistribution(np.log([0.4, 0.5, 0.6, 0.5])),
        ),
        REMAINING_OBSERVED,
    ),
    FisherCase(
        "vmf_circle",
        lambda: VonMisesFisherDistribution([1.0, 0.0], 2.0),
        REMAINING_OBSERVED,
    ),
    FisherCase(
        "vmf_sphere",
        lambda: VonMisesFisherDistribution(np.array([1.0, 2.0, -2.0]) / 3.0, 5.0),
        REMAINING_OBSERVED,
    ),
    FisherCase(
        "vmf_high_dim_concentrated",
        lambda: VonMisesFisherDistribution(np.eye(6)[2], 60.0),
        REMAINING_OBSERVED,
    ),
    FisherCase(
        "vmf_nearly_uniform",
        lambda: VonMisesFisherDistribution(np.eye(4)[0], 0.01),
        REMAINING_OBSERVED,
    ),
    FisherCase(
        "spike_and_slab",
        lambda: SpikeAndSlabDistribution(2, 6, 0.3),
        REMAINING_OBSERVED,
    ),
    FisherCase(
        "spearman_ranking",
        lambda: SpearmanRankingDistribution([0.0, 1.0, 2.0, 3.0], rho=0.3),
        REMAINING_OBSERVED,
        # Ranks have a fixed sum, so the covariance is a projector.
        rank_deficit=1,
    ),
    FisherCase(
        "dirac_mixture",
        lambda: DiracMixtureDistribution(PoissonDistribution(4.0), 0.6, v=0),
        REMAINING_OBSERVED,
        rank_deficit=1,
    ),
    FisherCase(
        "dirac_mixture_categorical_lengths",
        lambda: DiracMixtureDistribution(
            IntegerCategoricalDistribution(1, [0.3, 0.4, 0.3]), 0.5, v=0
        ),
        REMAINING_OBSERVED,
        # The categorical length block is over-complete by one.
        rank_deficit=2,
    ),
    # Long chains: the conditional scaling is only approximately whitened.
    FisherCase(
        "integer_markov_chain",
        _int_chain,
        REMAINING_OBSERVED,
        # Initial 1, three transition rows, and the categorical length.
        rank_deficit=1 + 3 + 1,
    ),
    # Markov chains: one categorical block for the initial state, one per
    # transition row, and one for categorical lengths. Conditional scaling is
    # whitened only approximately (the visit count depends on the transitions
    # it counts); the bias shrinks with length, so these chains are long.
    FisherCase(
        "markov_chain_conditional",
        _long_chain,
        VARIABLE_LENGTH,
        rank_deficit=5,
    ),
    FisherCase(
        "markov_chain_sparse",
        _long_chain,
        VARIABLE_LENGTH,
        options=SPARSE_CATEGORIES,
        rank_deficit=5,
        centered=False,
    ),
    # Marginal scaling is exactly whitened, so short chains suffice.
    FisherCase(
        "markov_chain_marginal",
        lambda: _markov_chain(IntegerCategoricalDistribution(10, [0.3, 0.4, 0.3])),
        VARIABLE_LENGTH,
        options=MARGINAL,
        rank_deficit=5,
    ),
    FisherCase(
        "markov_chain_poisson_marginal",
        lambda: _markov_chain(PoissonDistribution(8.0)),
        VARIABLE_LENGTH,
        options=MARGINAL,
        rank_deficit=4,
    ),
    # Phase D: latent-variable components. Nested mixtures are whitened with
    # draws from the model (a different seed from the contract's sample), so
    # the moment check is a real test; the weight block's sum-to-one
    # constraint leaves one null direction.
    FisherCase(
        "nested_mixture",
        lambda: MixtureDistribution(
            [GaussianDistribution(0.0, 1.0), GaussianDistribution(3.0, 1.0)],
            [0.4, 0.6],
        ),
        NESTED_MIXTURES,
        rank_deficit=1,
    ),
    FisherCase(
        "heterogeneous_mixture",
        lambda: HeterogeneousMixtureDistribution(
            [GaussianDistribution(0.0, 1.0), GaussianDistribution(4.0, 2.0)],
            [0.5, 0.5],
        ),
        NESTED_MIXTURES,
        rank_deficit=1,
    ),
    FisherCase(
        "nested_mixture_of_composites",
        lambda: MixtureDistribution(
            [
                CompositeDistribution(
                    (GaussianDistribution(-1.0, 1.0), PoissonDistribution(1.0))
                ),
                CompositeDistribution(
                    (GaussianDistribution(2.0, 0.5), PoissonDistribution(4.0))
                ),
            ],
            [0.5, 0.5],
        ),
        NESTED_MIXTURES,
        rank_deficit=1,
    ),
    FisherCase(
        "gaussian_mixture",
        lambda: GaussianMixtureDistribution([0.0, 3.0], [1.0, 2.0], [0.4, 0.6]),
        LATENT_REMAINING,
        rank_deficit=1,
    ),
    FisherCase(
        "gaussian_mixture_tied",
        lambda: GaussianMixtureDistribution([-1.0, 2.0, 5.0], 1.5, [0.3, 0.3, 0.4]),
        LATENT_REMAINING,
        rank_deficit=1,
    ),
    FisherCase(
        "diagonal_gaussian_mixture",
        lambda: DiagonalGaussianMixtureDistribution(
            [[0.0, 0.0], [3.0, 2.0]], [[1.0, 2.0], [1.5, 0.5]], [0.5, 0.5]
        ),
        LATENT_REMAINING,
        rank_deficit=1,
    ),
    FisherCase(
        "joint_mixture",
        lambda: JointMixtureDistribution(
            [GaussianDistribution(0.0, 1.0), GaussianDistribution(3.0, 1.0)],
            [PoissonDistribution(1.0), PoissonDistribution(6.0)],
            [0.4, 0.6],
            [0.5, 0.5],
            [[0.7, 0.3], [0.2, 0.8]],
            [[0.7, 0.3], [0.2, 0.8]],
        ),
        LATENT_REMAINING,
        # The joint block sums to one.
        rank_deficit=1,
    ),
    FisherCase(
        "hierarchical_mixture",
        lambda: HierarchicalMixtureDistribution(
            [
                GaussianDistribution(0.0, 1.0),
                GaussianDistribution(4.0, 1.0),
                GaussianDistribution(8.0, 1.0),
            ],
            [0.5, 0.5],
            [[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]],
            len_dist=_lengths(),
        ),
        LATENT_REMAINING,
        # Outer weights 1, one per topic-weight row 2, categorical length 1.
        rank_deficit=4,
    ),
    FisherCase(
        "tree_hmm",
        lambda: _tree_hmm(False),
        LATENT_REMAINING,
        # Root block 1 and one per transition row.
        rank_deficit=3,
    ),
    FisherCase(
        "tree_hmm_numba_encoding",
        lambda: _tree_hmm(True),
        LATENT_REMAINING,
        rank_deficit=3,
    ),
    FisherCase(
        "lookback_hmm",
        _lookback_hmm,
        LATENT_REMAINING,
        # Window scores of an integer Markov chain include its own initial
        # and length blocks, which are not conditional scores inside a
        # look-back HMM, so the moments do not vanish.
        check_moments=False,
    ),
    # Observed tree: the score is exact, so no empirical whitening is involved.
    # One null direction per (feature, parent value): 1 + 3 + 3.
    FisherCase("icl_tree", _icl_tree, LATENT_REMAINING, rank_deficit=7),
    FisherCase(
        "hidden_association",
        _hidden_association,
        LATENT_REMAINING,
        rank_deficit=5,
    ),
    FisherCase(
        "integer_hidden_association",
        lambda: _int_hidden_association(False),
        LATENT_REMAINING,
        rank_deficit=12,
    ),
    FisherCase(
        "integer_hidden_association_numba",
        lambda: _int_hidden_association(True),
        LATENT_REMAINING,
        rank_deficit=12,
    ),
    FisherCase(
        "sparse_markov_association",
        lambda: _sparse_association(False),
        LATENT_REMAINING,
        # One per source row (4) and one per categorical length (2).
        rank_deficit=6,
    ),
    FisherCase(
        "sparse_markov_association_low_memory",
        lambda: _sparse_association(True),
        LATENT_REMAINING,
        rank_deficit=6,
    ),
    FisherCase(
        "semi_supervised_mixture",
        lambda: SemiSupervisedMixtureDistribution(
            [GaussianDistribution(0.0, 1.0), GaussianDistribution(3.0, 1.0)],
            [0.4, 0.6],
        ),
        LATENT_REMAINING,
        rank_deficit=1,
        # The sampler draws unlabeled values; the encoder takes (value, prior).
        to_record=lambda draw: (draw, None),
    ),
    FisherCase(
        "integer_plsi",
        _plsi,
        LATENT_REMAINING,
        # Beyond the constraints of each block (document 1, theta rows 2, phi
        # columns 2, categorical length 1), the expected counts satisfy two
        # linear relations with the observed token counts.
        rank_deficit=8,
        n=4000,
    ),
    FisherCase(
        "lda",
        _lda,
        LATENT_REMAINING,
        # The density is a variational bound, so the scores are not exactly
        # centered under the model.
        check_moments=False,
        to_record=_count_tokens,
    ),
    FisherCase(
        "hmm",
        lambda: HiddenMarkovModelDistribution(
            [GaussianDistribution(0.0, 1.0), GaussianDistribution(3.0, 1.0)],
            [0.5, 0.5],
            [[0.9, 0.1], [0.2, 0.8]],
            len_dist=IntegerCategoricalDistribution(2, [0.5, 0.5]),
        ),
        HMM,
        # One null direction for the initial block, one per transition row,
        # and one for the categorical length.
        rank_deficit=4,
    ),
    FisherCase(
        "hmm_numba_encoding_marginal",
        lambda: HiddenMarkovModelDistribution(
            [GaussianDistribution(-1.0, 1.0), GaussianDistribution(2.0, 0.5)],
            [0.3, 0.7],
            [[0.7, 0.3], [0.4, 0.6]],
            len_dist=PoissonDistribution(4.0),
            use_numba=True,
        ),
        HMM,
        options=MARGINAL,
        rank_deficit=3,
    ),
    FisherCase(
        "hmm_three_states_poisson_emissions",
        lambda: HiddenMarkovModelDistribution(
            [
                PoissonDistribution(1.0),
                PoissonDistribution(5.0),
                PoissonDistribution(10.0),
            ],
            [0.5, 0.3, 0.2],
            [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]],
            len_dist=IntegerCategoricalDistribution(3, [0.5, 0.5]),
        ),
        HMM,
        rank_deficit=1 + 3 + 1,
    ),
    FisherCase(
        "integer_hmm",
        lambda: IntegerHiddenMarkovModelDistribution(
            np.asarray([[0.5, 0.1], [0.3, 0.3], [0.2, 0.6]]),
            [0.5, 0.5],
            [[0.8, 0.2], [0.3, 0.7]],
            len_dist=IntegerCategoricalDistribution(3, [0.5, 0.5]),
        ),
        HMM,
        # Initial 1, transition rows 2, categorical emissions 2, length 1.
        rank_deficit=6,
    ),
]


@pytest.mark.parametrize("case", STATS_CASES, ids=lambda case: case.case_id)
def test_fisher_score_contract(case: FisherCase) -> None:
    run_fisher_contract(case)


@pytest.mark.parametrize("case", STATS_CASES, ids=lambda case: case.case_id)
def test_case_samples_and_encodes(case: FisherCase) -> None:
    """Keep every registry entry valid before its family is implemented."""
    dist = case.make()
    encoded = sample_encoded(dist, case.n, case_seed(case.case_id), case.to_record)
    log_density = np.asarray(dist.seq_log_density(encoded))
    assert log_density.shape == (case.n,)
    assert np.all(np.isfinite(log_density))


def test_case_ids_are_unique() -> None:
    ids = [case.case_id for case in STATS_CASES]
    assert len(ids) == len(set(ids))
