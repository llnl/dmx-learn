"""Private helpers for Fisher scores of latent-variable dmx.stats families.

A mixture used as a component (nested inside another model) has no
closed-form Fisher information. Its score is built from the observed-data
score and whitened with a covariance estimated from draws of the mixture
itself, so the result depends only on the model, not on the records scored.
"""

from typing import Any, Callable, Dict, NamedTuple, Optional, Sequence

import numpy as np

from dmx.utils._fisher_kernels import length_weights, scale_rows, sum_rows
from dmx.utils._fisher_mixture import (
    _raw_mixture_score,
    dense_scores,
    mixture_fisher_embedding,
    model_whitener,
    nested_mixture_dim,
    nested_mixture_score,
    nested_mixture_slices,
)
from dmx.utils.fisher import FisherScoreArray, FisherScoreOptions

__all__ = [
    "DrawView",
    "MixtureView",
    "_raw_mixture_score",
    "hierarchical_raw_score",
    "hmm_raw_score",
    "joint_mixture_raw_score",
    "hmm_slices",
    "mixture_fisher_embedding",
    "model_whitener",
    "nested_mixture_dim",
    "nested_mixture_score",
    "nested_mixture_slices",
]


class MixtureView:
    """Plain-mixture view of a specialized mixture, for Fisher scores.

    Specialized mixtures (Gaussian, diagonal Gaussian, semi-supervised) keep
    their parameters in arrays or use their own encoding. The view exposes
    them as ``components`` and ``w`` and delegates posteriors, sampling and
    encoding to the owner, so :func:`nested_mixture_score` applies unchanged.

    Attributes:
        owner: The specialized mixture.
        components: One ordinary distribution per mixture component.
        w: Mixture weights of the owner.
        fisher_label: Class name used in error messages.
    """

    def __init__(
        self,
        owner: Any,
        components: Sequence[Any],
        draw_to_record: Optional[Callable[[Any], Any]] = None,
        posterior: Optional[Callable[[Any], np.ndarray]] = None,
    ) -> None:
        """Wrap ``owner`` with its component distributions.

        Args:
            owner: The specialized mixture.
            components: One ordinary distribution per component.
            draw_to_record: Maps one draw of the owner's sampler to a record
                its encoder accepts, if they differ.
            posterior: Replaces the owner's ``seq_posterior``.
        """
        self.owner = owner
        self._posterior = posterior
        self.draw_to_record = draw_to_record
        self.components = list(components)
        self.w = owner.w
        self.fisher_label = type(owner).__name__

    def seq_posterior(self, encoded: Any) -> np.ndarray:
        """Return the posteriors."""
        if self._posterior is not None:
            return self._posterior(encoded)
        return np.asarray(self.owner.seq_posterior(encoded))

    def sampler(self, seed: Optional[int] = None) -> Any:
        """Return the owner's sampler."""
        return self.owner.sampler(seed)

    def dist_to_encoder(self) -> Any:
        """Return the owner's encoder, accepting the sampler's draws."""
        encoder = self.owner.dist_to_encoder()
        if self.draw_to_record is None:
            return encoder
        return _DrawEncoder(encoder, self.draw_to_record)


class _DrawEncoder:
    """Encode sampler draws after mapping each to an encodable record."""

    def __init__(self, encoder: Any, draw_to_record: Callable[[Any], Any]) -> None:
        """Wrap ``encoder``."""
        self.encoder = encoder
        self.draw_to_record = draw_to_record

    def seq_encode(self, draws: Sequence[Any]) -> Any:
        """Encode ``draws``."""
        return self.encoder.seq_encode([self.draw_to_record(d) for d in draws])


def joint_mixture_raw_score(
    joint: np.ndarray,
    prior: np.ndarray,
    scores1: Sequence[Optional[FisherScoreArray]],
    scores2: Sequence[Optional[FisherScoreArray]],
    floor: float,
) -> np.ndarray:
    """Return the unwhitened score of a two-view joint mixture.

    The latent state is a pair ``(i, j)`` with prior ``pi_ij``. Blocks:

    - joint: ``(z_ij - pi_ij) / sqrt(pi_ij)`` flattened, from the posterior
      ``z`` of the pair;
    - view 1: ``gamma_i s_i(x_1) / sqrt(pi_i.)`` for each scored component,
      with ``gamma_i = sum_j z_ij``;
    - view 2: the same with ``gamma_j = sum_i z_ij``.

    Args:
        joint: Posterior of the latent pair, shape ``(N, K1, K2)``.
        prior: Prior ``pi_ij``, shape ``(K1, K2)``.
        scores1: Per-component scores of view 1 (None to skip a component).
        scores2: Per-component scores of view 2 (None to skip a component).
        floor: Lower bound for the prior probabilities in the scaling.

    Returns:
        Array of shape ``(N, K1 K2 + sum of the score dimensions)``.
    """
    n = joint.shape[0]
    safe = np.maximum(prior, floor)
    blocks = [((joint - prior[None]) / np.sqrt(safe)[None]).reshape(n, -1)]
    for scores, gamma, marginal in (
        (scores1, joint.sum(axis=2), safe.sum(axis=1)),
        (scores2, joint.sum(axis=1), safe.sum(axis=0)),
    ):
        for index, block in enumerate(scores):
            if block is None:
                continue
            weight = gamma[:, index] / np.sqrt(marginal[index])
            blocks.append(dense_scores(block) * weight[:, None])
    return np.ascontiguousarray(np.hstack(blocks))


def hierarchical_raw_score(
    outer: np.ndarray,
    item_topics: np.ndarray,
    owner: np.ndarray,
    counts: np.ndarray,
    w: np.ndarray,
    taus: np.ndarray,
    emission_scores: Sequence[Optional[FisherScoreArray]],
    length_block: Optional[FisherScoreArray],
    options: FisherScoreOptions,
) -> np.ndarray:
    """Return the unwhitened score of hierarchical-mixture sequences.

    Each sequence picks an outer component ``m`` (prior ``w``), then draws
    each item's topic from ``taus[m]``. Blocks, each an expected complete-data
    statistic minus its model mean:

    - outer: ``(z_m - w_m) / sqrt(w_m)``;
    - topic weights: ``z_m (sum_e r_emt - n tau_mt)`` flattened over ``(m, t)``,
      with ``r_emt`` the posterior of topic ``t`` for item ``e`` given ``m``
      and ``n`` the sequence length;
    - emissions: ``sum_e gamma_et s_t(x_e)`` for each topic ``t`` with a score,
      with ``gamma_et = sum_m z_m r_emt``;
    - length: ``length_block`` if given.

    With ``sequence_scaling == "conditional"`` the topic-weight and emission
    blocks are divided by ``sqrt(n)``; ``"marginal"`` leaves them unscaled
    since the scores are whitened afterwards.

    Args:
        outer: Posterior of the outer component of each sequence, ``(N, M)``.
        item_topics: ``r_emt`` of each item, shape ``(E, M, T)``.
        owner: Sequence index of each item, shape ``(E,)``.
        counts: Length of each sequence, shape ``(N,)``.
        w: Outer weights, shape ``(M,)``.
        taus: Topic weights of each outer component, shape ``(M, T)``.
        emission_scores: Per-topic item scores ``(E, d_t)``, or None to skip.
        length_block: Length distribution scores ``(N, d)``, or None.
        options: Resolved score options.

    Returns:
        Array of shape ``(N, M + M T + sum_t d_t + d)``.
    """
    n = outer.shape[0]
    safe_w = np.maximum(w, options.prob_floor)
    summed = np.zeros((n,) + item_topics.shape[1:])
    np.add.at(summed, owner, item_topics)
    topic_block = outer[:, :, None] * (
        summed - counts[:, None, None].astype(np.float64) * taus[None]
    )
    conditional = options.sequence_scaling == "conditional"
    scale = length_weights(counts, "conditional") if conditional else None
    topic_block = topic_block.reshape(n, -1)
    if scale is not None:
        topic_block = topic_block * scale[:, None]
    blocks = [(outer - w[None]) / np.sqrt(safe_w)[None], topic_block]
    gamma = np.einsum("em,emt->et", outer[owner], item_topics)
    for topic, scores in enumerate(emission_scores):
        if scores is None:
            continue
        total = sum_rows(scores, owner, n, gamma[:, topic])
        if scale is not None:
            total = scale_rows(total, scale)
        blocks.append(dense_scores(total))
    if length_block is not None:
        blocks.append(dense_scores(length_block))
    return np.ascontiguousarray(np.hstack(blocks))


class DrawView:
    """Whitening view of a family whose sampler draws are not encodable as-is.

    Delegates sampling to ``owner`` and maps each draw to a record its
    encoder accepts, so :func:`model_whitener` can score the draws.

    Attributes:
        owner: The distribution.
        fisher_label: Class name used in error messages.
    """

    def __init__(self, owner: Any, draw_to_record: Callable[[Any], Any]) -> None:
        """Wrap ``owner``; ``draw_to_record`` maps one draw to a record."""
        self.owner = owner
        self.draw_to_record = draw_to_record
        self.fisher_label = type(owner).__name__

    def sampler(self, seed: Optional[int] = None) -> Any:
        """Return the owner's sampler."""
        return self.owner.sampler(seed)

    def dist_to_encoder(self) -> Any:
        """Return the owner's encoder, accepting the sampler's draws."""
        return _DrawEncoder(self.owner.dist_to_encoder(), self.draw_to_record)


class HmmPosteriors(NamedTuple):
    """Per-sequence forward-backward statistics of a hidden Markov model.

    Attributes:
        initial: Posterior of the first state, shape ``(N, K)``.
        transitions: Expected transition counts, shape ``(N, K, K)``.
        gamma: Posterior state of each element, shape ``(M, K)``, in the
            order of the encoded element data.
        owner: Sequence index of each element, shape ``(M,)``.
        lengths: Length of each sequence, shape ``(N,)``.
    """

    initial: np.ndarray
    transitions: np.ndarray
    gamma: np.ndarray
    owner: np.ndarray
    lengths: np.ndarray


def hmm_raw_score(
    posteriors: HmmPosteriors,
    w: Any,
    transitions: Any,
    emission_scores: Sequence[Optional[FisherScoreArray]],
    length_block: Optional[FisherScoreArray],
    options: FisherScoreOptions,
) -> np.ndarray:
    """Return the unwhitened score of hidden Markov sequences.

    Blocks, each an expected complete-data statistic minus its model mean so
    that the mean is exactly zero:

    - initial: ``gamma_0 - w`` (zero for an empty sequence);
    - transitions: ``xi_ij - (sum_j xi_ij) A_ij`` flattened, from the expected
      transition counts ``xi``;
    - emissions: ``sum_t gamma_t(k) s_k(x_t)`` for each state ``k`` whose
      emission score is given;
    - length: ``length_block`` if given.

    With ``sequence_scaling == "conditional"`` the transition block is divided
    by ``sqrt(T - 1)`` and the emission blocks by ``sqrt(T)``, per sequence.
    ``"marginal"`` leaves them unscaled: the scores are whitened afterwards,
    which makes any constant per-block factor irrelevant.

    Args:
        posteriors: Per-sequence forward-backward statistics.
        w: Initial state probabilities, shape ``(K,)``.
        transitions: Transition matrix, shape ``(K, K)``.
        emission_scores: Per-state element scores ``(M, d_k)``, or None to
            skip a state's emission block.
        length_block: Length distribution scores ``(N, d)``, or None.
        options: Resolved score options.

    Returns:
        Array of shape ``(N, K + K^2 + sum_k d_k + d)``.
    """
    lengths = np.asarray(posteriors.lengths, dtype=np.float64)
    n, k = posteriors.initial.shape
    conditional = options.sequence_scaling == "conditional"
    initial = np.where((lengths > 0)[:, None], posteriors.initial - np.asarray(w), 0.0)
    xi = posteriors.transitions
    trans = (
        xi - xi.sum(axis=2, keepdims=True) * np.asarray(transitions)[None]
    ).reshape(n, k * k)
    if conditional:
        trans = (
            trans * length_weights(np.maximum(lengths - 1, 0), "conditional")[:, None]
        )
    blocks = [initial, trans]
    emission_weights = length_weights(lengths, "conditional") if conditional else None
    for state, scores in enumerate(emission_scores):
        if scores is None:
            continue
        summed = sum_rows(scores, posteriors.owner, n, posteriors.gamma[:, state])
        if emission_weights is not None:
            summed = scale_rows(summed, emission_weights)
        blocks.append(dense_scores(summed))
    if length_block is not None:
        blocks.append(dense_scores(length_block))
    return np.ascontiguousarray(np.hstack(blocks))


def hmm_slices(
    num_states: int, emission_dims: Sequence[Optional[int]], length_dim: int
) -> Dict[str, slice]:
    """Map the HMM score parts to their columns."""
    parts = [("initial", num_states), ("transitions", num_states * num_states)]
    parts += [
        (f"emission_{state}", dim) for state, dim in enumerate(emission_dims) if dim
    ]
    parts.append(("length", length_dim))
    slices: Dict[str, slice] = {}
    offset = 0
    for name, dim in parts:
        if dim:
            slices[name] = slice(offset, offset + dim)
            offset += dim
    return slices
