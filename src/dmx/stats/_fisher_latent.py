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
    "MixtureView",
    "_raw_mixture_score",
    "hmm_raw_score",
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
