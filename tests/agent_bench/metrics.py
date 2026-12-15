"""Metrics for the synthetic suite (#237).

Structure recovery (decision D23) is
``0.5 * k_score + 0.5 * partition_score`` in ``[0, 1]``:

- ``k_score = max(0, 1 - |K_hat - K_true| / K_true)``.
- ``partition_score`` is the pair-counting F1 of the recovered against the
  planted partition of fields into blocks, or ``None`` when the case has no
  planted blocks or the method returns none (then the score is ``k_score``).

``k_exact`` and ``partition_exact`` report exact matches alongside.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Optional, Sequence, Set, Tuple

import numpy as np

from dmx.utils.scores import heldout_log_likelihood

__all__ = [
    "StructureRecovery",
    "adjusted_rand_index",
    "heldout_ll_per_row",
    "structure_recovery",
]

Blocks = Sequence[Sequence[int]]


@dataclass(frozen=True)
class StructureRecovery:
    """Structure recovery of one fitted model.

    Attributes:
        score: Combined score in ``[0, 1]``.
        k_score: Partial credit for the number of components.
        partition_score: Pair F1 of field blocks, or ``None`` if not scored.
        k_exact: Whether ``K_hat == K_true``.
        partition_exact: Whether the block partitions match, or ``None``.
    """

    score: float
    k_score: float
    partition_score: Optional[float]
    k_exact: bool
    partition_exact: Optional[bool]


def adjusted_rand_index(a: Any, b: Any) -> float:
    """Adjusted Rand index of two labelings (label names do not matter).

    Args:
        a: First labeling (sequence or array of labels).
        b: Second labeling, same length.

    Returns:
        The index; 1.0 for identical partitions, about 0 for independent ones.
        Two labelings that are both a single cluster score 1.0.

    Raises:
        ValueError: If the lengths differ or are empty.
    """
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape or x.size == 0:
        raise ValueError("Labelings must be nonempty and of equal length.")
    _, xi = np.unique(x, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    table = np.zeros((xi.max() + 1, yi.max() + 1))
    np.add.at(table, (xi, yi), 1.0)

    def comb2(v: Any) -> Any:
        return v * (v - 1.0) / 2.0

    sum_cells = comb2(table).sum()
    sum_rows = comb2(table.sum(axis=1)).sum()
    sum_cols = comb2(table.sum(axis=0)).sum()
    total = comb2(float(x.size))
    expected = sum_rows * sum_cols / total if total else 0.0
    maximum = 0.5 * (sum_rows + sum_cols)
    if maximum == expected:
        return 1.0
    return float((sum_cells - expected) / (maximum - expected))


def heldout_ll_per_row(model: Any, test: Sequence[Any]) -> float:
    """Mean held-out log-likelihood per record.

    Args:
        model: Fitted distribution.
        test: Held-out records.

    Returns:
        Total held-out log-likelihood divided by the number of records.
    """
    score = heldout_log_likelihood(model, test)
    return float(score.log_likelihood / score.num_obs)


def _pairs(blocks: Blocks) -> Set[Tuple[int, int]]:
    out: Set[Tuple[int, int]] = set()
    for block in blocks:
        out.update(combinations(sorted(block), 2))
    return out


def _partition(blocks: Blocks) -> Set[frozenset[int]]:
    return {frozenset(b) for b in blocks}


def structure_recovery(
    k_hat: int,
    k_true: int,
    blocks_hat: Optional[Blocks] = None,
    blocks_true: Optional[Blocks] = None,
) -> StructureRecovery:
    """Score recovered structure against the planted structure.

    Args:
        k_hat: Recovered number of components.
        k_true: Planted number of components.
        blocks_hat: Recovered field blocks, or ``None`` if the method has none.
        blocks_true: Planted field blocks, or ``None`` if not applicable.

    Returns:
        A :class:`StructureRecovery`; see the module docstring for the formula.
    """
    k_score = max(0.0, 1.0 - abs(k_hat - k_true) / k_true)
    if blocks_hat is None or blocks_true is None:
        return StructureRecovery(k_score, k_score, None, k_hat == k_true, None)
    hat, true = _pairs(blocks_hat), _pairs(blocks_true)
    if not hat and not true:
        part = 1.0
    else:
        tp = len(hat & true)
        part = 2.0 * tp / (len(hat) + len(true))
    exact = _partition(blocks_hat) == _partition(blocks_true)
    return StructureRecovery(
        0.5 * k_score + 0.5 * part, k_score, part, k_hat == k_true, exact
    )
