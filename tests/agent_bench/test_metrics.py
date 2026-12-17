"""Tests for the suite metrics (#237)."""

import numpy as np
import pytest

from tests.agent_bench.metrics import adjusted_rand_index, structure_recovery


def test_ari_permutation_and_random() -> None:
    """Relabeling keeps ARI at 1; independent labels give about 0."""
    a = np.repeat([0, 1, 2], 100)
    assert adjusted_rand_index(a, (a + 1) % 3) == 1.0
    rng = np.random.RandomState(0)
    assert abs(adjusted_rand_index(a, rng.randint(0, 3, 300))) < 0.05
    assert adjusted_rand_index([0, 0, 0], [5, 5, 5]) == 1.0


def test_ari_rejects_bad_input() -> None:
    """Length mismatch and empty input are errors."""
    with pytest.raises(ValueError):
        adjusted_rand_index([0, 1], [0])
    with pytest.raises(ValueError):
        adjusted_rand_index([], [])


def test_structure_recovery_levels() -> None:
    """Exact, partial, and missed structure score 1, between, and low."""
    true = ((0, 1), (2,))
    exact = structure_recovery(2, 2, true, true)
    assert exact.score == 1.0 and exact.k_exact and exact.partition_exact
    split = structure_recovery(2, 2, ((0,), (1,), (2,)), true)
    assert split.partition_score == 0.0 and split.score == 0.5
    assert split.partition_exact is False
    off = structure_recovery(3, 2, true, true)
    assert off.k_score == 0.5 and off.score == 0.75 and not off.k_exact
    assert structure_recovery(9, 2).score == 0.0


def test_structure_recovery_without_blocks() -> None:
    """With no blocks the score is the K score and the partition is unscored."""
    r = structure_recovery(3, 3)
    assert r.score == 1.0 and r.partition_score is None and r.partition_exact is None
    all_single = ((0,), (1,))
    assert structure_recovery(1, 1, all_single, all_single).partition_score == 1.0
