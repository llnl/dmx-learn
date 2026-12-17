"""Tests for the synthetic generators (#237)."""

import numpy as np
import pytest

from tests.agent_bench.generators import case_names, make_case

SEEDS = (0, 1, 2)


@pytest.mark.parametrize("name", case_names())
def test_same_seed_same_case(name: str) -> None:
    """The same seed gives identical records and truth."""
    a, b = make_case(name, seed=3), make_case(name, seed=3)
    assert a.seed == b.seed == 3
    assert a.train == b.train and a.test == b.test
    assert np.array_equal(a.truth.labels_train, b.truth.labels_train)
    assert a.train != make_case(name, seed=4).train


@pytest.mark.parametrize("name", case_names())
@pytest.mark.parametrize("seed", SEEDS)
def test_truth_is_consistent(name: str, seed: int) -> None:
    """Labels, field counts, and categorical coverage match the plant."""
    case = make_case(name, seed=seed)
    t = case.truth
    assert len(t.labels_train) == len(case.train)
    assert len(t.labels_test) == len(case.test)
    assert set(np.unique(t.labels_train)) == set(range(t.k))
    assert len(t.families) == len(case.field_names) == len(case.train[0])
    for j, v in enumerate(case.train[0]):
        if isinstance(v, (str, int)):
            assert {r[j] for r in case.test} <= {r[j] for r in case.train}


def test_unseeded_case_reports_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A case built without a seed stores the seed that was drawn.

    The drawn seed is pinned: about 1 in 8 random seeds make a generator raise
    because a held-out count is unseen in train (TD-32), which made this flaky.
    """
    monkeypatch.setattr("dmx.utils.seeding.new_seed", lambda: 12345)
    case = make_case("planted_k")
    assert case.seed == 12345
    assert make_case("planted_k", seed=case.seed).train == case.train


def test_planted_extras() -> None:
    """Dependence, anomalies, group weights, and irrelevant fields are planted."""
    dep = make_case("dependent_fields", seed=0)
    u = np.array([r[0] for r in dep.train])
    v = np.array([r[1] for r in dep.train])
    assert dep.truth.blocks == ((0, 1), (2,)) and np.corrcoef(u, v)[0, 1] > 0.9
    an = make_case("anomalies", seed=0)
    assert an.truth.anomalies_train
    assert all(abs(an.train[i][0]) > 20 for i in an.truth.anomalies_train)
    gw = make_case("group_weights", seed=0).truth.group_weights
    assert gw is not None and np.allclose(gw.sum(axis=1), 1.0)
    assert make_case("redundant_field", seed=0).truth.irrelevant_fields == (2,)


def test_unknown_case_raises() -> None:
    """An unknown name is a KeyError."""
    with pytest.raises(KeyError):
        make_case("nope")
