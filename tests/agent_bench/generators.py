"""Seeded generators with planted ground truth (#237).

Every generator returns a :class:`Case`: train and held-out records (tuples of
one value per field) and a :class:`Truth` that records what was planted. All
randomness comes from one ``RandomState`` built by
:func:`dmx.utils.seeding.resolve_seed`, so the same ``seed`` gives the same case.
The seed used is stored on the case (``Case.seed``).

Categorical fields have three values with every probability at least 0.1, count
fields are capped at ``COUNT_CAP``, and the generators check that held-out rows
contain no value unseen in training, so held-out log-likelihood stays finite
(TD-32).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.random import RandomState

from dmx.utils.seeding import resolve_seed

__all__ = ["Truth", "Case", "GENERATORS", "make_case", "case_names"]

CATS = ("a", "b", "c")
#: Counts are capped here. ``get_estimator`` models integer fields as categorical,
#: so a count seen only in held-out rows would give ``-inf`` (TD-32); the cap
#: piles the Poisson tail onto one value that training always contains.
COUNT_CAP = 20
Record = Tuple[Any, ...]


@dataclass(frozen=True)
class Truth:
    """What a generator planted.

    Attributes:
        k: True number of mixture components.
        labels_train: True component of each training record.
        labels_test: True component of each held-out record.
        families: Planted family name per field.
        blocks: Planted partition of field indices into dependent blocks, or
            ``None`` when the case has no block structure to recover.
        dependent_pairs: Field index pairs that are dependent given the model.
        irrelevant_fields: Field indices that do not depend on the component.
        group_weights: Mixture weights per group (rows) for ``group_weights``
            cases, else ``None``.
        anomalies_train: Indices of planted outliers in the training records.
        anomalies_test: Indices of planted outliers in the held-out records.
    """

    k: int
    labels_train: np.ndarray
    labels_test: np.ndarray
    families: Tuple[str, ...]
    blocks: Optional[Tuple[Tuple[int, ...], ...]] = None
    dependent_pairs: Tuple[Tuple[int, int], ...] = ()
    irrelevant_fields: Tuple[int, ...] = ()
    group_weights: Optional[np.ndarray] = None
    anomalies_train: Tuple[int, ...] = ()
    anomalies_test: Tuple[int, ...] = ()


@dataclass(frozen=True)
class Case:
    """One benchmark case.

    Attributes:
        name: Generator name.
        seed: Seed used to generate the case.
        field_names: Name of each record field.
        train: Training records.
        test: Held-out records.
        truth: The planted truth.
    """

    name: str
    seed: int
    field_names: Tuple[str, ...]
    train: List[Record]
    test: List[Record]
    truth: Truth
    notes: str = field(default="")


def _check_seen(train: Sequence[Record], test: Sequence[Record]) -> None:
    """Raise if a string or integer value appears only in held-out records (TD-32)."""
    for j, v in enumerate(train[0]):
        if isinstance(v, (str, int)):
            unseen = {r[j] for r in test} - {r[j] for r in train}
            if unseen:
                raise ValueError(f"Field {j} has held-out values unseen in train.")


def _labels(rng: RandomState, k: int, n: int, w: Optional[np.ndarray] = None) -> Any:
    return rng.choice(k, size=n, p=w)


def _cat(rng: RandomState, z: int) -> str:
    """Draw a categorical value whose distribution depends on component ``z``."""
    p = np.full(3, 0.15)
    p[z % 3] = 0.7
    return str(rng.choice(CATS, p=p / p.sum()))


def _split(
    name: str,
    seed: int,
    names: Tuple[str, ...],
    rows: List[Record],
    z: np.ndarray,
    n_train: int,
    truth_kwargs: Dict[str, Any],
    notes: str,
) -> Case:
    train, test = rows[:n_train], rows[n_train:]
    _check_seen(train, test)
    anom = np.asarray(truth_kwargs.pop("anomalies", []), dtype=int)
    truth = Truth(
        labels_train=z[:n_train],
        labels_test=z[n_train:],
        anomalies_train=tuple(int(i) for i in anom[anom < n_train]),
        anomalies_test=tuple(int(i - n_train) for i in anom[anom >= n_train]),
        **truth_kwargs,
    )
    return Case(name, seed, names, train, test, truth, notes)


def _n(n_train: int) -> Tuple[int, int]:
    return n_train, n_train + max(n_train // 2, 10)


def planted_k(
    seed: Optional[int] = None, k: int = 3, n_train: int = 400, sep: float = 4.0
) -> Case:
    """K well-separated components over Gaussian, categorical, and Poisson fields.

    Args:
        seed: Random seed (reported on the case).
        k: Planted number of components.
        n_train: Training size; held-out size is half of it.
        sep: Spacing between component means of the Gaussian field.

    Returns:
        The case.
    """
    used = resolve_seed(seed)
    rng = RandomState(used)
    n_train, n = _n(n_train)
    z = _labels(rng, k, n)
    rows = [
        (
            float(rng.normal(sep * zi, 1.0)),
            _cat(rng, int(zi)),
            min(int(rng.poisson(2.0 + 5.0 * zi)), COUNT_CAP),
        )
        for zi in z
    ]
    truth = {"k": k, "families": ("gaussian", "categorical", "poisson")}
    return _split(
        "planted_k", used, ("x", "cat", "cnt"), rows, z, n_train, truth, f"K={k}"
    )


def wrong_family(seed: Optional[int] = None, n_train: int = 400) -> Case:
    """Two components where one field is log-normal (a Gaussian is the wrong family).

    Args:
        seed: Random seed (reported on the case).
        n_train: Training size.

    Returns:
        The case; field ``amount`` has planted family ``lognormal``.
    """
    used = resolve_seed(seed)
    rng = RandomState(used)
    n_train, n = _n(n_train)
    z = _labels(rng, 2, n)
    rows = [
        (
            float(rng.lognormal(0.5 + 1.5 * zi, 0.8)),
            _cat(rng, int(zi)),
        )
        for zi in z
    ]
    truth = {"k": 2, "families": ("lognormal", "categorical")}
    return _split(
        "wrong_family", used, ("amount", "cat"), rows, z, n_train, truth, "lognormal"
    )


def dependent_fields(seed: Optional[int] = None, n_train: int = 400) -> Case:
    """One component with two strongly coupled Gaussian fields and an independent one.

    The coupled pair ``(u, v)`` is the planted block; ``cat`` is independent.

    Args:
        seed: Random seed (reported on the case).
        n_train: Training size.

    Returns:
        The case with planted blocks ``((0, 1), (2,))``.
    """
    used = resolve_seed(seed)
    rng = RandomState(used)
    n_train, n = _n(n_train)
    z = np.zeros(n, dtype=int)
    rows = []
    for _ in range(n):
        u = float(rng.normal(0.0, 1.0))
        v = float(0.9 * u + rng.normal(0.0, 0.3))
        rows.append((u, v, str(rng.choice(CATS, p=[0.5, 0.3, 0.2]))))
    truth = {
        "k": 1,
        "families": ("gaussian", "gaussian", "categorical"),
        "blocks": ((0, 1), (2,)),
        "dependent_pairs": ((0, 1),),
    }
    return _split(
        "dependent_fields", used, ("u", "v", "cat"), rows, z, n_train, truth, "u~v"
    )


def group_weights(seed: Optional[int] = None, n_train: int = 600) -> Case:
    """Two components shared by three groups that mix them with different weights.

    Args:
        seed: Random seed (reported on the case).
        n_train: Training size.

    Returns:
        The case; the first field is the group key and ``truth.group_weights``
        holds the per-group mixture weights (3 by 2).
    """
    used = resolve_seed(seed)
    rng = RandomState(used)
    n_train, n = _n(n_train)
    gw = np.array([[0.9, 0.1], [0.5, 0.5], [0.1, 0.9]])
    g = rng.randint(0, 3, n)
    z = np.array([rng.choice(2, p=gw[gi]) for gi in g])
    rows = [
        (f"g{gi}", float(rng.normal(5.0 * zi, 1.0)), _cat(rng, int(zi)))
        for gi, zi in zip(g, z)
    ]
    truth = {
        "k": 2,
        "families": ("key", "gaussian", "categorical"),
        "group_weights": gw,
    }
    return _split(
        "group_weights", used, ("group", "x", "cat"), rows, z, n_train, truth, "keys"
    )


def anomalies(
    seed: Optional[int] = None, n_train: int = 400, rate: float = 0.03
) -> Case:
    """Two components with a few planted outlier rows.

    Args:
        seed: Random seed (reported on the case).
        n_train: Training size.
        rate: Fraction of rows replaced by outliers.

    Returns:
        The case; outlier indices are in ``truth.anomalies_train/test``.
    """
    used = resolve_seed(seed)
    rng = RandomState(used)
    n_train, n = _n(n_train)
    z = _labels(rng, 2, n)
    rows: List[Record] = [
        (float(rng.normal(4.0 * zi, 1.0)), _cat(rng, int(zi))) for zi in z
    ]
    anom = np.sort(rng.choice(n, size=max(int(rate * n), 2), replace=False))
    for i in anom:
        rows[i] = (float(rng.choice([-1.0, 1.0]) * rng.uniform(25.0, 40.0)), rows[i][1])
    truth = {
        "k": 2,
        "families": ("gaussian", "categorical"),
        "anomalies": anom,
    }
    return _split("anomalies", used, ("x", "cat"), rows, z, n_train, truth, "outliers")


def redundant_field(seed: Optional[int] = None, n_train: int = 400) -> Case:
    """Three components plus one field that ignores the component.

    Args:
        seed: Random seed (reported on the case).
        n_train: Training size.

    Returns:
        The case; field 2 (``noise``) is in ``truth.irrelevant_fields``.
    """
    used = resolve_seed(seed)
    rng = RandomState(used)
    n_train, n = _n(n_train)
    z = _labels(rng, 3, n)
    rows = [
        (float(rng.normal(4.0 * zi, 1.0)), _cat(rng, int(zi)), float(rng.normal()))
        for zi in z
    ]
    truth = {
        "k": 3,
        "families": ("gaussian", "categorical", "gaussian"),
        "irrelevant_fields": (2,),
    }
    return _split(
        "redundant_field", used, ("x", "cat", "noise"), rows, z, n_train, truth, "noise"
    )


GENERATORS: Dict[str, Callable[..., Case]] = {
    "planted_k": planted_k,
    "wrong_family": wrong_family,
    "dependent_fields": dependent_fields,
    "group_weights": group_weights,
    "anomalies": anomalies,
    "redundant_field": redundant_field,
}


def case_names() -> Tuple[str, ...]:
    """Return the generator names in a fixed order."""
    return tuple(GENERATORS)


def make_case(name: str, seed: Optional[int] = None, **kwargs: Any) -> Case:
    """Build a case by generator name.

    Args:
        name: One of :func:`case_names`.
        seed: Random seed.
        **kwargs: Generator options such as ``n_train``.

    Returns:
        The case.

    Raises:
        KeyError: If ``name`` is not a generator.
    """
    if name not in GENERATORS:
        raise KeyError(f"Unknown case {name!r}; choose from {case_names()}.")
    return GENERATORS[name](seed=seed, **kwargs)
