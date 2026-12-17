"""Fit and score one search candidate (#234).

Every fit the structure search makes goes through :func:`fit_candidate`. It is
the only place in :mod:`dmx.search` that calls the EM optimizer for a candidate,
so the ``Engine`` abstraction (#250) can replace it in one place.

A candidate is scored with a *higher is better* number per row:

* ``"heldout_ll"`` (default, roadmap 6.1): k-fold held-out log-likelihood per
  row, with the fold values kept for confidence intervals.
* ``"bic"``, ``"aic"``, ``"icl"``: ``-criterion / (2 n)`` of the model fitted to
  all rows (log-likelihood per row minus a penalty per row). ICL needs
  ``seq_posterior``, so it cannot score a model with no single latent class.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from dmx.search.build import build_estimator, node_records
from dmx.search.structure import Node
from dmx.tabular import Schema, Table
from dmx.utils.estimation import optimize
from dmx.utils.scores import aic, bic, icl, kfold_log_likelihood

__all__ = ["OBJECTIVES", "Fit", "derive_seed", "fit_candidate"]

OBJECTIVES = ("heldout_ll", "bic", "aic", "icl")
"""Objectives :func:`fit_candidate` can score by."""

_CRITERIA = {"bic": bic, "aic": aic, "icl": icl}


def derive_seed(seed: int, label: str) -> int:
    """Derive a child seed from a parent seed and a label.

    The result depends only on the two arguments, never on call order, so a
    candidate gets the same seed wherever the search reaches it.

    Args:
        seed: Parent seed.
        label: Text naming what the seed is for.

    Returns:
        An integer in ``[0, 2**31)``.
    """
    digest = hashlib.sha256(f"{int(seed)}|{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


@dataclass(frozen=True, eq=False)
class Fit:
    """A fitted candidate and its score.

    Attributes:
        model: The model fitted to all rows.
        records: The records the model was fitted to.
        score: Objective score per row; higher is better.
        objective: The objective used.
        fold_lls: Held-out log-likelihood of each fold (empty unless
            ``objective == "heldout_ll"``).
        fold_sizes: Rows in each fold.
        num_params: Free parameters of ``model``.
        seed: Seed that fixed the fits.
    """

    model: Any
    records: Tuple[Any, ...]
    score: float
    objective: str
    fold_lls: Tuple[float, ...]
    fold_sizes: Tuple[int, ...]
    num_params: int
    seed: int


def fit_candidate(
    table: Table,
    schema: Schema,
    node: Node,
    *,
    seed: int,
    objective: str = "heldout_ll",
    k_folds: int = 3,
    max_its: int = 30,
    prev: Optional[Any] = None,
    fold_seed: Optional[int] = None,
) -> Fit:
    """Fit a structure node to every row and score it.

    Args:
        table: The loaded table.
        schema: The schema (its families are used as given).
        node: The structure node.
        seed: Seed for the fits and the folds; the same seed gives the same
            result.
        objective: One of :data:`OBJECTIVES`.
        k_folds: Folds for ``"heldout_ll"``, between 2 and the row count.
        max_its: Most EM iterations per fit.
        prev: A model for the same node to start the all-rows fit from (a warm
            start). The fold fits always start fresh.
        fold_seed: Seed of the fold assignment. Give every candidate of one
            search the same value so they are scored on the same folds and
            their scores can be compared fold by fold. Defaults to a seed
            derived from ``seed``.

    Returns:
        The fit.

    Raises:
        ValueError: If ``objective`` is unknown or ``k_folds`` is out of range.
        StructureError: If the node is invalid for the schema.
        TypeError: For ``"icl"``, if the model has no ``seq_posterior``.
    """
    if objective not in OBJECTIVES:
        raise ValueError(
            f"Unknown objective {objective!r}. Valid: {', '.join(OBJECTIVES)}."
        )
    estimator = build_estimator(schema, node)
    records = node_records(table, schema, node)
    model = optimize(
        records,
        estimator,
        max_its=max_its,
        prev_estimate=prev,
        verbose=False,
        seed=derive_seed(seed, "all"),
    )
    folds: Tuple[float, ...] = ()
    sizes: Tuple[int, ...] = ()
    if objective == "heldout_ll":
        kf = kfold_log_likelihood(
            records,
            estimator,
            k=k_folds,
            seed=derive_seed(seed, "folds") if fold_seed is None else fold_seed,
            max_its=max_its,
        )
        score = kf.mean_log_likelihood
        folds, sizes = kf.fold_log_likelihoods, kf.fold_sizes
    else:
        crit = _CRITERIA[objective](model, records)
        score = -crit.value / (2.0 * crit.num_obs)
    return Fit(
        model,
        tuple(records),
        float(score),
        objective,
        folds,
        sizes,
        int(model.num_params()),
        seed,
    )
