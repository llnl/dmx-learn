"""Component health diagnostics for a fitted mixture (#232).

:func:`diagnose_components` looks at a fitted ``Mixture(Composite)`` and reports
five kinds of evidence, all numbers (the agent explains them, D2 and D6):

* **near-empty components**: the mixture weights, flagged below ``min_weight``;
* **near-duplicate components**: the symmetric KL divergence (nats) between every
  pair of components, flagged below ``dup_kl``;
* **posterior entropy**: the mean entropy of the row posteriors divided by
  ``log K``, and the fraction of rows whose largest posterior is below
  ``ambiguous_p``; the mixture is flagged ``ambiguous`` when that fraction
  exceeds ``ambiguous_frac``;
* **group-weight divergence** (with ``group_field``): how far each group's mean
  posterior (its soft component weights) is from the pooled weights, in nats,
  against a permutation noise floor;
* **irrelevant fields**: for each field, the mutual information between the
  component and the field (nats), flagged below ``irrelevant_mi``.

KL between components (family-generic)
--------------------------------------
A ``Composite`` component factorizes over fields, so the KL between two components
is the sum of the per-field KLs. Each per-field term is a Monte Carlo estimate
that needs only what every family has: a sampler and ``seq_log_density``. For
component ``k`` and field ``j``, draw ``n_samples`` values from that field's
distribution and evaluate every component's log density of them. Then
``KL(k || l) = mean(log f_k - log f_l)``. No family needs a closed form, so a family
added to ``dmx.stats`` works here without a change.

The same draws give the component-field mutual information
``I(Z; X_j) = sum_k w_k mean(log f_k - log m)`` with ``m = sum_l w_l f_l`` the
field's marginal under the mixture. It is zero when the field ignores the
component, but it is estimated from fitted parameters, so a field that is
irrelevant still scores slightly above zero (see ``IRRELEVANT_MI``).

Group-weight divergence
-----------------------
For group ``g`` with mean posterior ``p_g`` and pooled weights ``q``, the
divergence is ``KL(p_g || q)``. Their size-weighted average is the mutual
information between group and component. Small groups bias it upward, so the
floor comes from ``reps`` permutations of the group labels (same sizes, posteriors
fixed): ``floor = mean + noise_z * std`` of the permuted divergences, per group
and for the total.

Everything is in-sample, on the rows the model was fitted to, because it
diagnoses the fitted structure (as in D26). One seed derives the fit, every Monte
Carlo draw and every permutation, and is reported on the result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.random import RandomState

from dmx.arithmetic import maxrandint
from dmx.search.build import build_estimator, composite_of, node_fields, node_records
from dmx.search.structure import Mixture, Node, StructureError
from dmx.tabular.schema import Schema
from dmx.tabular.table import Table
from dmx.utils.estimation import optimize
from dmx.utils.seeding import resolve_seed

__all__ = [
    "AMBIGUOUS_FRAC",
    "AMBIGUOUS_P",
    "DUP_KL",
    "IRRELEVANT_MI",
    "MIN_GROUP_DIV",
    "MIN_WEIGHT",
    "N_SAMPLES",
    "NOISE_Z",
    "REPS",
    "ComponentHealth",
    "ComponentPair",
    "EntropySummary",
    "FieldRelevance",
    "GroupDivergence",
    "diagnose_components",
]

MIN_WEIGHT = 0.05
"""Mixture weight below which a component is near-empty.

Five percent of the rows is about twenty rows in a few hundred, too few to estimate
a component's parameters well. On the planted cases a correctly sized fit has no
component below 0.3, and a component that captures the planted 3% outliers sits at
0.03, so it is flagged: it is a handful of rows, not a group."""

DUP_KL = 2.0
"""Symmetric KL (nats, summed over fields) below which two components duplicate.

Two components this close cannot be told apart by one row: the expected
log-likelihood ratio of a row from one against the other is under one nat each
way. On the planted three-component case the correct fit has a closest pair at
about 22 nats, while an over-fit with five components splits a cluster and has a
closest pair at about 2 nats."""

IRRELEVANT_MI = 0.05
"""Component-field mutual information (nats) below which a field is irrelevant.

A field that ignores the component scores about ``0.001`` nats when ``K`` is right
and up to about ``0.035`` when the fit has too many components, because each
component fits its own sample. A field that distinguishes components scores
a few tenths or more (0.23 for a categorical field with three label profiles).
The threshold sits between the two."""

AMBIGUOUS_P = 0.8
"""A row is ambiguous when its largest component posterior is below this value."""

AMBIGUOUS_FRAC = 0.15
"""The mixture is ambiguous when more than this fraction of rows are ambiguous.

On the planted three-component case the fraction is 0.015 when the means are four
standard deviations apart and about 0.2 when they are one apart."""

MIN_GROUP_DIV = 0.01
"""Smallest group-weight divergence (nats) that is flagged, besides the floor."""

NOISE_Z = 3.0
"""Standard deviations of the permuted divergence in the group floor."""

N_SAMPLES = 2000
"""Monte Carlo draws per component and field for KL and mutual information.

With 2000 draws the standard error of a per-field KL is a few percent of its value
for well separated components, and well under ``0.01`` nats for near-identical ones."""

REPS = 200
"""Number of label permutations behind the group-divergence floor."""


@dataclass(frozen=True)
class ComponentPair:
    """Symmetric KL divergence between two components.

    Attributes:
        a: Index of the first component.
        b: Index of the second component (``b > a``).
        sym_kl: ``KL(a || b) + KL(b || a)`` in nats, summed over fields (``inf``
            if one density is zero where the other is not).
        duplicate: True if ``sym_kl`` is below the duplicate threshold.
    """

    a: int
    b: int
    sym_kl: float
    duplicate: bool


@dataclass(frozen=True)
class FieldRelevance:
    """Mutual information between the component and one field.

    Attributes:
        field: Field name.
        mi: ``I(Z; X)`` in nats (Monte Carlo, at most ``log K``).
        irrelevant: True if ``mi`` is below the irrelevance threshold.
    """

    field: str
    mi: float
    irrelevant: bool


@dataclass(frozen=True)
class EntropySummary:
    """Summary of the row posteriors.

    Attributes:
        mean_entropy: Mean posterior entropy in nats.
        mean_normalized: ``mean_entropy / log K`` in ``[0, 1]`` (0 for ``K = 1``).
        ambiguous_fraction: Fraction of rows whose largest posterior is below
            ``ambiguous_p``.
        ambiguous: True if that fraction exceeds ``ambiguous_frac``.
    """

    mean_entropy: float
    mean_normalized: float
    ambiguous_fraction: float
    ambiguous: bool


@dataclass(frozen=True)
class GroupDivergence:
    """How one group's component weights differ from the pooled weights.

    Attributes:
        group: Group label, as a string.
        size: Number of rows in the group.
        weights: The group's mean posterior over components.
        divergence: ``KL(weights || pooled)`` in nats.
        floor: Permutation noise floor of ``divergence``.
        flagged: True if ``divergence`` exceeds ``floor`` and ``min_group_div``.
    """

    group: str
    size: int
    weights: Tuple[float, ...]
    divergence: float
    floor: float
    flagged: bool


@dataclass(frozen=True, eq=False)
class ComponentHealth:  # pylint: disable=too-many-instance-attributes
    """Health of the components of one fitted mixture.

    Attributes:
        k: Number of components.
        num_obs: Number of rows.
        fields: Field names, in the structure's order.
        weights: Mixture weights.
        pairs: Every component pair, smallest ``sym_kl`` first.
        relevance: One entry per field, in ``fields`` order.
        entropy: Posterior entropy summary.
        group_field: The group field, or ``None``.
        groups: One entry per group (empty without ``group_field``), largest
            divergence first.
        group_total: Size-weighted mean divergence, ``I(group; component)`` in
            nats, or ``None``.
        group_total_floor: Its permutation floor, or ``None``.
        group_flagged: True if ``group_total`` exceeds its floor and
            ``min_group_div``.
        seed: Seed that fixed the fit, the draws and the permutations.
        n_samples: Monte Carlo draws per component and field.
        reps: Label permutations behind the group floors.
        thresholds: The thresholds used, by name.
    """

    k: int
    num_obs: int
    fields: Tuple[str, ...]
    weights: Tuple[float, ...]
    pairs: Tuple[ComponentPair, ...]
    relevance: Tuple[FieldRelevance, ...]
    entropy: EntropySummary
    group_field: Optional[str]
    groups: Tuple[GroupDivergence, ...]
    group_total: Optional[float]
    group_total_floor: Optional[float]
    group_flagged: bool
    seed: int
    n_samples: int
    reps: int
    thresholds: Dict[str, float]

    @property
    def empty(self) -> Tuple[int, ...]:
        """Return the indices of near-empty components."""
        floor = self.thresholds["min_weight"]
        return tuple(i for i, w in enumerate(self.weights) if w < floor)

    @property
    def duplicates(self) -> Tuple[ComponentPair, ...]:
        """Return the near-duplicate pairs, closest first."""
        return tuple(p for p in self.pairs if p.duplicate)

    @property
    def irrelevant(self) -> Tuple[str, ...]:
        """Return the names of irrelevant fields, lowest information first."""
        hits = sorted((r for r in self.relevance if r.irrelevant), key=lambda r: r.mi)
        return tuple(r.field for r in hits)

    @property
    def flagged(self) -> bool:
        """Return True if any diagnostic fired."""
        return bool(
            self.empty
            or self.duplicates
            or self.irrelevant
            or self.entropy.ambiguous
            or self.group_flagged
        )

    def to_frame(self) -> pd.DataFrame:
        """Return a tidy table with one row per diagnosed item.

        Returns:
            Columns: ``kind`` (``weight``, ``duplicate``, ``field``, ``entropy``,
            ``group``, ``group_total``), ``subject`` (component, pair, field or
            group), ``value``, ``threshold`` (the value that flags it; the floor
            for groups) and ``flagged``.
        """
        th = self.thresholds
        rows: List[Tuple[str, str, float, float, bool]] = []
        for i, w in enumerate(self.weights):
            low = w < th["min_weight"]
            rows.append(("weight", str(i), w, th["min_weight"], bool(low)))
        for p in self.pairs:
            rows.append(
                ("duplicate", f"{p.a}-{p.b}", p.sym_kl, th["dup_kl"], p.duplicate)
            )
        for r in self.relevance:
            rows.append(("field", r.field, r.mi, th["irrelevant_mi"], r.irrelevant))
        e = self.entropy
        rows.append(
            (
                "entropy",
                "ambiguous_fraction",
                e.ambiguous_fraction,
                th["ambiguous_frac"],
                e.ambiguous,
            )
        )
        for g in self.groups:
            rows.append(("group", g.group, g.divergence, g.floor, g.flagged))
        if self.group_total is not None and self.group_total_floor is not None:
            rows.append(
                (
                    "group_total",
                    str(self.group_field),
                    self.group_total,
                    self.group_total_floor,
                    self.group_flagged,
                )
            )
        return pd.DataFrame(
            rows, columns=["kind", "subject", "value", "threshold", "flagged"]
        )


def _check_args(
    n_samples: int,
    reps: int,
    min_weight: float,
    dup_kl: float,
    irrelevant_mi: float,
    ambiguous_p: float,
    ambiguous_frac: float,
    min_group_div: float,
    noise_z: float,
) -> None:
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2.")
    if reps < 2:
        raise ValueError("reps must be at least 2.")
    if not 0.0 <= min_weight < 1.0:
        raise ValueError("min_weight must be in [0, 1).")
    if not 0.0 < ambiguous_p <= 1.0:
        raise ValueError("ambiguous_p must be in (0, 1].")
    if not 0.0 <= ambiguous_frac <= 1.0:
        raise ValueError("ambiguous_frac must be in [0, 1].")
    for name, value in (
        ("dup_kl", dup_kl),
        ("irrelevant_mi", irrelevant_mi),
        ("min_group_div", min_group_div),
        ("noise_z", noise_z),
    ):
        if value < 0.0 or math.isnan(value):
            raise ValueError(f"{name} must be non-negative.")


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    top = np.max(a, axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        out = top + np.log(np.sum(np.exp(a - top), axis=axis, keepdims=True))
    return np.asarray(np.squeeze(out, axis=axis))


def _field_divergences(
    model: Any, j: int, n_samples: int, rng: RandomState
) -> Tuple[np.ndarray, float]:
    """Return the ``(K, K)`` KL matrix and the component MI of field ``j``."""
    comps = [c.dists[j] for c in model.components]
    k = len(comps)
    with np.errstate(divide="ignore"):
        log_w = np.log(np.asarray(model.w, dtype=float))
    kl = np.zeros((k, k))
    mi = 0.0
    for a, dist in enumerate(comps):
        draws = dist.sampler(seed=rng.randint(maxrandint)).sample(size=n_samples)
        logs = np.column_stack(
            [
                other.seq_log_density(other.dist_to_encoder().seq_encode(draws))
                for other in comps
            ]
        )
        kl[a] = np.mean(logs[:, [a]] - logs, axis=0)
        if model.w[a] > 0.0:
            mi += float(model.w[a]) * float(
                np.mean(logs[:, a] - _logsumexp(logs + log_w, axis=1))
            )
    np.fill_diagonal(kl, 0.0)
    return kl, max(mi, 0.0)


def _entropy_summary(
    post: np.ndarray, ambiguous_p: float, ambiguous_frac: float
) -> EntropySummary:
    k = post.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.sum(np.where(post > 0.0, post * np.log(post), 0.0), axis=1)
    mean = float(ent.mean())
    frac = float(np.mean(post.max(axis=1) < ambiguous_p))
    return EntropySummary(
        mean,
        mean / math.log(k) if k > 1 else 0.0,
        frac,
        bool(frac > ambiguous_frac),
    )


def _group_kl(post: np.ndarray, codes: np.ndarray, num: int) -> np.ndarray:
    """Return ``KL(group mean posterior || pooled)`` per group, in nats."""
    pooled = post.mean(axis=0)
    out = np.zeros(num)
    for g in range(num):
        p = post[codes == g].mean(axis=0)
        mask = p > 0.0
        out[g] = float(np.sum(p[mask] * np.log(p[mask] / pooled[mask])))
    return out


def _groups(
    post: np.ndarray,
    labels: pd.Series,
    reps: int,
    noise_z: float,
    min_div: float,
    rng: RandomState,
) -> Tuple[Tuple[GroupDivergence, ...], float, float, bool]:
    codes, uniques = pd.factorize(labels.astype(str))
    num = len(uniques)
    if num < 2:
        raise ValueError("The group field needs at least two distinct values.")
    n = len(codes)
    sizes = np.bincount(codes, minlength=num)
    div = _group_kl(post, codes, num)
    total = float(np.sum(sizes * div) / n)
    null = np.empty((reps, num))
    for r in range(reps):
        null[r] = _group_kl(post, rng.permutation(codes), num)
    floors = null.mean(axis=0) + noise_z * null.std(axis=0, ddof=1)
    null_total = null @ sizes / n
    total_floor = float(null_total.mean() + noise_z * null_total.std(ddof=1))
    groups = [
        GroupDivergence(
            str(uniques[g]),
            int(sizes[g]),
            tuple(float(x) for x in post[codes == g].mean(axis=0)),
            float(div[g]),
            float(floors[g]),
            bool(div[g] > floors[g] and div[g] > min_div),
        )
        for g in range(num)
    ]
    groups.sort(key=lambda x: x.divergence, reverse=True)
    return (
        tuple(groups),
        total,
        total_floor,
        bool(total > total_floor and total > min_div),
    )


def diagnose_components(
    table: Table,
    schema: Schema,
    node: Node,
    *,
    group_field: Optional[str] = None,
    model: Optional[Any] = None,
    n_samples: int = N_SAMPLES,
    reps: int = REPS,
    min_weight: float = MIN_WEIGHT,
    dup_kl: float = DUP_KL,
    irrelevant_mi: float = IRRELEVANT_MI,
    ambiguous_p: float = AMBIGUOUS_P,
    ambiguous_frac: float = AMBIGUOUS_FRAC,
    min_group_div: float = MIN_GROUP_DIV,
    noise_z: float = NOISE_Z,
    max_its: int = 50,
    seed: Optional[int] = None,
) -> ComponentHealth:
    """Check the components of a fitted ``Mixture(Composite)``.

    Args:
        table: The loaded table.
        schema: The schema.
        node: ``Mixture(Composite)``.
        group_field: A table column holding a group label (usually a ``group_key``
            field) for the group-weight divergence, or ``None`` to skip it.
        model: A model already fitted for ``node`` (for example by the search). If
            ``None``, ``build_estimator(schema, node)`` is fitted to all rows.
        n_samples: Monte Carlo draws per component and field, at least 2.
        reps: Label permutations for the group floor, at least 2.
        min_weight: Weight below which a component is near-empty.
        dup_kl: Symmetric KL (nats) below which two components are duplicates.
        irrelevant_mi: Mutual information (nats) below which a field is irrelevant.
        ambiguous_p: Largest posterior below which a row is ambiguous.
        ambiguous_frac: Fraction of ambiguous rows above which the mixture is.
        min_group_div: Smallest flagged group divergence, nats.
        noise_z: Standard deviations of the permuted divergence in the floor.
        max_its: Maximum optimizer iterations when fitting.
        seed: Seed for the fit, the draws and the permutations. ``None`` draws
            one; the seed used is on the result. The same seed gives the same
            result.

    Returns:
        The component health.

    Raises:
        StructureError: If the node is not ``Mixture(Composite)`` or is invalid
            for the schema.
        TableError: If ``group_field`` is not a column of the table.
        ValueError: If an argument is out of range, there are no rows, the group
            field has fewer than two values, or ``model`` is not a mixture of
            composites over the structure's fields.
    """
    _check_args(
        n_samples,
        reps,
        min_weight,
        dup_kl,
        irrelevant_mi,
        ambiguous_p,
        ambiguous_frac,
        min_group_div,
        noise_z,
    )
    composite_of(node, "Component health supports")
    if not isinstance(node, Mixture):
        raise StructureError(
            f"Component health supports Mixture(Composite), not {type(node).__name__}."
        )
    names = node_fields(schema, node)
    records = node_records(table, schema, node)
    n = len(records)
    if n == 0:
        raise ValueError("Component health needs at least one row.")
    labels = table.column(group_field) if group_field is not None else None
    used = resolve_seed(seed)
    rng = RandomState(used)

    fitted: Any = model
    if fitted is None:
        fitted = optimize(
            records,
            build_estimator(schema, node),
            max_its=max_its,
            rng=RandomState(rng.randint(maxrandint)),
            verbose=False,
        )
    comps = getattr(fitted, "components", None)
    if not comps or any(len(getattr(c, "dists", ())) != len(names) for c in comps):
        raise ValueError(
            f"model must be a mixture of composites over the {len(names)} fields."
        )
    k = len(comps)
    weights = tuple(float(w) for w in fitted.w)

    sym = np.zeros((k, k))
    relevance: List[FieldRelevance] = []
    for j, name in enumerate(names):
        kl, mi = _field_divergences(fitted, j, n_samples, rng)
        sym += kl + kl.T
        relevance.append(FieldRelevance(name, mi, bool(mi < irrelevant_mi)))
    pairs = tuple(
        sorted(
            (
                ComponentPair(a, b, float(sym[a, b]), bool(sym[a, b] < dup_kl))
                for a in range(k)
                for b in range(a + 1, k)
            ),
            key=lambda p: p.sym_kl,
        )
    )

    post = np.asarray(
        fitted.seq_posterior(fitted.dist_to_encoder().seq_encode(records))
    )
    entropy = _entropy_summary(post, ambiguous_p, ambiguous_frac)

    groups: Tuple[GroupDivergence, ...] = ()
    total = floor = None
    flagged = False
    if labels is not None:
        groups, total, floor, flagged = _groups(
            post, labels, reps, noise_z, min_group_div, rng
        )
    return ComponentHealth(
        k=k,
        num_obs=n,
        fields=names,
        weights=weights,
        pairs=pairs,
        relevance=tuple(relevance),
        entropy=entropy,
        group_field=group_field,
        groups=groups,
        group_total=total,
        group_total_floor=floor,
        group_flagged=flagged,
        seed=used,
        n_samples=n_samples,
        reps=reps,
        thresholds={
            "min_weight": min_weight,
            "dup_kl": dup_kl,
            "irrelevant_mi": irrelevant_mi,
            "ambiguous_p": ambiguous_p,
            "ambiguous_frac": ambiguous_frac,
            "min_group_div": min_group_div,
            "noise_z": noise_z,
        },
    )
