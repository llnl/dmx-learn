"""Residual dependence matrix: empirical versus model-implied MI (#231).

:func:`residual_dependence` asks where a fitted ``Composite`` or
``Mixture(Composite)`` leaves dependence between fields unexplained. For every
pair of fields it reports

* ``empirical``: mutual information (MI, nats) between the two fields in the data;
* ``model_mi``: the MI the fitted model implies, from samples drawn from it;
* ``gap``: ``empirical - model_mi``, the evidence for missing structure;
* ``floor``: the noise level of that gap when the model is right.

Both MI numbers are plug-in estimates on *discretized* values, and both come from
the same ``n`` rows, so the positive bias of the estimator is the same on each
side and cancels in the gap.

Discretizer
-----------
The values are the record values the model consumes and samples, so the data and
the model samples go through one mapping, fitted on the data (:class:`_Reducer`):

* numeric fields (continuous, positive, count, datetime parts): the values
  themselves if there are at most ``max_bins`` distinct ones, else equal-frequency
  bins with unique quantile edges (ties collapse). Sampled values outside the
  data's range fall in the end bins;
* categorical, binary, label and id fields: the ``max_symbols - 1`` most frequent
  labels, and one ``other`` symbol for the rest (a label seen only in a sample
  goes there too);
* set, sequence and text fields: reduced to their size (items, length, or total
  token count) and then binned as numbers. Dependence in *which* items occur is
  not seen (TD-50);
* a missing value (``None``) is its own symbol.

Noise floor (parametric bootstrap)
----------------------------------
``reps`` samples of ``n`` rows are drawn from the fitted model. Each gives an MI
matrix. ``model_mi`` is their mean and ``floor`` is ``noise_z`` times their
standard deviation: how far the empirical MI of a pair wanders when the model is
exactly right. A pair is flagged when its gap exceeds both the floor and
``min_gap``.

MI here is a diagnostic of the fitted structure, so it is computed in-sample, on
the rows the model was fitted to. The result holds numbers only; the agent
explains them (D2, D6).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from numpy.random import RandomState

from dmx.arithmetic import maxrandint
from dmx.search.build import build_estimator, composite_of, node_fields, node_records
from dmx.search.structure import Node, StructureError
from dmx.tabular.schema import FieldSpec, Role, Schema
from dmx.tabular.table import Table
from dmx.utils.estimation import optimize
from dmx.utils.optional import require_matplotlib
from dmx.utils.seeding import resolve_seed

__all__ = [
    "MAX_BINS",
    "MAX_SYMBOLS",
    "NOISE_Z",
    "MIN_GAP",
    "REPS",
    "DependencePair",
    "ResidualDependence",
    "residual_dependence",
]

MAX_BINS = 5
"""Most bins (or distinct values) kept for a numeric field.

With five bins a pair has 25 cells, so for a few hundred rows the plug-in bias,
about ``(5 - 1) ** 2 / (2 n)`` nats, stays near 0.02. More bins resolve a
dependence better but need more rows, and the bias matches on both sides of the
gap either way."""

MAX_SYMBOLS = 8
"""Most symbols kept for a categorical field, including the ``other`` symbol."""

NOISE_Z = 3.0
"""Floor is this many standard deviations of the model-implied MI.

A matrix of ``d`` fields has ``d (d - 1) / 2`` pairs, so a flag threshold of 3
standard deviations keeps the chance of a false flag small after that many
comparisons."""

MIN_GAP = 0.01
"""Smallest gap, in nats, that is flagged.

It stops a pair with a tiny spread from being flagged for a gap that no model
change would act on."""

REPS = 20
"""Number of model samples drawn for the model-implied MI and the floor."""

_SYMBOL_ROLES = (Role.CATEGORICAL, Role.BINARY, Role.LABEL, Role.ID)
_SIZE_ROLES = (Role.SET, Role.SEQUENCE, Role.TEXT_SEQUENCE, Role.TEXT_BAG)


def _size(value: Any, role: Role) -> Any:
    """Return the size of a collection value, ``None`` stays ``None``."""
    if value is None:
        return None
    if role is Role.TEXT_BAG:
        return sum(c for _, c in value)
    return len(value)


class _Reducer:
    """Map one field's record values to small integer codes.

    Fitted on the data, then applied to the data and to model samples.

    Attributes:
        levels: Number of codes, including the missing symbol.
        description: How the field was reduced, for the result.
    """

    def __init__(self, spec: FieldSpec, values: Sequence[Any], cfg: "_Config") -> None:
        """Fit the mapping.

        Args:
            spec: The field's schema entry (its role picks the rule).
            values: The field's record values in the data.
            cfg: Bin and symbol limits.
        """
        self._role = spec.role
        self._symbols: Optional[Dict[Any, int]] = None
        self._edges = np.empty(0)
        if spec.role in _SYMBOL_ROLES:
            counts = Counter(v for v in values if v is not None)
            order = sorted(counts, key=lambda v: (-counts[v], str(v)))
            if len(order) > cfg.max_symbols:
                order = order[: cfg.max_symbols - 1]
            self._symbols = {v: i for i, v in enumerate(order)}
            self._missing = len(order) + 1  # len(order) is the "other" symbol
            self.levels = len(order) + 2
            self.description = f"symbols:{len(order)}"
            return
        numbers = self._numbers(values)
        found = numbers[~np.isnan(numbers)]
        distinct = np.unique(found)
        if len(distinct) <= cfg.max_bins:
            self._edges = (distinct[1:] + distinct[:-1]) / 2.0
        else:
            cuts = np.quantile(found, np.linspace(0.0, 1.0, cfg.max_bins + 1)[1:-1])
            self._edges = np.unique(cuts)
        self._missing = len(self._edges) + 1
        self.levels = len(self._edges) + 2
        kind = "size, " if spec.role in _SIZE_ROLES else ""
        self.description = f"{kind}bins:{len(self._edges) + 1}"

    def _numbers(self, values: Sequence[Any]) -> np.ndarray:
        """Return the values as floats, ``nan`` for missing."""
        out = np.empty(len(values))
        for i, v in enumerate(values):
            if self._role in _SIZE_ROLES:
                v = _size(v, self._role)
            out[i] = np.nan if v is None else float(v)
        return out

    def codes(self, values: Sequence[Any]) -> np.ndarray:
        """Return the integer code of each value.

        Args:
            values: Record values of this field.

        Returns:
            An integer array of codes in ``[0, levels)``.
        """
        if self._symbols is not None:
            other = len(self._symbols)
            return np.array(
                [
                    self._missing if v is None else self._symbols.get(v, other)
                    for v in values
                ],
                dtype=np.int64,
            )
        numbers = self._numbers(values)
        out = np.searchsorted(self._edges, numbers, side="right").astype(np.int64)
        out[np.isnan(numbers)] = self._missing
        return out


@dataclass(frozen=True)
class _Config:
    max_bins: int
    max_symbols: int


def _mutual_information(a: np.ndarray, na: int, b: np.ndarray, nb: int) -> float:
    """Return the plug-in mutual information of two code arrays, in nats."""
    joint = np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb).astype(float)
    joint /= joint.sum()
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    hit = joint > 0.0
    ratio = joint[hit] / (pa @ pb)[hit]
    return float(max(np.sum(joint[hit] * np.log(ratio)), 0.0))


def _mi_matrix(codes: np.ndarray, levels: Sequence[int]) -> np.ndarray:
    """Return the symmetric pairwise MI matrix of an ``(n, d)`` code array."""
    d = codes.shape[1]
    out = np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1, d):
            out[i, j] = out[j, i] = _mutual_information(
                codes[:, i], levels[i], codes[:, j], levels[j]
            )
    return out


@dataclass(frozen=True)
class DependencePair:
    """Evidence for one pair of fields.

    Attributes:
        field_a: First field (earlier in the structure's order).
        field_b: Second field.
        empirical: MI between the fields in the data, nats.
        model_mi: MI the fitted model implies, nats.
        gap: ``empirical - model_mi``.
        floor: Noise floor of the gap.
        flagged: True if the gap exceeds the floor and ``min_gap``.
    """

    field_a: str
    field_b: str
    empirical: float
    model_mi: float
    gap: float
    floor: float
    flagged: bool


@dataclass(frozen=True, eq=False)
class ResidualDependence:
    """Residual dependence between the fields of one fitted structure.

    The matrices are ``(d, d)``, symmetric, with a zero diagonal, in the order of
    ``fields``.

    Attributes:
        fields: Field names.
        empirical: Empirical MI per pair, nats.
        model_mi: Model-implied MI per pair, nats.
        floor: Noise floor of the gap per pair, nats.
        reduction: How each field was discretized (for example ``"bins:5"``).
        seed: Seed that fixed the fit and the model samples.
        num_obs: Number of rows.
        reps: Number of model samples behind ``model_mi`` and ``floor``.
        noise_z: Standard deviations in the floor.
        min_gap: Smallest flagged gap, nats.
    """

    fields: Tuple[str, ...]
    empirical: np.ndarray
    model_mi: np.ndarray
    floor: np.ndarray
    reduction: Dict[str, str]
    seed: int
    num_obs: int
    reps: int
    noise_z: float
    min_gap: float

    @property
    def gap(self) -> np.ndarray:
        """Return the gap matrix ``empirical - model_mi`` (zero diagonal)."""
        return np.asarray(self.empirical - self.model_mi)

    @property
    def pairs(self) -> Tuple[DependencePair, ...]:
        """Return every pair of fields, largest gap first."""
        gap = self.gap
        out: List[DependencePair] = []
        for i, a in enumerate(self.fields):
            for j in range(i + 1, len(self.fields)):
                g = float(gap[i, j])
                f = float(self.floor[i, j])
                out.append(
                    DependencePair(
                        a,
                        self.fields[j],
                        float(self.empirical[i, j]),
                        float(self.model_mi[i, j]),
                        g,
                        f,
                        bool(g > f and g > self.min_gap),
                    )
                )
        return tuple(sorted(out, key=lambda p: p.gap, reverse=True))

    @property
    def flagged(self) -> Tuple[DependencePair, ...]:
        """Return the pairs whose gap is above the floor, largest gap first."""
        return tuple(p for p in self.pairs if p.flagged)

    def to_frame(self) -> pd.DataFrame:
        """Return a tidy table with one row per pair, largest gap first.

        Returns:
            Columns: ``field_a``, ``field_b``, ``empirical_mi``, ``model_mi``,
            ``gap``, ``floor``, ``flagged``.
        """
        return pd.DataFrame(
            [
                {
                    "field_a": p.field_a,
                    "field_b": p.field_b,
                    "empirical_mi": p.empirical,
                    "model_mi": p.model_mi,
                    "gap": p.gap,
                    "floor": p.floor,
                    "flagged": p.flagged,
                }
                for p in self.pairs
            ],
            columns=[
                "field_a",
                "field_b",
                "empirical_mi",
                "model_mi",
                "gap",
                "floor",
                "flagged",
            ],
        )

    def plot(
        self, labels: Optional[Sequence[str]] = None, title: Optional[str] = None
    ) -> Any:
        """Draw the gap matrix as a heatmap (needs the ``viz`` extra).

        Flagged pairs are marked with ``*``.

        Args:
            labels: Names to show instead of the field names, for example
                aliases. One per field.
            title: Figure title.

        Returns:
            The matplotlib ``Figure``.

        Raises:
            ImportError: If matplotlib is not installed.
            ValueError: If ``labels`` does not have one entry per field.
        """
        names = list(labels) if labels is not None else list(self.fields)
        if len(names) != len(self.fields):
            raise ValueError(f"labels needs {len(self.fields)} entries.")
        plt = require_matplotlib("ResidualDependence.plot")
        gap = self.gap
        d = len(names)
        fig, ax = plt.subplots(figsize=(0.9 * d + 2.5, 0.8 * d + 1.5))
        top = max(float(gap.max()), float(self.floor.max()), 1e-9)
        image = ax.imshow(
            gap, cmap="viridis", vmin=min(0.0, float(gap.min())), vmax=top
        )
        ax.set_xticks(range(d), labels=names, rotation=45, ha="right")
        ax.set_yticks(range(d), labels=names)
        for p in self.flagged:
            for r, c in (
                (self.fields.index(p.field_a), self.fields.index(p.field_b)),
                (self.fields.index(p.field_b), self.fields.index(p.field_a)),
            ):
                ax.text(c, r, "*", ha="center", va="center", color="white")
        fig.colorbar(image, ax=ax, label="gap (nats)")
        ax.set_title(title or "Residual dependence (empirical - model MI)")
        fig.tight_layout()
        return fig


def _check_args(
    reps: int, max_bins: int, max_symbols: int, noise_z: float, min_gap: float
) -> None:
    if reps < 2:
        raise ValueError("reps must be at least 2 to estimate a noise floor.")
    if max_bins < 2 or max_symbols < 2:
        raise ValueError("max_bins and max_symbols must be at least 2.")
    if noise_z < 0 or min_gap < 0 or not math.isfinite(noise_z + min_gap):
        raise ValueError("noise_z and min_gap must be finite and non-negative.")


def residual_dependence(
    table: Table,
    schema: Schema,
    node: Node,
    *,
    model: Optional[Any] = None,
    reps: int = REPS,
    max_bins: int = MAX_BINS,
    max_symbols: int = MAX_SYMBOLS,
    noise_z: float = NOISE_Z,
    min_gap: float = MIN_GAP,
    max_its: int = 50,
    seed: Optional[int] = None,
) -> ResidualDependence:
    """Compare empirical and model-implied pairwise MI for a structure.

    Args:
        table: The loaded table.
        schema: The schema.
        node: ``Composite`` or ``Mixture(Composite)`` with at least two fields.
        model: A model already fitted for ``node`` (for example by the search).
            If ``None``, ``build_estimator(schema, node)`` is fitted to all rows.
        reps: Number of model samples (each of ``len(table)`` rows), at least 2.
        max_bins: Most bins for a numeric field, at least 2.
        max_symbols: Most symbols for a categorical field, at least 2.
        noise_z: Standard deviations of the model-implied MI in the floor.
        min_gap: Smallest gap, in nats, that is flagged.
        max_its: Maximum optimizer iterations when fitting.
        seed: Seed for the fit and the model samples. ``None`` draws one; the
            seed used is on the result. The same seed gives the same result.

    Returns:
        The residual dependence.

    Raises:
        StructureError: If the node is not ``Composite`` or ``Mixture(Composite)``,
            is invalid for the schema, or has fewer than two fields.
        ValueError: If an argument is out of range, there are fewer than two
            rows, or ``model`` does not sample one value per field.
    """
    _check_args(reps, max_bins, max_symbols, noise_z, min_gap)
    composite_of(node, "Residual dependence supports")
    names = node_fields(schema, node)
    if len(names) < 2:
        raise StructureError("Residual dependence needs at least two fields.")
    records = node_records(table, schema, node)
    n = len(records)
    if n < 2:
        raise ValueError("Residual dependence needs at least two rows.")
    used = resolve_seed(seed)
    rng = RandomState(used)

    if model is None:
        model = optimize(
            records,
            build_estimator(schema, node),
            max_its=max_its,
            rng=RandomState(rng.randint(maxrandint)),
            verbose=False,
        )
    cfg = _Config(max_bins, max_symbols)
    columns = list(zip(*records))
    reducers = [_Reducer(schema[name], col, cfg) for name, col in zip(names, columns)]
    levels = [r.levels for r in reducers]
    empirical = _mi_matrix(
        np.column_stack([r.codes(c) for r, c in zip(reducers, columns)]), levels
    )

    draws = []
    for _ in range(reps):
        sample = model.sampler(seed=rng.randint(maxrandint)).sample(size=n)
        cols = list(zip(*sample))
        if len(cols) != len(names):
            raise ValueError(
                f"The model samples {len(cols)} values per row, not {len(names)}."
            )
        codes = np.column_stack([r.codes(c) for r, c in zip(reducers, cols)])
        draws.append(_mi_matrix(codes, levels))
    stack = np.stack(draws)
    return ResidualDependence(
        fields=names,
        empirical=empirical,
        model_mi=stack.mean(axis=0),
        floor=noise_z * stack.std(axis=0, ddof=1),
        reduction={name: r.description for name, r in zip(names, reducers)},
        seed=used,
        num_obs=n,
        reps=reps,
        noise_z=noise_z,
        min_gap=min_gap,
    )
