"""Convert one table column into the record values a family consumes.

The value each family expects is listed in :mod:`dmx.tabular.families`. This
module produces it directly from the raw column. There is no encoding step and
nothing is one-hot encoded: categories stay as labels, counts as integers,
list-like cells as lists, text as token bags or sequences.

Rules by role and family:

* **Missing** cells (``None``, NaN, NaT, ``pd.NA``) become ``None``. A field
  with missing cells must have ``optional=True``.
* **Real-valued families** get ``float``; ``LogGaussian``, ``Gamma`` and
  ``Exponential`` need values above 0.
* **Integer families** (``Poisson``, ``Geometric``, ``Binomial``,
  ``IntegerCategorical``) get ``int`` and need whole numbers (``Poisson`` and
  ``Binomial`` at least 0, ``Geometric`` at least 1). A binary ``Binomial``
  field needs bools or 0/1.
* **Categorical** keeps the label; whole-valued floats become ``int``.
* **Text** (``text_bag``, ``text_sequence``): a string is split on
  ``options["delimiter"]`` (default: whitespace) and lower-cased unless
  ``options["lowercase"]`` is false. ``Multinomial`` gets ``(token, count)``
  pairs; ``Sequence`` and ``MarkovChain`` get the token list.
* **Set and sequence** fields: a list literal such as ``"['a', 'b']"`` is
  parsed, otherwise the string is split on ``options["delimiter"]`` (default
  ``","``) and stripped. Set families drop repeated items. Nested items become
  tuples.
* **Datetime**: ``options["part"]`` picks one number per row. ``timestamp``
  (days since 1970-01-01, a float) is the default for ``Gaussian``;
  ``year``, ``month``, ``day``, ``dayofweek``, ``dayofyear`` and ``hour`` are
  integers, and ``dayofweek`` is the default for the categorical families.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Callable, List, Optional, Sequence, cast

import numpy as np
import pandas as pd

from dmx.tabular.listparse import looks_like_literal, parse_literal_list
from dmx.tabular.schema import FieldSpec, Role


class TableError(ValueError):
    """Raised when a table cannot be loaded or converted under a schema."""


DATETIME_PARTS = ("timestamp", "year", "month", "day", "dayofweek", "dayofyear", "hour")

_REAL = {"Gaussian", "LogGaussian", "Gamma", "Exponential"}
_POSITIVE = {"LogGaussian", "Gamma", "Exponential"}
_INT_MIN = {"Poisson": 0, "Binomial": 0, "Geometric": 1, "IntegerCategorical": None}
_INT_ITEMS = {"IntegerMultinomial", "IntegerBernoulliSet", "IntegerHiddenMarkovModel"}
_SETS = {"BernoulliSet", "IntegerBernoulliSet"}
_LISTS = {
    "Sequence",
    "MarkovChain",
    "HiddenMarkovModel",
    "IntegerHiddenMarkovModel",
} | _SETS
_BAGS = {"Multinomial", "IntegerMultinomial"}


def _native(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _to_int(value: Any) -> int:
    value = _native(value)
    if isinstance(value, str):
        value = float(value.strip())
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{value!r} is not a whole number")
    return int(value)


def _label(value: Any) -> Any:
    value = _native(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return tuple(value)
    return value


def _real_converter(family: str) -> Callable[[Any], float]:
    def conv(value: Any) -> float:
        out = float(_native(value))
        if family in _POSITIVE and (math.isnan(out) or out <= 0.0):
            raise ValueError(f"{family} needs values above 0, got {out}")
        return out

    return conv


def _int_converter(spec: FieldSpec, family: str) -> Callable[[Any], int]:
    low = _INT_MIN[family]
    binary = family == "Binomial" and spec.role is Role.BINARY

    def conv(value: Any) -> int:
        try:
            out = _to_int(value)
        except ValueError:
            if not binary:
                raise
            out = -1  # not numeric: report with the binary message below
        if binary and out not in (0, 1):
            raise ValueError(
                f"a binary Binomial field needs bool or 0/1 values, got {value!r}; "
                "use the Categorical family for other labels"
            )
        if low is not None and out < low:
            raise ValueError(f"{family} needs values of at least {low}, got {out}")
        return out

    return conv


def _tokens(value: Any, spec: FieldSpec) -> List[Any]:
    if isinstance(value, (list, tuple, set, frozenset, np.ndarray)):
        return [str(_native(v)) for v in value]
    text = str(value)
    if spec.options.get("lowercase", True):
        text = text.lower()
    delim = spec.options.get("delimiter")
    parts = text.split(delim) if delim else text.split()
    return [p.strip() for p in parts if p.strip()]


def _items(value: Any, spec: FieldSpec) -> List[Any]:
    if isinstance(value, (list, tuple, set, frozenset, np.ndarray)):
        return [_label(v) for v in value]
    text = str(value)
    if looks_like_literal(text):
        parsed = parse_literal_list(text)
        if parsed is None:
            raise ValueError(f"cannot parse list literal {text[:40]!r}")
        return parsed
    delim = spec.options.get("delimiter", ",")
    return [p.strip() for p in text.split(delim) if p.strip()]


def _list_converter(spec: FieldSpec, family: str) -> Callable[[Any], Any]:
    text_role = spec.role in (Role.TEXT_BAG, Role.TEXT_SEQUENCE)
    ints = family in _INT_ITEMS
    dedupe = family in _SETS
    bag = family in _BAGS

    def conv(value: Any) -> Any:
        items = _tokens(value, spec) if text_role else _items(value, spec)
        if ints:
            items = [_to_int(v) for v in items]
        if dedupe:
            items = list(dict.fromkeys(items))
        if bag:
            return list(Counter(items).items())
        return items

    return conv


def _datetime_values(col: pd.Series, spec: FieldSpec, family: str) -> pd.Series:
    """Return one number per non-missing row for the chosen datetime part."""
    part = spec.options.get("part")
    if part is None:
        part = "timestamp" if family == "Gaussian" else "dayofweek"
    if part not in DATETIME_PARTS:
        raise TableError(
            f"Field {spec.name!r}: unknown datetime part {part!r}. "
            f"Valid parts: {', '.join(DATETIME_PARTS)}."
        )
    if part == "timestamp" and family != "Gaussian":
        raise TableError(
            f"Field {spec.name!r}: part 'timestamp' is a float; use the Gaussian "
            f"family, or pick a calendar part for {family}."
        )
    try:
        stamps = pd.to_datetime(col, errors="raise", format="mixed")
    except (ValueError, TypeError) as exc:
        raise TableError(
            f"Field {spec.name!r}: cannot parse datetimes ({exc})."
        ) from None
    if stamps.dt.tz is not None:
        stamps = stamps.dt.tz_convert(None)
    if part == "timestamp":
        return (stamps - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
    return cast(pd.Series, getattr(stamps.dt, part).astype(int))


def field_values(col: pd.Series, spec: FieldSpec, family: str) -> List[Any]:
    """Convert a column to the record values for one field.

    Args:
        col: The raw column.
        spec: The field, whose ``options`` steer the conversion.
        family: The family the field will be modeled with.

    Returns:
        One value per row, ``None`` where the cell is missing.

    Raises:
        TableError: If a field has missing cells but is not optional, a cell
            cannot be converted, or the family cannot consume this kind of
            field.
    """
    missing = col.isna().to_numpy()
    if missing.any() and not spec.optional:
        raise TableError(
            f"Field {spec.name!r} has {int(missing.sum())} missing values but "
            "optional is False. Mark the field optional."
        )
    present = col[~missing]
    if spec.role is Role.DATETIME:
        values = _datetime_values(present, spec, family)
        converted: Sequence[Any] = values.tolist() if len(values) else []
    else:
        conv = _converter(spec, family)
        converted = []
        for row, value in zip(present.index, present):
            try:
                converted.append(conv(value))
            except (TypeError, ValueError) as exc:
                raise TableError(
                    f"Field {spec.name!r} (role {spec.role.value}, family "
                    f"{family}), row {row!r}: {exc}."
                ) from None
    out: List[Optional[Any]] = [None] * len(col)
    it = iter(converted)
    for i in np.flatnonzero(~missing):
        out[i] = next(it)
    return out


def _converter(spec: FieldSpec, family: str) -> Callable[[Any], Any]:
    if family in _REAL:
        return _real_converter(family)
    if family in _INT_MIN:
        return _int_converter(spec, family)
    if family == "Categorical":
        return _label
    if family in _BAGS or family in _LISTS:
        return _list_converter(spec, family)
    raise TableError(
        f"Field {spec.name!r}: no record conversion for family {family!r}."
    )
