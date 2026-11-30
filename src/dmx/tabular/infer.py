"""Infer a :class:`~dmx.tabular.schema.Schema` from a pandas DataFrame.

This generalizes the scalar heuristics in ``dmx.utils.automatic.DatumNode``
(integer vs. float, negative values, strings, missing values) to DataFrame
columns, and adds cardinality, skew, delimiter, ID and datetime detection.

All heuristics live in this module and every threshold is a field of
:class:`InferenceConfig`. Per column, the first matching rule wins:

1. **All missing** -> ``ignored``.
2. **Constant** (one distinct non-missing value) -> ``ignored``.
3. **Bool dtype** -> ``binary``.
4. **Datetime dtype**, or year-first date strings (``YYYY-MM-DD``,
   optionally with a time) that parse in at least ``datetime_min_fraction`` of
   values -> ``datetime``.
5. **Python lists or tuples** -> ``sequence``; **sets** -> ``set``.
6. **Integer-valued numbers** (floats count when all are whole):

   * two distinct values -> ``binary``;
   * ``unique / non-missing >= id_unique_ratio`` and at least ``id_min_rows``
     non-missing rows -> ``id``;
   * negative values -> ``continuous``;
   * at most ``categorical_max_cardinality`` distinct values -> ``categorical``
     (integer cardinality vs. range: few distinct codes);
   * otherwise -> ``count``.

7. **Other numbers** -> ``positive_continuous`` if every value is above zero
   and the absolute sample skewness is at least ``skew_threshold``, else
   ``continuous``.
8. **Strings**:

   * two distinct values -> ``binary``;
   * at least ``literal_min_fraction`` of values parse as list literals such
     as ``"['a', 'b']"`` -> ``set`` or ``sequence`` as below (``ignored`` when
     the items are themselves lists);
   * mean whitespace tokens per value at least ``text_min_tokens`` ->
     ``text_bag``;
   * one of ``delimiters`` splits at least ``delimiter_min_fraction`` of values
     into two or more parts -> ``set`` if items rarely repeat inside a value
     (fraction of rows with no repeats at least ``set_unique_fraction``), else
     ``sequence``;
   * ID ratio as above -> ``id``;
   * otherwise -> ``categorical``.

9. Anything else -> ``ignored``.

The ``group_key`` and ``label`` roles are never inferred; assign them with
``Schema.set_role``. Each field gets ``options["reason"]`` (a short sentence
for the agent to show), ``options["missing_rate"]``, and, for delimited strings,
``options["delimiter"]``. Binary, categorical and count integer columns also
get ``options["min_val"]`` and ``options["max_val"]``, which
``dmx.tabular.families`` uses to decide which candidate families apply.
Fields with missing values are ``optional``.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import Any, Optional, Tuple, cast

import numpy as np
import pandas as pd

from dmx.tabular.listparse import is_nested, parse_literal_list
from dmx.tabular.schema import FieldSpec, Role, Schema

_DATE_LIKE = re.compile(r"^\s*\d{4}[-/.]\d{1,2}[-/.]\d{1,2}")


@dataclass(frozen=True)
class InferenceConfig:
    """Thresholds for :func:`infer_schema`. See the module docstring.

    Attributes:
        id_unique_ratio: Distinct/non-missing ratio at or above which an
            integer or string column is an ID.
        id_min_rows: Minimum non-missing rows before a column can be an ID.
        categorical_max_cardinality: Largest distinct count for an integer
            column to be categorical rather than count.
        skew_threshold: Absolute skewness at which positive floats are
            ``positive_continuous``.
        text_min_tokens: Mean whitespace tokens per string for ``text_bag``.
        delimiters: Delimiters tried for list-like strings, in order.
        delimiter_min_fraction: Fraction of strings a delimiter must split.
        set_unique_fraction: Fraction of delimited rows without repeated items
            for the column to be a ``set`` rather than a ``sequence``.
        datetime_min_fraction: Fraction of strings that must parse as dates.
        literal_min_fraction: Fraction of strings that must parse as list
            literals such as ``"['a', 'b']"``.
    """

    id_unique_ratio: float = 0.9
    id_min_rows: int = 20
    categorical_max_cardinality: int = 10
    skew_threshold: float = 1.0
    text_min_tokens: float = 5.0
    delimiters: Tuple[str, ...] = (",", ";", "|", "\t")
    delimiter_min_fraction: float = 0.5
    set_unique_fraction: float = 0.95
    datetime_min_fraction: float = 0.9
    literal_min_fraction: float = 0.9


def _spec(
    name: str,
    role: Role,
    reason: str,
    missing_rate: float,
    **extra: Any,
) -> FieldSpec:
    options = {"reason": reason, "missing_rate": missing_rate, **extra}
    return FieldSpec(name=name, role=role, optional=missing_rate > 0.0, options=options)


def _parse_datetimes(values: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(values, errors="coerce", format="mixed")


def _is_datetime_strings(values: pd.Series, cfg: InferenceConfig) -> bool:
    shaped = values.str.match(_DATE_LIKE)
    if shaped.mean() < cfg.datetime_min_fraction:
        return False
    return bool(_parse_datetimes(values).notna().mean() >= cfg.datetime_min_fraction)


def _split_strings(
    values: pd.Series, cfg: InferenceConfig
) -> Optional[Tuple[str, bool]]:
    """Return ``(delimiter, items_are_unique)`` for list-like strings."""
    for delim in cfg.delimiters:
        parts = values.str.split(delim)
        sizes = parts.str.len()
        if (sizes >= 2).mean() >= cfg.delimiter_min_fraction:
            multi = parts[sizes >= 2]
            unique = multi.map(lambda p: len({s.strip() for s in p}) == len(p)).mean()
            return delim, bool(unique >= cfg.set_unique_fraction)
    return None


def _literal_lists(
    name: str, values: pd.Series, rate: float, cfg: InferenceConfig
) -> Optional[FieldSpec]:
    """Detect cells holding list literals such as ``"['a', 'b']"``."""
    parsed = [parse_literal_list(v) for v in values]
    ok = [p for p in parsed if p is not None]
    if len(ok) / len(parsed) < cfg.literal_min_fraction:
        return None
    if any(is_nested(p) for p in ok):
        return _spec(
            name,
            Role.IGNORED,
            "list literals whose items are themselves lists; modeling nested "
            "items is not supported yet",
            rate,
        )
    unique = np.mean([len(set(p)) == len(p) for p in ok])
    kind = Role.SET if unique >= cfg.set_unique_fraction else Role.SEQUENCE
    why = "without" if kind is Role.SET else "with"
    return _spec(
        name,
        kind,
        f"list literals, items {why} repeats inside a value",
        rate,
        format="literal",
    )


# pylint: disable-next=too-many-return-statements
def _infer_numeric(
    name: str, values: pd.Series, rate: float, cfg: InferenceConfig
) -> FieldSpec:
    arr = values.to_numpy(dtype=float)
    finite = arr[np.isfinite(arr)]
    n, n_unique = len(values), int(values.nunique())
    if (
        len(finite)
        and bool(np.all(np.floor(finite) == finite))
        and len(finite) == len(arr)
    ):
        bounds = {"min_val": int(arr.min()), "max_val": int(arr.max())}
        if n_unique == 2:
            return _spec(
                name, Role.BINARY, "two distinct integer values", rate, **bounds
            )
        if n >= cfg.id_min_rows and n_unique / n >= cfg.id_unique_ratio:
            return _spec(
                name,
                Role.ID,
                f"integers with {n_unique} distinct values in {n} rows "
                f"(ratio {n_unique / n:.2f} >= {cfg.id_unique_ratio})",
                rate,
            )
        if arr.min() < 0:
            return _spec(name, Role.CONTINUOUS, "integers with negative values", rate)
        if n_unique <= cfg.categorical_max_cardinality:
            return _spec(
                name,
                Role.CATEGORICAL,
                f"non-negative integers with only {n_unique} distinct values",
                rate,
                **bounds,
            )
        return _spec(
            name,
            Role.COUNT,
            f"non-negative integers with {n_unique} distinct values",
            rate,
            **bounds,
        )
    if len(finite) > 2 and float(finite.min()) > 0.0:
        skew = float(cast(float, pd.Series(finite).skew()))
        if abs(skew) >= cfg.skew_threshold:
            return _spec(
                name,
                Role.POSITIVE_CONTINUOUS,
                f"all values > 0 and skewed (skew {skew:.2f})",
                rate,
            )
    return _spec(name, Role.CONTINUOUS, "real-valued numbers", rate)


# pylint: disable-next=too-many-return-statements
def _infer_strings(
    name: str, values: pd.Series, rate: float, cfg: InferenceConfig
) -> FieldSpec:
    n, n_unique = len(values), int(values.nunique())
    if n_unique == 2:
        return _spec(name, Role.BINARY, "two distinct string values", rate)
    literal = _literal_lists(name, values, rate, cfg)
    if literal is not None:
        return literal
    tokens = float(values.str.split().str.len().mean())
    if tokens >= cfg.text_min_tokens:
        return _spec(
            name,
            Role.TEXT_BAG,
            f"free text with {tokens:.1f} words per value on average",
            rate,
        )
    if _is_datetime_strings(values, cfg):
        return _spec(name, Role.DATETIME, "strings that parse as datetimes", rate)
    split = _split_strings(values, cfg)
    if split is not None:
        delim, unique = split
        kind = Role.SET if unique else Role.SEQUENCE
        why = "without" if unique else "with"
        return _spec(
            name,
            kind,
            f"strings delimited by {delim!r}, items {why} repeats inside a value",
            rate,
            delimiter=delim,
        )
    if n >= cfg.id_min_rows and n_unique / n >= cfg.id_unique_ratio:
        return _spec(
            name,
            Role.ID,
            f"strings with {n_unique} distinct values in {n} rows "
            f"(ratio {n_unique / n:.2f} >= {cfg.id_unique_ratio})",
            rate,
        )
    return _spec(
        name, Role.CATEGORICAL, f"strings with {n_unique} distinct values", rate
    )


# pylint: disable-next=too-many-return-statements
def _infer_column(name: str, col: pd.Series, cfg: InferenceConfig) -> FieldSpec:
    rate = float(col.isna().mean()) if len(col) else 1.0
    values = col.dropna()
    if values.empty:
        return _spec(name, Role.IGNORED, "every value is missing", rate)
    if int(values.astype(str).nunique()) == 1:
        return _spec(name, Role.IGNORED, "constant: a single distinct value", rate)
    if pd.api.types.is_bool_dtype(values):
        return _spec(name, Role.BINARY, "boolean dtype", rate)
    if pd.api.types.is_datetime64_any_dtype(values):
        return _spec(name, Role.DATETIME, "datetime dtype", rate)
    if pd.api.types.is_numeric_dtype(values):
        return _infer_numeric(name, values, rate, cfg)
    if isinstance(col.dtype, pd.CategoricalDtype):
        values = values.astype(str)
    kinds = {type(v) for v in values}
    if kinds <= {list, tuple}:
        return _spec(name, Role.SEQUENCE, "Python lists or tuples", rate)
    if kinds <= {set, frozenset}:
        return _spec(name, Role.SET, "Python sets", rate)
    if kinds <= {str}:
        return _infer_strings(name, values, rate, cfg)
    return _spec(name, Role.IGNORED, "mixed or unsupported value types", rate)


def infer_schema(df: pd.DataFrame, config: Optional[InferenceConfig] = None) -> Schema:
    """Infer a schema (roles, optional flags, reasons) from a DataFrame.

    Families and candidates are left unset; see
    :class:`~dmx.tabular.schema.FieldSpec`. Edit the result with the
    ``Schema`` helpers.

    Args:
        df: The table. Column names are converted with ``str``.
        config: Thresholds; defaults to ``InferenceConfig()``.

    Returns:
        A schema with one field per column, in column order. Every field has
        ``options["reason"]`` and ``options["missing_rate"]``.

    Raises:
        SchemaError: If column names are empty or collide after ``str``.
    """
    cfg = config or InferenceConfig()
    return Schema(_infer_column(str(c), df[c], cfg) for c in df.columns)
