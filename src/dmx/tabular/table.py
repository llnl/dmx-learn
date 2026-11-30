"""Load tabular data and turn it into the records dmx estimators consume."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import pandas as pd

from dmx.tabular.families import effective_family, modeled_fields
from dmx.tabular.infer import InferenceConfig, infer_schema
from dmx.tabular.records import TableError, field_values
from dmx.tabular.schema import Schema

_READERS = {
    ".csv": ("read_csv", {}),
    ".tsv": ("read_csv", {"sep": "\t"}),
    ".parquet": ("read_parquet", {}),
    ".pq": ("read_parquet", {}),
}
_COMPRESSION = (".gz", ".bz2", ".zip", ".xz", ".zst")


class Table:
    """A table of raw columns plus conversion to dmx records.

    Attributes:
        df: The underlying DataFrame (not copied).
        source: The file the table was read from, if any.
    """

    def __init__(self, df: pd.DataFrame, source: Optional[str] = None) -> None:
        """Wrap a DataFrame.

        Args:
            df: The data. Column names must be unique after ``str``.
            source: Where the data came from, for messages.

        Raises:
            TableError: If two columns have the same name.
        """
        names = [str(c) for c in df.columns]
        if len(set(names)) != len(names):
            raise TableError(f"Duplicate column names: {sorted(names)}.")
        self.df = df
        self.source = source
        self._columns = dict(zip(names, df.columns))

    def __len__(self) -> int:
        """Return the number of rows."""
        return len(self.df)

    @property
    def columns(self) -> Tuple[str, ...]:
        """Column names as strings, in table order."""
        return tuple(self._columns)

    def column(self, name: str) -> pd.Series:
        """Return a raw column, for example a group key.

        Args:
            name: Column name.

        Returns:
            The column.

        Raises:
            TableError: If there is no such column.
        """
        if name not in self._columns:
            raise TableError(
                f"No column named {name!r}. Columns: {list(self._columns)}."
            )
        return self.df[self._columns[name]]

    def infer_schema(self, config: Optional[InferenceConfig] = None) -> Schema:
        """Infer a schema for this table; see :func:`infer_schema`.

        Args:
            config: Inference thresholds.

        Returns:
            The inferred schema.
        """
        return infer_schema(self.df, config)

    def to_records(self, schema: Schema) -> List[Tuple[Any, ...]]:
        """Build the records dmx estimators consume.

        Each record is a tuple with one value per modeled field, in schema
        order (``modeled_fields(schema)``). Ignored fields, and ``id`` and
        ``group_key`` fields left on the ``Ignored`` family, are dropped. Fields
        absent from the schema are not used. Missing cells are ``None``.

        Args:
            schema: Describes each field's role, family and options. Unset
                families use the role's default.

        Returns:
            One tuple per row.

        Raises:
            TableError: If the schema has no modeled fields, names a column
                the table lacks, or a cell cannot be converted.
        """
        fields = modeled_fields(schema)
        if not fields:
            raise TableError("The schema has no modeled fields.")
        absent = [f.name for f in fields if f.name not in self._columns]
        if absent:
            raise TableError(
                f"Schema fields {absent} are not columns of the table. "
                f"Columns: {list(self._columns)}."
            )
        cols = [
            field_values(self.column(f.name), f, effective_family(f)) for f in fields
        ]
        return list(zip(*cols))


def load_table(
    source: Union[str, "os.PathLike[str]", pd.DataFrame, Table], **read_kwargs: Any
) -> Table:
    """Load a table from a file, DataFrame or existing ``Table``.

    CSV, TSV and parquet files are read through pandas (``.gz`` and other
    compressed variants of CSV and TSV work too). Parquet needs ``pyarrow`` or
    ``fastparquet`` installed.

    Args:
        source: A path, a DataFrame, or a ``Table`` (returned unchanged).
        **read_kwargs: Passed to the pandas reader, for a path only.

    Returns:
        The table.

    Raises:
        TableError: If the file type is not supported or the path is missing.
    """
    if isinstance(source, Table):
        return source
    if isinstance(source, pd.DataFrame):
        if read_kwargs:
            raise TableError("Reader options apply to file paths, not DataFrames.")
        return Table(source)
    path = Path(source)
    if not path.is_file():
        raise TableError(f"No such file: {str(path)!r}.")
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] in _COMPRESSION:
        suffixes = suffixes[:-1]
    kind = suffixes[-1] if suffixes else ""
    if kind not in _READERS:
        raise TableError(
            f"Unsupported file type {kind or path.name!r}. "
            f"Supported: {', '.join(_READERS)}."
        )
    reader, defaults = _READERS[kind]
    df = getattr(pd, reader)(path, **{**defaults, **read_kwargs})
    return Table(df, source=str(path))
