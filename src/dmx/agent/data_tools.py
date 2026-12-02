"""Data tools: load a table, profile it, propose and edit its schema (#222).

The tools keep everything in the session store (:class:`SessionStore`): a loaded
table becomes a dataset, and every schema (proposed or edited) is stored under
its content hash, so edits persist across a server restart. Results pass
through the registry's privacy filter like any other tool, and the profile
also leaves out values the filter would redact (category values of sensitive,
ID, and high-cardinality fields; extremes of sensitive numeric fields).

``load_table`` reads only inside the allowed data roots (by default the
working directory), so the client cannot point it at arbitrary files.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from dmx.agent.privacy_filter import DEFAULT_MAX_CATEGORY_VALUES
from dmx.agent.registry import Tool, ToolError, ToolRegistry, ToolResult
from dmx.agent.store import SessionStore, StoreError
from dmx.tabular import (
    FieldSpec,
    Role,
    Schema,
    SchemaError,
    TableError,
    available_candidates,
    default_family,
    infer_schema,
    load_table,
)
from dmx.tabular.listparse import parse_literal_list

_EDIT_KEYS = ("role", "family", "candidates", "sensitive", "optional", "ignore", "drop")
_LIST_ROLES = (Role.SET, Role.SEQUENCE, Role.TEXT_BAG, Role.TEXT_SEQUENCE)


def _native(value: Any) -> Any:
    """Convert numpy scalars to Python and NaN or infinity to ``None``."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def guard(
    fn: Callable[[Mapping[str, Any]], ToolResult]
) -> Callable[[Mapping[str, Any]], ToolResult]:
    """Wrap a handler so library errors become :class:`ToolError`.

    Args:
        fn: Tool handler.

    Returns:
        The wrapped handler.
    """

    def run(args: Mapping[str, Any]) -> ToolResult:
        try:
            return fn(args)
        except (
            TableError,
            SchemaError,
            StoreError,
            ValueError,
            OSError,
            ImportError,
        ) as exc:
            raise ToolError(str(exc)) from exc

    return run


def _field_dict(spec: FieldSpec) -> Dict[str, Any]:
    return {
        "name": spec.name,
        "role": spec.role.value,
        "family": spec.family,
        "default_family": default_family(spec.role),
        "candidates": list(spec.candidates or available_candidates(spec)),
        "optional": spec.optional,
        "sensitive": spec.sensitive,
        "reason": spec.options.get("reason"),
        "missing_rate": _native(spec.options.get("missing_rate")),
        "options": {
            k: _native(v)
            for k, v in spec.options.items()
            if k not in ("reason", "missing_rate")
        },
    }


def _schema_dict(schema_id: str, schema: Schema) -> Dict[str, Any]:
    return {
        "schema_id": schema_id,
        "fields": [_field_dict(spec) for spec in schema],
    }


# ---------------------------------------------------------------- profiling
def _lengths(col: pd.Series, spec: Optional[FieldSpec]) -> Optional[pd.Series]:
    """Per-cell item counts for list-like columns, or ``None``."""
    values = col.dropna()
    if values.empty:
        return None
    if all(isinstance(v, (list, tuple, set, frozenset)) for v in values):
        return values.map(len)
    if spec is None or spec.role not in _LIST_ROLES:
        return None
    delimiter = spec.options.get("delimiter")

    def count(cell: Any) -> float:
        text = str(cell)
        parsed = parse_literal_list(text)
        if parsed is not None:
            return len(parsed)
        if spec.role in (Role.TEXT_BAG, Role.TEXT_SEQUENCE):
            return len(text.split(delimiter) if delimiter else text.split())
        return len([p for p in text.split(delimiter or ",") if p.strip()])

    return values.map(count)


def _n_unique(values: pd.Series) -> int:
    try:
        return int(values.nunique())
    except TypeError:  # unhashable cells such as lists
        return int(values.astype(str).nunique())


def _profile_column(
    name: str,
    col: pd.Series,
    spec: Optional[FieldSpec],
    max_values: int,
) -> Dict[str, Any]:
    values = col.dropna()
    n_missing = int(len(col) - len(values))
    out: Dict[str, Any] = {
        "name": name,
        "dtype": str(col.dtype),
        "n_missing": n_missing,
        "missing_rate": _native(n_missing / len(col)) if len(col) else None,
        "n_unique": _n_unique(values) if len(values) else 0,
    }
    if spec is not None:
        out["role"] = spec.role.value
    protected = spec is not None and (spec.sensitive or spec.role is Role.ID)
    lengths = _lengths(col, spec)
    if lengths is not None:
        out["kind"] = "list"
        out["length"] = {
            "min": _native(lengths.min()),
            "mean": _native(lengths.mean()),
            "max": _native(lengths.max()),
        }
    elif pd.api.types.is_bool_dtype(values) or values.empty:
        out["kind"] = "boolean" if len(values) else "empty"
        if len(values):
            out["true_rate"] = _native(values.mean())
    elif pd.api.types.is_numeric_dtype(values):
        out["kind"] = "numeric"
        out["mean"] = _native(values.mean())
        out["std"] = _native(values.std())
        if protected:
            out["extremes_omitted"] = "field is sensitive or an ID"
        else:
            quant = values.quantile([0.25, 0.5, 0.75])
            out.update(
                min=_native(values.min()),
                q25=_native(quant.iloc[0]),
                median=_native(quant.iloc[1]),
                q75=_native(quant.iloc[2]),
                max=_native(values.max()),
            )
    elif pd.api.types.is_datetime64_any_dtype(values):
        out["kind"] = "datetime"
        if not protected:
            out["min"], out["max"] = str(values.min()), str(values.max())
    else:
        out["kind"] = "string"
        if protected:
            out["values_omitted"] = "field is sensitive or an ID"
        elif out["n_unique"] > max_values:
            out["values_omitted"] = f"more than {max_values} distinct values"
        else:
            counts = values.astype(str).value_counts()
            out["top_values"] = [
                {"value": str(v), "count": int(c)} for v, c in counts.items()
            ]
    return out


# -------------------------------------------------------------------- tools
def _resolve_path(path: str, roots: Sequence[Path]) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not any(resolved.is_relative_to(root) for root in roots):
        raise ToolError(
            f"{path!r} is outside the allowed data roots; start dmx-mcp with "
            "--data-root to allow another directory."
        )
    return resolved


def register_data_tools(
    registry: ToolRegistry,
    store: SessionStore,
    data_roots: Optional[Sequence[Union[str, Path]]] = None,
    max_category_values: int = DEFAULT_MAX_CATEGORY_VALUES,
) -> ToolRegistry:
    """Register the four data tools on a registry.

    The tools are ``load_table``, ``profile_table``, ``propose_schema``, and
    ``update_schema``.

    Args:
        registry: Registry to add the tools to.
        store: Session that holds datasets and schemas.
        data_roots: Directories ``load_table`` may read from. Defaults to the
            current working directory.
        max_category_values: Largest distinct count for which the profile lists
            category values.

    Returns:
        The same registry.
    """
    roots = [Path(r).expanduser().resolve() for r in (data_roots or [Path.cwd()])]

    def load(args: Mapping[str, Any]) -> ToolResult:
        path = _resolve_path(str(args["path"]), roots)
        table = load_table(path)
        entry = store.add_dataset(table, name=args.get("name"))
        return ToolResult(
            data={
                "dataset_id": entry.id,
                "name": entry.name,
                "n_rows": entry.n_rows,
                "n_columns": len(entry.columns),
                "columns": entry.columns,
            }
        )

    def profile(args: Mapping[str, Any]) -> ToolResult:
        table = store.load_dataset(str(args["dataset_id"]))
        schema = (
            store.load_schema(str(args["schema_id"])) if args.get("schema_id") else None
        )
        columns = [
            _profile_column(
                name,
                table.column(name),
                schema[name] if schema is not None and name in schema else None,
                max_category_values,
            )
            for name in table.columns
        ]
        return ToolResult(
            data={
                "dataset_id": args["dataset_id"],
                "schema_id": args.get("schema_id"),
                "n_rows": len(table),
                "columns": columns,
            }
        )

    def propose(args: Mapping[str, Any]) -> ToolResult:
        table = store.load_dataset(str(args["dataset_id"]))
        schema = infer_schema(table.df)
        data = _schema_dict(store.add_schema(schema), schema)
        data["dataset_id"] = args["dataset_id"]
        return ToolResult(data=data)

    def update(args: Mapping[str, Any]) -> ToolResult:
        schema = store.load_schema(str(args["schema_id"]))
        changes: List[str] = []
        for edit in args["edits"]:
            changes.extend(_apply_edit(schema, edit))
        data = _schema_dict(store.add_schema(schema), schema)
        data["parent_schema_id"] = args["schema_id"]
        data["changes"] = changes
        return ToolResult(data=data)

    str_t = {"type": "string"}
    registry.register(
        Tool(
            "load_table",
            "Load a CSV, TSV, or parquet file into the session and return its "
            "dataset_id and column names. Reads only inside the allowed data "
            "roots.",
            {
                "type": "object",
                "properties": {"path": str_t, "name": str_t},
                "required": ["path"],
                "additionalProperties": False,
            },
            guard(load),
        )
    )
    registry.register(
        Tool(
            "profile_table",
            "Summarize every column of a dataset: missingness, distinct counts, "
            "numeric summaries, category counts (small, non-sensitive fields "
            "only), and list lengths. Pass schema_id to use its roles and "
            "sensitive flags.",
            {
                "type": "object",
                "properties": {"dataset_id": str_t, "schema_id": str_t},
                "required": ["dataset_id"],
                "additionalProperties": False,
            },
            guard(profile),
        )
    )
    registry.register(
        Tool(
            "propose_schema",
            "Infer a schema for a dataset: a role per column with the reason, "
            "and the candidate model families. The schema is stored in the "
            "session; use update_schema to change it.",
            {
                "type": "object",
                "properties": {"dataset_id": str_t},
                "required": ["dataset_id"],
                "additionalProperties": False,
            },
            guard(propose),
        )
    )
    registry.register(
        Tool(
            "update_schema",
            "Edit a stored schema. Each edit names a field and any of: role, "
            "family (null to clear), candidates, sensitive, optional, ignore, "
            "drop. All edits apply or none do. Returns the new schema_id.",
            {
                "type": "object",
                "properties": {
                    "schema_id": str_t,
                    "edits": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "field": str_t,
                                "role": str_t,
                                "family": {"type": ["string", "null"]},
                                "candidates": {"type": "array", "items": str_t},
                                "sensitive": {"type": "boolean"},
                                "optional": {"type": "boolean"},
                                "ignore": {"type": "boolean"},
                                "drop": {"type": "boolean"},
                            },
                            "required": ["field"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["schema_id", "edits"],
                "additionalProperties": False,
            },
            guard(update),
        )
    )
    return registry


def _apply_edit(schema: Schema, edit: Mapping[str, Any]) -> List[str]:
    """Apply one edit to ``schema`` in place; return change descriptions."""
    name = str(edit["field"])
    if name not in schema:
        raise ToolError(f"No field named {name!r}. Fields: {list(schema.names)}.")
    if not any(k in edit for k in _EDIT_KEYS):
        raise ToolError(f"Edit for {name!r} changes nothing; use one of {_EDIT_KEYS}.")
    changes: List[str] = []
    if edit.get("drop"):
        schema.drop(name)
        return [f"dropped {name}"]
    if "role" in edit:
        schema.set_role(name, edit["role"])
        changes.append(f"{name}: role -> {edit['role']}")
    if edit.get("ignore"):
        schema.ignore(name)
        changes.append(f"{name}: ignored")
    if "family" in edit:
        schema.set_family(name, edit["family"])
        changes.append(f"{name}: family -> {edit['family']}")
    if "candidates" in edit:
        schema.set_candidates(name, edit["candidates"])
        changes.append(f"{name}: candidates -> {list(edit['candidates'])}")
    if "sensitive" in edit:
        schema.set_sensitive(name, edit["sensitive"])
        changes.append(f"{name}: sensitive -> {bool(edit['sensitive'])}")
    if "optional" in edit:
        schema.set_optional(name, edit["optional"])
        changes.append(f"{name}: optional -> {bool(edit['optional'])}")
    return changes
