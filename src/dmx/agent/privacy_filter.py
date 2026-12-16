"""The privacy output filter for agent tool results (decision D8, GP-09).

:class:`PrivacyFilter` is the one filter the tool registry applies to every
tool result that carries dataset-derived values. It reads the session's
current privacy level on every call, so changing the level takes effect
immediately.

What each level does to a result:

``summaries``
    Values of *protected* fields are replaced with ``[redacted]``. A field is
    protected if any stored schema marks it ``sensitive`` or gives it the
    ``id`` role, or if it holds string values and has more distinct values
    than :attr:`PrivacyFilter.max_category_values`. Low-cardinality values of
    other fields pass. Reserved raw-row keys (:data:`RAW_ROW_KEYS`) are
    removed.
``aliased``
    As ``summaries``, and column names and the remaining category values are
    replaced with stable tokens (``col_3``, ``cat_17``) from the session's
    :class:`~dmx.agent.aliases.AliasMap`.
``full``
    Results pass unchanged apart from the stamp.

Every filtered result gets a ``privacy`` entry with the level.

Limits, tracked in ``harness/exec-plans/tech-debt-tracker.md``: numbers are
never redacted by value, because aggregates (a mean, a minimum) are allowed
and cannot be told from raw values; only string values are matched; images are
not filtered, so plot tools must label axes with :meth:`PrivacyFilter.label`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Set, Tuple

import numpy as np

from dmx.agent.aliases import AliasMap, Replacer
from dmx.agent.privacy import check_privacy
from dmx.agent.registry import Tool, ToolResult

if TYPE_CHECKING:
    from dmx.agent.store import SessionStore

REDACTED = "[redacted]"
RAW_ROWS_REDACTED = "[redacted: raw rows need privacy='full']"
# Dict keys that hold raw rows. Tools must not use them for aggregates.
RAW_ROW_KEYS = frozenset(
    {"rows", "sample_rows", "sample", "samples", "records", "raw_rows", "head"}
)
DEFAULT_MAX_CATEGORY_VALUES = 20
# Roles whose cell values are compared to the cardinality threshold. Text,
# set, and sequence fields have large vocabularies by nature; they are
# protected only when flagged sensitive.
_CATEGORY_ROLES = {"categorical", "label", "group_key"}


def _cell_strings(cell: Any) -> Iterable[str]:
    """Yield the string values in one DataFrame cell (flattening containers)."""
    if isinstance(cell, str):
        yield cell
    elif isinstance(cell, (list, tuple, set, frozenset, np.ndarray)):
        for item in cell:
            yield from _cell_strings(item)


@dataclass
class _Knowledge:
    """What the filter learned from the stored datasets and schemas."""

    columns: List[str] = field(default_factory=list)
    protected: Set[str] = field(default_factory=set)
    safe_values: Dict[str, None] = field(default_factory=dict)  # ordered set


def _scan(store: "SessionStore", max_values: int) -> _Knowledge:
    know = _Knowledge()
    sensitive_cols: Set[str] = set()
    roles: Dict[str, Set[str]] = {}
    names: Dict[str, None] = {}
    for schema_id in store.list_schemas():
        for spec in store.load_schema(schema_id):
            names.setdefault(spec.name)
            roles.setdefault(spec.name, set()).add(spec.role.value)
            if spec.sensitive or spec.role.value == "id":
                sensitive_cols.add(spec.name)
    for entry in store.list_datasets():
        df = store.load_dataset(entry.id).df
        for col in df.columns:
            name = str(col)
            names.setdefault(name)
            col_roles = roles.get(name)
            values: Dict[str, None] = {}
            for cell in df[col].dropna():
                for text in _cell_strings(cell):
                    values.setdefault(text)
            if name in sensitive_cols:
                know.protected.update(values)
            elif col_roles is not None and not col_roles & _CATEGORY_ROLES:
                continue  # text, set, sequence, numeric: not category values
            elif len(values) > max_values:
                know.protected.update(values)
            else:
                for text in sorted(values):
                    know.safe_values.setdefault(text)
    know.columns = list(names)
    # A string that is protected in any column is never shown as a category.
    for text in know.protected:
        know.safe_values.pop(text, None)
    return know


class PrivacyFilter:
    """Apply the session's privacy level to tool results.

    Use an instance as the ``output_filter`` of a
    :class:`~dmx.agent.registry.ToolRegistry`, and its :meth:`text` method as
    the registry's ``error_filter``.

    Args:
        store: The session. Its datasets and schemas say which values are
            protected, and its directory holds the alias map.
        max_category_values: A string field with more distinct values than
            this is treated as protected. Values of other fields are shown
            only up to this threshold.
    """

    def __init__(
        self,
        store: "SessionStore",
        max_category_values: int = DEFAULT_MAX_CATEGORY_VALUES,
    ) -> None:
        """Create a filter for a session."""
        if max_category_values < 1:
            raise ValueError("max_category_values must be at least 1.")
        self.store = store
        self.max_category_values = max_category_values
        self.aliases = AliasMap(store.root / "aliases.json")
        self._signature: Tuple[Any, ...] = ()
        self._know = _Knowledge()
        self._replacers: Dict[str, Replacer] = {}

    # ----------------------------------------------------------- knowledge
    def _refresh(self) -> None:
        signature = (
            tuple(
                p.name for p in sorted((self.store.root / "datasets").glob("*.json"))
            ),
            tuple(self.store.list_schemas()),
            self.store.privacy,
        )
        if signature == self._signature:
            return
        self._know = _scan(self.store, self.max_category_values)
        changed = self.aliases.add_columns(self._know.columns)
        changed |= self.aliases.add_values(self._know.safe_values)
        if changed:
            self.aliases.save()
        redact = {text: REDACTED for text in self._know.protected}
        self._replacers = {
            "summaries": Replacer(redact),
            "aliased": Replacer(
                {**self.aliases.forward(), **redact}, self.aliases.short_columns()
            ),
            "full": Replacer({}),
        }
        self._signature = signature

    def _replacer(self) -> Replacer:
        self._refresh()
        return self._replacers[check_privacy(self.store.privacy)]

    # --------------------------------------------------------------- public
    def text(self, value: str) -> str:
        """Filter one string (for example an error message)."""
        return self._replacer().text(value)

    def label(self, name: str) -> str:
        """Return the display label for a column name or value at this level.

        Plot tools use this for axis labels and legends, because images are
        not filtered after they are drawn.
        """
        return self.text(name)

    def resolve(self, obj: Any) -> Any:
        """Replace alias tokens with real names, for local exports only."""
        self._refresh()
        return self.aliases.resolve(obj)

    def resolve_arguments(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Turn alias tokens in tool arguments back into real names.

        At the ``aliased`` level the client only ever sees tokens, so it sends
        tokens back. The registry calls this before a handler runs. At other
        levels the arguments pass unchanged.
        """
        if check_privacy(self.store.privacy) != "aliased":
            return arguments
        resolved: Dict[str, Any] = self.resolve(arguments)
        return resolved

    def __call__(self, _tool: Tool, result: ToolResult) -> ToolResult:
        """Filter one tool result and stamp the privacy level on it."""
        level = check_privacy(self.store.privacy)
        replacer = self._replacer()
        data: Any = dict(result.data)
        if level != "full":
            data = replacer.apply(_drop_raw_rows(data))
        data["privacy"] = level
        return ToolResult(data=data, images=list(result.images))


def _drop_raw_rows(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {
            k: (
                RAW_ROWS_REDACTED
                if isinstance(k, str) and k.lower() in RAW_ROW_KEYS
                else _drop_raw_rows(v)
            )
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_drop_raw_rows(v) for v in obj]
    return obj
