"""Parse list-like cell values shared by schema inference and record building."""

from __future__ import annotations

import ast
import json
from typing import Any, List, Optional

_OPENERS = ("[", "(", "{")


def looks_like_literal(text: str) -> bool:
    """Return True if a string starts like a Python or JSON list literal.

    Args:
        text: A cell value.

    Returns:
        True when the stripped text begins with ``[``, ``(`` or ``{``.
    """
    return text.lstrip().startswith(_OPENERS)


def parse_literal_list(text: str) -> Optional[List[Any]]:
    """Parse a list, tuple or set literal (Python or JSON syntax).

    Only literals are evaluated (``ast.literal_eval`` then ``json.loads``);
    no code runs. Nested lists become tuples so every item is hashable.

    Args:
        text: A cell value such as ``"['a', 'b']"`` or ``"[1, 2]"``.

    Returns:
        The items, or ``None`` if the text is not a list-like literal.
    """
    if not looks_like_literal(text):
        return None
    value: Any
    try:
        value = ast.literal_eval(text.strip())
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        try:
            value = json.loads(text)
        except ValueError:
            return None
    if not isinstance(value, (list, tuple, set, frozenset)):
        return None
    return [_hashable(v) for v in value]


def _hashable(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_hashable(v) for v in value), key=repr))
    if isinstance(value, dict):
        return tuple((k, _hashable(v)) for k, v in value.items())
    return value


def is_nested(items: List[Any]) -> bool:
    """Return True if any item is itself a structure (tuple).

    Args:
        items: Output of :func:`parse_literal_list`.

    Returns:
        True when an item is a tuple (a parsed nested list, set or dict).
    """
    return any(isinstance(v, tuple) for v in items)
