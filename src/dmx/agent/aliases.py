"""Text replacement and the alias map for the ``aliased`` privacy level (D8).

An :class:`AliasMap` gives column names and category values stable tokens
(``col_1``, ``cat_17``). It is saved as ``aliases.json`` in the session
directory, so tokens survive a server restart and are never reused. The tokens
are resolved back to real names only by local code (exports), through
:meth:`AliasMap.resolve`.

:class:`Replacer` is the single-pass string rewriter the privacy filter uses
for both aliasing and redaction.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union

# Strings shorter than this are replaced only when they are the whole string,
# unless the caller names them in ``Replacer(inline_short=...)`` (column names).
MIN_SUBSTRING_LEN = 3
# Above this many substring keys the filter matches whole words only, because a
# regex alternation of that size is slow.
MAX_SUBSTRING_KEYS = 2000

_WORD = re.compile(r"[A-Za-z0-9_]+")
_HAS_LETTER = re.compile(r"[A-Za-z_]")
_TOKEN = re.compile(r"(?<![A-Za-z0-9_])((?:col|cat)_\d+)(?![A-Za-z0-9_])")


class Replacer:
    """Replace known strings inside any JSON-like structure in one pass.

    A string that equals a key is replaced as a whole. Otherwise keys of at
    least :data:`MIN_SUBSTRING_LEN` characters are replaced where they appear
    delimited by non-word characters. Replacements are never re-scanned, so a
    replacement token cannot be rewritten again.

    Short keys named in ``inline_short`` are also replaced inside strings, as
    whole words only. A match is skipped when it is part of a path or an
    attribute (next to a slash or backslash, or after a ``.``) or a parameter name
    (followed by ``=``, as in ``k=3``). This favours privacy over prose: a
    column named ``id`` also rewrites the word "id" in tool text. A short key
    with no letter or underscore (``"1"``) is still replaced only as a whole
    string, since it would rewrite numbers.

    Args:
        mapping: Real string to replacement text.
        inline_short: Keys shorter than :data:`MIN_SUBSTRING_LEN` to replace
            inside strings too (the aliased level passes short column names).
    """

    def __init__(
        self, mapping: Mapping[str, str], inline_short: Iterable[str] = ()
    ) -> None:
        """Compile the mapping."""
        self.mapping: Dict[str, str] = dict(mapping)
        short = [
            k
            for k in inline_short
            if k in self.mapping
            and 0 < len(k) < MIN_SUBSTRING_LEN
            and _HAS_LETTER.search(k)
        ]
        self._short: Optional["re.Pattern[str]"] = None
        if short:
            alternation = "|".join(re.escape(k) for k in sorted(short, key=len)[::-1])
            self._short = re.compile(
                rf"(?<![A-Za-z0-9_/\\.])(?:{alternation})(?![A-Za-z0-9_=/\\])"
            )
        keys = [k for k in self.mapping if len(k) >= MIN_SUBSTRING_LEN]
        self._regex: Optional["re.Pattern[str]"] = None
        if keys and len(keys) <= MAX_SUBSTRING_KEYS:
            alternation = "|".join(re.escape(k) for k in sorted(keys, key=len)[::-1])
            self._regex = re.compile(
                rf"(?<![A-Za-z0-9_])(?:{alternation})(?![A-Za-z0-9_])"
            )

    def __bool__(self) -> bool:
        """Whether there is anything to replace."""
        return bool(self.mapping)

    def text(self, value: str) -> str:
        """Rewrite one string."""
        if not self.mapping:
            return value
        if value in self.mapping:
            return self.mapping[value]
        if self._regex is not None:
            value = self._regex.sub(lambda m: self.mapping[m.group(0)], value)
        elif len(self.mapping) > MAX_SUBSTRING_KEYS:
            value = _WORD.sub(lambda m: self.mapping.get(m.group(0), m.group(0)), value)
        if self._short is not None:
            value = self._short.sub(lambda m: self.mapping[m.group(0)], value)
        return value

    def apply(self, obj: Any) -> Any:
        """Rewrite every string and dict key in ``obj``.

        Keys that collide after rewriting are kept distinct with a ``#2``,
        ``#3``, ... suffix.

        Args:
            obj: A JSON-like structure of dicts, lists, tuples, and scalars.

        Returns:
            A rewritten copy. Non-string scalars are returned unchanged.
        """
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, Mapping):
            out: Dict[Any, Any] = {}
            for key, value in obj.items():
                new_key = self.text(key) if isinstance(key, str) else key
                base, n = new_key, 1
                while new_key in out:
                    n += 1
                    new_key = f"{base}#{n}"
                out[new_key] = self.apply(value)
            return out
        if isinstance(obj, (list, tuple)):
            return [self.apply(v) for v in obj]
        return obj


class AliasMap:
    """Stable tokens for column names and category values.

    Args:
        path: JSON file to load from and save to. ``None`` keeps the map in
            memory only.
    """

    def __init__(self, path: Optional[Union[str, "os.PathLike[str]"]] = None) -> None:
        """Load the map if ``path`` exists."""
        self.path = Path(path) if path is not None else None
        self.columns: Dict[str, str] = {}
        self.values: Dict[str, str] = {}
        if self.path is not None and self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.columns = dict(data.get("columns", {}))
            self.values = dict(data.get("values", {}))

    def add_columns(self, names: Iterable[str]) -> bool:
        """Give every unseen column name a ``col_N`` token.

        Returns:
            True if the map changed.
        """
        return self._add(self.columns, names, "col")

    def add_values(self, values: Iterable[str]) -> bool:
        """Give every unseen category value a ``cat_N`` token.

        Returns:
            True if the map changed.
        """
        return self._add(self.values, values, "cat")

    @staticmethod
    def _add(table: Dict[str, str], items: Iterable[str], prefix: str) -> bool:
        changed = False
        for item in items:
            if item not in table:
                table[item] = f"{prefix}_{len(table) + 1}"
                changed = True
        return changed

    def save(self) -> None:
        """Write the map to :attr:`path` (a no-op for an in-memory map)."""
        if self.path is None:
            return
        payload = json.dumps(
            {"columns": self.columns, "values": self.values}, indent=2, sort_keys=True
        )
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self.path)

    def forward(self) -> Dict[str, str]:
        """Return real string to token, for the aliases the map holds."""
        return {**self.values, **self.columns}

    def reverse(self) -> Dict[str, str]:
        """Return token to real string."""
        return {tok: real for real, tok in self.forward().items()}

    def short_columns(self) -> List[str]:
        """Return column names too short for substring matching by default."""
        return [c for c in self.columns if len(c) < MIN_SUBSTRING_LEN]

    def alias(self, obj: Any) -> Any:
        """Replace real names and values in ``obj`` with tokens."""
        return Replacer(self.forward(), self.short_columns()).apply(obj)

    def resolve(self, obj: Any) -> Any:
        """Replace tokens in ``obj`` with the real names and values.

        Only local code (exports) should call this. Unknown tokens are left
        as they are.

        Args:
            obj: A JSON-like structure.

        Returns:
            A resolved copy.
        """
        rev = self.reverse()

        def text(value: str) -> str:
            return _TOKEN.sub(lambda m: rev.get(m.group(1), m.group(1)), value)

        return _walk(obj, text)


def _walk(obj: Any, text: Any) -> Any:
    if isinstance(obj, str):
        return text(obj)
    if isinstance(obj, Mapping):
        return {
            (text(k) if isinstance(k, str) else k): _walk(v, text)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_walk(v, text) for v in obj]
    return obj
