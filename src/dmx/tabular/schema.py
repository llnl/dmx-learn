"""Editable, JSON-serializable description of the fields in a table.

A :class:`Schema` is an ordered list of :class:`FieldSpec` objects. Each field
has a :class:`Role` (what the column *means*) and, optionally, a ``family`` (the
dmx distribution family that models it) plus ``candidates`` for search to try.
Roles and families are checked against each other, so an inconsistent edit such
as "a text field modeled by a Gaussian" fails with a clear error.

Families are named by their dmx family name without the ``Distribution`` suffix
(for example ``"Gaussian"`` or ``"IntegerCategorical"``). Count, categorical, set
and sequence fields use their own families; nothing is one-hot encoded.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

SCHEMA_VERSION = 1


class SchemaError(ValueError):
    """Raised for an invalid field, role/family combination, or schema."""


class Role(str, Enum):
    """What a column means. The value is the string stored in JSON."""

    CONTINUOUS = "continuous"
    POSITIVE_CONTINUOUS = "positive_continuous"
    COUNT = "count"
    BINARY = "binary"
    CATEGORICAL = "categorical"
    ID = "id"  # high-cardinality identifier
    TEXT_BAG = "text_bag"
    TEXT_SEQUENCE = "text_sequence"
    SET = "set"
    SEQUENCE = "sequence"  # ordered sequence
    DATETIME = "datetime"
    IGNORED = "ignored"
    GROUP_KEY = "group_key"
    LABEL = "label"


# Families that may model each role, default first. ``None`` (family not chosen
# yet) is always allowed. Which options each family needs, and what record
# value it consumes, is in ``dmx.tabular.families``. The table follows
# ``harness/knowledge/role_families.json`` (RF-NN) where it has an entry.
_ROLE_FAMILIES: Dict[Role, Tuple[str, ...]] = {
    Role.CONTINUOUS: ("Gaussian",),
    Role.POSITIVE_CONTINUOUS: ("LogGaussian", "Gamma", "Exponential"),
    Role.COUNT: ("Poisson", "Geometric", "IntegerCategorical", "Binomial"),
    Role.BINARY: ("Categorical", "Binomial"),
    Role.CATEGORICAL: ("Categorical", "IntegerCategorical"),
    Role.ID: ("Ignored", "Categorical"),
    Role.TEXT_BAG: ("Multinomial", "IntegerMultinomial"),
    Role.TEXT_SEQUENCE: ("Sequence", "MarkovChain"),
    Role.SET: ("BernoulliSet", "IntegerBernoulliSet"),
    Role.SEQUENCE: (
        "MarkovChain",
        "Sequence",
        "HiddenMarkovModel",
        "IntegerHiddenMarkovModel",
    ),
    Role.DATETIME: ("Gaussian", "IntegerCategorical", "Categorical"),
    Role.IGNORED: ("Ignored",),
    Role.GROUP_KEY: ("Ignored",),
    Role.LABEL: ("Categorical", "IntegerCategorical"),
}


def _as_role(role: Any) -> Role:
    """Convert a string or ``Role`` to a ``Role`` or raise ``SchemaError``."""
    try:
        return Role(role)
    except ValueError:
        valid = ", ".join(r.value for r in Role)
        raise SchemaError(f"Unknown role {role!r}. Valid roles: {valid}.") from None


def allowed_families(role: Any) -> Tuple[str, ...]:
    """Return the family names that may model a role.

    Args:
        role: A :class:`Role` or its string value.

    Returns:
        Family names in order, the default first.

    Raises:
        SchemaError: If ``role`` is not a known role.
    """
    return _ROLE_FAMILIES[_as_role(role)]


def _check_family(name: str, role: Role, family: str, what: str) -> None:
    allowed = _ROLE_FAMILIES[role]
    if family not in allowed:
        hint = ", ".join(allowed)
        raise SchemaError(
            f"Field {name!r}: {what} {family!r} is not valid for role "
            f"{role.value!r}. Allowed families: {hint}."
        )


@dataclass(frozen=True)
class FieldSpec:
    """One field (column) of a table.

    Attributes:
        name: Column name; non-empty and unique within a schema.
        role: What the column means. A string is converted to :class:`Role`.
        family: Chosen family name, or ``None`` to leave it to search.
        candidates: Families search may try for this field.
        optional: True if the field can be missing (wrap in ``Optional``).
        options: JSON-serializable extras for later layers (for example
            cardinality or a missingness rate).
        sensitive: True if the field must be protected by the privacy layer
            (decision D8). This is a flag, not a role: a sensitive field
            still has a role.
    """

    name: str
    role: Role
    family: Optional[str] = None
    candidates: Tuple[str, ...] = ()
    optional: bool = False
    options: Dict[str, Any] = field(default_factory=dict)
    sensitive: bool = False

    def __post_init__(self) -> None:
        """Normalize and validate the field."""
        if not isinstance(self.name, str) or not self.name:
            raise SchemaError(f"Field name must be a non-empty string: {self.name!r}.")
        role = _as_role(self.role)
        object.__setattr__(self, "role", role)
        cands = self.candidates
        if isinstance(cands, str):
            raise SchemaError(
                f"Field {self.name!r}: candidates must be a list of family "
                f"names, not the string {cands!r}."
            )
        cands = tuple(cands)
        object.__setattr__(self, "candidates", cands)
        if self.family is not None:
            _check_family(self.name, role, self.family, "family")
        for cand in cands:
            _check_family(self.name, role, cand, "candidate")
        if len(set(cands)) != len(cands):
            raise SchemaError(f"Field {self.name!r}: duplicate candidates {cands}.")
        object.__setattr__(self, "options", dict(self.options))
        try:
            json.dumps(self.options)
        except (TypeError, ValueError) as exc:
            raise SchemaError(
                f"Field {self.name!r}: options must be JSON-serializable ({exc})."
            ) from None

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-ready dict."""
        return {
            "name": self.name,
            "role": self.role.value,
            "family": self.family,
            "candidates": list(self.candidates),
            "optional": self.optional,
            "options": dict(self.options),
            "sensitive": self.sensitive,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FieldSpec":
        """Build a field from :meth:`to_dict` output.

        Args:
            data: Dict with at least ``name`` and ``role``.

        Returns:
            The validated field.

        Raises:
            SchemaError: If keys are missing, unknown, or the field is invalid.
        """
        known = set(cls.__dataclass_fields__)
        missing = {"name", "role"} - set(data)
        if missing:
            raise SchemaError(f"Field is missing required keys: {sorted(missing)}.")
        unknown = set(data) - known
        if unknown:
            raise SchemaError(f"Field has unknown keys: {sorted(unknown)}.")
        return cls(**data)


class Schema:
    """An ordered, editable collection of :class:`FieldSpec` objects.

    Edit helpers change the schema in place and return ``self`` so calls chain.
    A failed edit leaves the schema unchanged.
    """

    def __init__(self, fields: Iterable[FieldSpec] = ()) -> None:
        """Create a schema.

        Args:
            fields: Fields in column order. Names must be unique.

        Raises:
            SchemaError: On a duplicate name or a non-``FieldSpec`` item.
        """
        self._fields: List[FieldSpec] = []
        for spec in fields:
            self._append(spec)

    def _append(self, spec: FieldSpec) -> None:
        if not isinstance(spec, FieldSpec):
            raise SchemaError(f"Expected a FieldSpec, got {type(spec).__name__}.")
        if spec.name in self:
            raise SchemaError(f"Duplicate field name {spec.name!r}.")
        self._fields.append(spec)

    @property
    def fields(self) -> Tuple[FieldSpec, ...]:
        """The fields in column order."""
        return tuple(self._fields)

    @property
    def names(self) -> Tuple[str, ...]:
        """Field names in column order."""
        return tuple(f.name for f in self._fields)

    def __len__(self) -> int:
        """Return the number of fields."""
        return len(self._fields)

    def __iter__(self) -> Iterator[FieldSpec]:
        """Iterate over fields in column order."""
        return iter(self._fields)

    def __contains__(self, name: object) -> bool:
        """Return True if a field with this name exists."""
        return any(f.name == name for f in self._fields)

    def __getitem__(self, name: str) -> FieldSpec:
        """Return the field with this name or raise ``SchemaError``."""
        for spec in self._fields:
            if spec.name == name:
                return spec
        raise SchemaError(f"No field named {name!r}. Fields: {list(self.names)}.")

    def __eq__(self, other: object) -> bool:
        """Return True if both schemas have equal fields in the same order."""
        if not isinstance(other, Schema):
            return NotImplemented
        return self._fields == other._fields

    def __repr__(self) -> str:
        """Return a debug representation."""
        return f"Schema({self._fields!r})"

    def add(self, spec: FieldSpec) -> "Schema":
        """Append a field.

        Args:
            spec: The field to add.

        Returns:
            ``self``.
        """
        self._append(spec)
        return self

    def _replace(self, name: str, **changes: Any) -> "Schema":
        old = self[name]
        new = replace(old, **changes)  # re-validates in __post_init__
        self._fields[self._fields.index(old)] = new
        return self

    def set_role(self, name: str, role: Any) -> "Schema":
        """Change a field's role.

        ``family`` and ``candidates`` that are not valid for the new role are
        cleared (set to ``None`` and empty); valid ones are kept.

        Args:
            name: Field name.
            role: New :class:`Role` or its string value.

        Returns:
            ``self``.

        Raises:
            SchemaError: If the field or role is unknown.
        """
        new_role = _as_role(role)
        old = self[name]
        allowed = _ROLE_FAMILIES[new_role]
        family = old.family if old.family in allowed else None
        cands = tuple(c for c in old.candidates if c in allowed)
        return self._replace(name, role=new_role, family=family, candidates=cands)

    def set_family(self, name: str, family: Optional[str]) -> "Schema":
        """Set (or clear with ``None``) a field's family.

        Args:
            name: Field name.
            family: Family name valid for the field's role, or ``None``.

        Returns:
            ``self``.

        Raises:
            SchemaError: If the family is not valid for the role.
        """
        return self._replace(name, family=family)

    def set_candidates(self, name: str, candidates: Iterable[str]) -> "Schema":
        """Set the families search may try for a field.

        Args:
            name: Field name.
            candidates: Family names valid for the field's role.

        Returns:
            ``self``.
        """
        return self._replace(name, candidates=tuple(candidates))

    def set_sensitive(self, name: str, sensitive: bool = True) -> "Schema":
        """Flag a field as sensitive (or clear the flag).

        The privacy layer never shows the values of a sensitive field.

        Args:
            name: Field name.
            sensitive: The new flag.

        Returns:
            ``self``.

        Raises:
            SchemaError: If the field is unknown.
        """
        return self._replace(name, sensitive=bool(sensitive))

    def set_optional(self, name: str, optional: bool = True) -> "Schema":
        """Mark a field as possibly missing (or clear the flag).

        Args:
            name: Field name.
            optional: The new flag.

        Returns:
            ``self``.

        Raises:
            SchemaError: If the field is unknown.
        """
        return self._replace(name, optional=bool(optional))

    def ignore(self, name: str) -> "Schema":
        """Mark a field as ignored (kept in the schema, not modeled).

        Args:
            name: Field name.

        Returns:
            ``self``.
        """
        return self.set_role(name, Role.IGNORED)

    def drop(self, name: str) -> "Schema":
        """Remove a field from the schema.

        Args:
            name: Field name.

        Returns:
            ``self``.
        """
        self._fields.remove(self[name])
        return self

    def to_estimator(
        self, structure: str = "composite", k: Optional[int] = None, **kwargs: Any
    ) -> Any:
        """Build an estimator for this schema's records.

        See :func:`dmx.tabular.build.to_estimator` for the structures
        (``"composite"``, ``"mixture"``, ``"dpm"``) and options.

        Args:
            structure: Model structure.
            k: Number of components for the mixture structures.
            **kwargs: ``use_bstats`` and ``pseudo_count``.

        Returns:
            The estimator.
        """
        # Deferred: build imports this module, so a top-level import is circular.
        # pylint: disable-next=import-outside-toplevel,cyclic-import
        from dmx.tabular.build import to_estimator

        return to_estimator(self, structure, k, **kwargs)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-ready dict with a ``version`` field."""
        return {
            "version": SCHEMA_VERSION,
            "fields": [f.to_dict() for f in self._fields],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Schema":
        """Build a schema from :meth:`to_dict` output.

        Args:
            data: Dict with ``version`` and ``fields``.

        Returns:
            The validated schema.

        Raises:
            SchemaError: On a missing or unsupported version or a bad field.
        """
        if not isinstance(data, dict) or "version" not in data:
            raise SchemaError("Schema JSON must be an object with a 'version' key.")
        if data["version"] != SCHEMA_VERSION:
            raise SchemaError(
                f"Unsupported schema version {data['version']!r}; this dmx reads "
                f"version {SCHEMA_VERSION}."
            )
        if not isinstance(data.get("fields"), list):
            raise SchemaError("Schema JSON must have a 'fields' list.")
        return cls(FieldSpec.from_dict(f) for f in data["fields"])

    def to_json(self, indent: Optional[int] = 2) -> str:
        """Serialize to a JSON string.

        Args:
            indent: JSON indent, or ``None`` for a compact string.

        Returns:
            The JSON text.
        """
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "Schema":
        """Parse a schema from :meth:`to_json` output.

        Args:
            text: JSON text.

        Returns:
            The validated schema.

        Raises:
            SchemaError: If the text is not valid JSON or not a valid schema.
        """
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SchemaError(f"Schema is not valid JSON: {exc}.") from None
        return cls.from_dict(data)
