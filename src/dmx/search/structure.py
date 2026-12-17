"""Serializable structure nodes: the grammar a model search moves through.

A *structure node* says how the modeled fields of a
:class:`~dmx.tabular.schema.Schema` are arranged into one model. Nodes are plain
frozen dataclasses that compare by value and round-trip through JSON, so a
search can record, replay, and export a candidate. They hold field **names**
only; :func:`dmx.search.build.build_estimator` turns a node and a schema into an
estimator, and :func:`dmx.search.build.node_records` regroups a table's rows into
the records that estimator consumes.

The grammar follows the roadmap (section 6.2) and decision D4. Every node maps
to a class that already exists in ``dmx.stats``:

====================  ======================================================
Node                  Builds
====================  ======================================================
``Composite``         independent per-field estimators
``Mixture``           a ``k``-component mixture of a child node
``Blocks``            independent child nodes (a composite of mixtures)
``Coupled``           ``JointMixtureEstimator`` over two blocks
``Hierarchical``      ``HierarchicalMixtureEstimator`` over a collection field
``Keyed``             per-group weights over shared components
``TreeOverFields``    ``ICLTreeEstimator`` over integer-coded fields
``GaussianBlock``     ``MultivariateGaussianEstimator`` over Gaussian fields
``Sequence``          a hidden Markov model or Markov chain for one field
====================  ======================================================

The JSON form is ``{"version": STRUCTURE_VERSION, "node": {...}}`` where each
node dict has a ``"type"`` key. A node or version this release does not know,
a missing or unknown key, and an invalid value all raise
:class:`StructureError`.
"""

from __future__ import annotations

import json
from dataclasses import MISSING, dataclass, fields
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type

from dmx.tabular.schema import SchemaError

STRUCTURE_VERSION = 1
"""Version of the structure JSON written by :meth:`Node.to_json`."""

SEQUENCE_FAMILIES = ("HiddenMarkovModel", "MarkovChain")
"""Families a :class:`Sequence` node may choose."""


class StructureError(SchemaError):
    """Raised for an invalid node, an unsupported node/field pair, or bad JSON."""


def _names(value: Any, what: str) -> Tuple[str, ...]:
    if isinstance(value, str) or not hasattr(value, "__iter__"):
        raise StructureError(f"{what} must be a list of field names, got {value!r}.")
    out = tuple(value)
    bad = [v for v in out if not isinstance(v, str) or not v]
    if bad:
        raise StructureError(f"{what} must hold non-empty strings, got {bad!r}.")
    if len(set(out)) != len(out):
        raise StructureError(f"{what} has duplicate names: {list(out)}.")
    return out


def _count(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise StructureError(f"{what} must be an integer of at least 2, got {value!r}.")
    return int(value)


def _name(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise StructureError(f"{what} must be a non-empty field name, got {value!r}.")
    return value


@dataclass(frozen=True)
class Node:
    """Base class of structure nodes. Use a concrete subclass."""

    TYPE: ClassVar[str] = ""
    SINGLE: ClassVar[Tuple[str, ...]] = ()
    MANY: ClassVar[Tuple[str, ...]] = ()

    def children(self) -> Tuple["Node", ...]:
        """Return the child nodes in order (empty for a leaf)."""
        out: List[Node] = [getattr(self, n) for n in self.SINGLE]
        for name in self.MANY:
            out.extend(getattr(self, name))
        return tuple(out)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-ready dict for this node (no version key)."""
        out: Dict[str, Any] = {"type": self.TYPE}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in self.SINGLE:
                out[f.name] = value.to_dict()
            elif f.name in self.MANY:
                out[f.name] = [c.to_dict() for c in value]
            elif isinstance(value, tuple):
                out[f.name] = list(value)
            else:
                out[f.name] = value
        return out

    @staticmethod
    def from_dict(data: Any) -> "Node":
        """Build a node from :meth:`to_dict` output.

        Args:
            data: A node dict with a ``"type"`` key.

        Returns:
            The validated node.

        Raises:
            StructureError: On an unknown type, missing or unknown keys, or an
                invalid value.
        """
        if not isinstance(data, dict) or "type" not in data:
            raise StructureError("A structure node must be an object with a 'type'.")
        cls = _REGISTRY.get(data["type"])
        if cls is None:
            raise StructureError(
                f"Unknown node type {data['type']!r}. Valid: {', '.join(_REGISTRY)}."
            )
        body = {k: v for k, v in data.items() if k != "type"}
        known = {f.name for f in fields(cls)}
        required = {
            f.name
            for f in fields(cls)
            if f.default is MISSING and f.default_factory is MISSING
        }
        unknown = set(body) - known
        if unknown:
            raise StructureError(f"{cls.TYPE} has unknown keys: {sorted(unknown)}.")
        missing = required - set(body)
        if missing:
            raise StructureError(f"{cls.TYPE} is missing keys: {sorted(missing)}.")
        for name in cls.SINGLE:
            if name in body:
                body[name] = Node.from_dict(body[name])
        for name in cls.MANY:
            if name in body:
                if not isinstance(body[name], list):
                    raise StructureError(f"{cls.TYPE}.{name} must be a list of nodes.")
                body[name] = tuple(Node.from_dict(c) for c in body[name])
        try:
            return cls(**body)
        except TypeError as exc:
            raise StructureError(f"Invalid {cls.TYPE} node: {exc}.") from None

    def to_json(self, indent: Optional[int] = 2) -> str:
        """Serialize to a versioned JSON string.

        Args:
            indent: JSON indent, or ``None`` for a compact string.

        Returns:
            The JSON text.
        """
        doc = {"version": STRUCTURE_VERSION, "node": self.to_dict()}
        return json.dumps(doc, indent=indent)

    @staticmethod
    def from_json(text: str) -> "Node":
        """Parse a node from :meth:`to_json` output.

        Args:
            text: JSON text.

        Returns:
            The validated node.

        Raises:
            StructureError: If the text is not valid JSON, the version is
                missing or unsupported, or the node is invalid.
        """
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise StructureError(f"Structure is not valid JSON: {exc}.") from None
        if not isinstance(data, dict) or "version" not in data:
            raise StructureError("Structure JSON needs an object with a 'version'.")
        if data["version"] != STRUCTURE_VERSION:
            raise StructureError(
                f"Unsupported structure version {data['version']!r}; this dmx "
                f"reads version {STRUCTURE_VERSION}."
            )
        return Node.from_dict(data.get("node"))


@dataclass(frozen=True)
class Composite(Node):
    """Independent per-field estimators (the independence baseline).

    Attributes:
        fields: Field names, or ``None`` for every modeled field of the schema.
    """

    TYPE: ClassVar[str] = "composite"
    fields: Optional[Tuple[str, ...]] = None

    def __post_init__(self) -> None:
        """Validate the field names."""
        if self.fields is not None:
            object.__setattr__(self, "fields", _names(self.fields, "Composite fields"))
            if not self.fields:
                raise StructureError("Composite needs at least one field.")


@dataclass(frozen=True)
class Mixture(Node):
    """A ``k``-component mixture whose components are copies of ``child``.

    Attributes:
        child: The node each component models.
        k: Number of components (at least 2).
    """

    TYPE: ClassVar[str] = "mixture"
    SINGLE: ClassVar[Tuple[str, ...]] = ("child",)
    child: Node
    k: int

    def __post_init__(self) -> None:
        """Validate ``k`` and the child."""
        _count(self.k, "Mixture k")
        if not isinstance(self.child, Node):
            raise StructureError(f"Mixture child must be a node, got {self.child!r}.")


@dataclass(frozen=True)
class Blocks(Node):
    """Independent child nodes over disjoint fields.

    With ``Mixture`` children this is a composite of mixtures: one latent
    variable per block. A record has one entry per child.

    Attributes:
        children_: The child nodes (at least two).
    """

    TYPE: ClassVar[str] = "blocks"
    MANY: ClassVar[Tuple[str, ...]] = ("children_",)
    children_: Tuple[Node, ...]

    def __post_init__(self) -> None:
        """Validate the children."""
        kids = tuple(self.children_)
        object.__setattr__(self, "children_", kids)
        if len(kids) < 2 or not all(isinstance(c, Node) for c in kids):
            raise StructureError("Blocks needs at least two child nodes.")


@dataclass(frozen=True)
class Coupled(Node):
    """Two blocks with coupled latent variables (``JointMixtureEstimator``).

    Each side has its own latent class; the joint mixture learns how the two
    classes depend on each other. A record is ``(left_record, right_record)``.

    Attributes:
        left: Node for the first block.
        right: Node for the second block.
        k_left: Components of the first latent variable.
        k_right: Components of the second latent variable.
    """

    TYPE: ClassVar[str] = "coupled"
    SINGLE: ClassVar[Tuple[str, ...]] = ("left", "right")
    left: Node
    right: Node
    k_left: int
    k_right: int

    def __post_init__(self) -> None:
        """Validate the sides and component counts."""
        _count(self.k_left, "Coupled k_left")
        _count(self.k_right, "Coupled k_right")
        for side in (self.left, self.right):
            if not isinstance(side, Node):
                raise StructureError(f"Coupled sides must be nodes, got {side!r}.")


@dataclass(frozen=True)
class Hierarchical(Node):
    """Outer clusters over records with shared inner topics.

    Applies to one collection field (role ``set``, ``sequence``,
    ``text_sequence`` or ``text_bag``). Each record's items are drawn from
    ``k_inner`` shared categorical topics, and ``k_outer`` outer classes choose
    the topic weights. Other fields go beside it in a :class:`Blocks` node.

    Attributes:
        field: The collection field.
        k_outer: Outer components (at least 2).
        k_inner: Shared topics (at least 2).
    """

    TYPE: ClassVar[str] = "hierarchical"
    field: str
    k_outer: int
    k_inner: int

    def __post_init__(self) -> None:
        """Validate the field and counts."""
        _name(self.field, "Hierarchical field")
        _count(self.k_outer, "Hierarchical k_outer")
        _count(self.k_inner, "Hierarchical k_inner")


@dataclass(frozen=True)
class Keyed(Node):
    """Group-specific mixture weights over shared components.

    The records are ``(group, child_record)``. Each group gets its own mixture
    weights, and all groups share the components of ``child`` through a key.
    Group levels are stored in the node so it builds without data.

    Attributes:
        child: A :class:`Mixture` node.
        group_field: The schema field holding the group label (usually a
            ``group_key`` field, which is otherwise not modeled).
        groups: The group labels, in a fixed order.
        key: The sharing key (default ``"comps"``).
    """

    TYPE: ClassVar[str] = "keyed"
    SINGLE: ClassVar[Tuple[str, ...]] = ("child",)
    child: Node
    group_field: str
    groups: Tuple[Any, ...]
    key: str = "comps"

    def __post_init__(self) -> None:
        """Validate the child, group field, and group labels."""
        if not isinstance(self.child, Mixture):
            raise StructureError(
                "Keyed needs a Mixture child (the shared components); got "
                f"{type(self.child).__name__}."
            )
        _name(self.group_field, "Keyed group_field")
        _name(self.key, "Keyed key")
        groups = tuple(self.groups)
        object.__setattr__(self, "groups", groups)
        if len(groups) < 2 or len(set(groups)) != len(groups):
            raise StructureError("Keyed needs at least two distinct group labels.")
        try:
            json.dumps(list(groups))
        except (TypeError, ValueError):
            raise StructureError("Keyed group labels must be JSON values.") from None


@dataclass(frozen=True)
class TreeOverFields(Node):
    """A mutual-information tree over integer-coded fields (``ICLTreeEstimator``).

    Every field needs family ``IntegerCategorical`` with ``options["min_val"]``
    of 0 and ``options["max_val"]`` below ``num_states``. The record is the
    vector of the field values.

    Attributes:
        fields: Field names (at least two).
        num_states: Number of values each field can take.
    """

    TYPE: ClassVar[str] = "tree"
    fields: Tuple[str, ...]
    num_states: int

    def __post_init__(self) -> None:
        """Validate the field names and state count."""
        object.__setattr__(self, "fields", _names(self.fields, "Tree fields"))
        if len(self.fields) < 2:
            raise StructureError("TreeOverFields needs at least two fields.")
        _count(self.num_states, "Tree num_states")


@dataclass(frozen=True)
class GaussianBlock(Node):
    """A full-covariance Gaussian over continuous fields.

    Every field needs family ``Gaussian`` and must not be optional. The record
    is the vector of the field values, so the block models their correlation
    with one mean and one covariance matrix. Put it in a :class:`Mixture` for
    several full-covariance components.

    Attributes:
        fields: Field names (at least two).
    """

    TYPE: ClassVar[str] = "gaussian_block"
    fields: Tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate the field names."""
        object.__setattr__(self, "fields", _names(self.fields, "GaussianBlock fields"))
        if len(self.fields) < 2:
            raise StructureError("GaussianBlock needs at least two fields.")


@dataclass(frozen=True)
class Sequence(Node):
    """A sequence model for one ordered field.

    Attributes:
        field: A field of role ``sequence`` or ``text_sequence``.
        family: ``"HiddenMarkovModel"`` or ``"MarkovChain"``.
        num_states: Hidden states for the HMM (ignored by ``MarkovChain``).
    """

    TYPE: ClassVar[str] = "sequence"
    field: str
    family: str = "HiddenMarkovModel"
    num_states: int = 2

    def __post_init__(self) -> None:
        """Validate the field, family, and state count."""
        _name(self.field, "Sequence field")
        if self.family not in SEQUENCE_FAMILIES:
            raise StructureError(
                f"Sequence family {self.family!r} is not supported. "
                f"Valid: {', '.join(SEQUENCE_FAMILIES)}."
            )
        _count(self.num_states, "Sequence num_states")


_REGISTRY: Dict[str, Type[Node]] = {
    cls.TYPE: cls
    for cls in (
        Composite,
        Mixture,
        Blocks,
        Coupled,
        Hierarchical,
        Keyed,
        TreeOverFields,
        GaussianBlock,
        Sequence,
    )
}
