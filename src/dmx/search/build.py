"""Build estimators and records from a schema and a structure node.

:func:`build_estimator` turns ``(schema, node)`` into a ``dmx.stats`` estimator;
:func:`node_records` turns ``(table, schema, node)`` into the records it
consumes. Together they replace ``schema.to_estimator`` and ``table.to_records``
for structures beyond ``composite`` and ``mixture``.

Per-field estimators come from :func:`dmx.tabular.families.build_estimator`, and
per-field record values from :func:`dmx.tabular.records.field_values`. This
module only arranges them, so a family added to ``dmx.tabular`` works here
without a change. The record shape of each node is in :mod:`dmx.search.structure`.

An unsupported node/field combination raises
:class:`~dmx.search.structure.StructureError` with a message that names the node
and the field. Nothing falls back silently.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from dmx.search.structure import (
    Blocks,
    Composite,
    Coupled,
    GaussianBlock,
    Hierarchical,
    Keyed,
    Mixture,
    Node,
    Sequence,
    StructureError,
    TreeOverFields,
)
from dmx.stats import (
    CategoricalEstimator,
    CompositeEstimator,
    ConditionalDistributionEstimator,
    HierarchicalMixtureEstimator,
    ICLTreeEstimator,
    JointMixtureEstimator,
    MixtureEstimator,
    MultivariateGaussianEstimator,
)
from dmx.stats.pdist import ParameterEstimator
from dmx.tabular.families import DEFAULT_PSEUDO_COUNT
from dmx.tabular.families import build_estimator as build_field_estimator
from dmx.tabular.families import effective_family, modeled_fields
from dmx.tabular.records import TableError, field_values
from dmx.tabular.schema import FieldSpec, Role, Schema, SchemaError
from dmx.tabular.table import Table

__all__ = ["build_estimator", "node_records", "node_fields", "composite_of"]

_COLLECTION_ROLES = (Role.SET, Role.SEQUENCE, Role.TEXT_SEQUENCE, Role.TEXT_BAG)
_SEQUENCE_ROLES = (Role.SEQUENCE, Role.TEXT_SEQUENCE)
_LEAVES = (Composite, Hierarchical, TreeOverFields, GaussianBlock, Sequence)


def _leaves(node: Node) -> List[Node]:
    if isinstance(node, _LEAVES):
        return [node]
    out: List[Node] = []
    for child in node.children():
        out.extend(_leaves(child))
    return out


def node_fields(schema: Schema, node: Node) -> Tuple[str, ...]:
    """Return the modeled fields a node uses, in the order it consumes them.

    A ``Composite`` with ``fields=None`` stands for every modeled field of the
    schema. The group field of a ``Keyed`` node is not included.

    Args:
        schema: The schema.
        node: The structure node.

    Returns:
        Field names, one entry per use.
    """
    names: List[str] = []
    for leaf in _leaves(node):
        if isinstance(leaf, Composite):
            leaf_names = leaf.fields
            if leaf_names is None:
                leaf_names = tuple(f.name for f in modeled_fields(schema))
            names.extend(leaf_names)
        elif isinstance(leaf, (Hierarchical, Sequence)):
            names.append(leaf.field)
        elif isinstance(leaf, (TreeOverFields, GaussianBlock)):
            names.extend(leaf.fields)
    return tuple(names)


def composite_of(node: Node, what: str = "This diagnostic") -> Composite:
    """Return the ``Composite`` of a ``Composite`` or ``Mixture(Composite)`` node.

    Diagnostics that read per-field values out of a model share this check.

    Args:
        node: The structure node.
        what: Subject of the error message, for example ``"Per-field diagnostics"``.

    Returns:
        The composite (the node itself, or the mixture's child).

    Raises:
        StructureError: If the node is neither of the two supported shapes.
    """
    if isinstance(node, Composite):
        return node
    if isinstance(node, Mixture) and isinstance(node.child, Composite):
        return node.child
    inner = f"({type(node.child).__name__})" if isinstance(node, Mixture) else ""
    raise StructureError(
        f"{what} support Composite and Mixture(Composite), not "
        f"{type(node).__name__}{inner}."
    )


def _keyed_nodes(node: Node) -> List[Keyed]:
    out = [node] if isinstance(node, Keyed) else []
    for child in node.children():
        out.extend(_keyed_nodes(child))
    return out


def _validate(schema: Schema, node: Node) -> None:
    if not isinstance(node, Node):
        raise StructureError(f"Expected a structure node, got {type(node).__name__}.")
    leaves = _leaves(node)
    open_ended = [
        lf for lf in leaves if isinstance(lf, Composite) and lf.fields is None
    ]
    if open_ended and len(leaves) > 1:
        raise StructureError(
            "Composite(fields=None) means every modeled field, so it cannot be "
            "combined with other nodes. List the fields of each block."
        )
    modeled = {f.name for f in modeled_fields(schema)}
    names = node_fields(schema, node)
    for name in names:
        if name not in schema:
            raise StructureError(
                f"Field {name!r} is not in the schema. Fields: {list(schema.names)}."
            )
        if name not in modeled:
            raise StructureError(
                f"Field {name!r} is not modeled (role ignored or family Ignored); "
                "give it a role and family first."
            )
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise StructureError(f"Fields used by more than one node: {dup}.")
    for keyed in _keyed_nodes(node):
        if keyed.group_field not in schema:
            raise StructureError(
                f"Keyed group_field {keyed.group_field!r} is not in the schema."
            )
        if keyed.group_field in names:
            raise StructureError(
                f"Keyed group_field {keyed.group_field!r} is also modeled by a node."
            )
    if not names:
        raise StructureError("The structure uses no fields.")


def _field(schema: Schema, name: str, node: Node) -> FieldSpec:
    spec = schema[name]
    if isinstance(node, Sequence):
        spec = _sequence_spec(spec, node)
    return spec


def _sequence_spec(spec: FieldSpec, node: Sequence) -> FieldSpec:
    if spec.role not in _SEQUENCE_ROLES:
        raise StructureError(
            f"Sequence field {spec.name!r} has role {spec.role.value!r}; it needs "
            "role 'sequence' or 'text_sequence'."
        )
    options = dict(spec.options)
    options["num_states"] = node.num_states
    try:
        return replace(spec, family=node.family, options=options)
    except SchemaError as exc:
        raise StructureError(str(exc)) from None


def _field_estimator(spec: FieldSpec, pseudo_count: Optional[float]) -> Any:
    try:
        return build_field_estimator(spec, pseudo_count=pseudo_count)
    except SchemaError as exc:
        raise StructureError(str(exc)) from None


def _check_tree(schema: Schema, node: TreeOverFields) -> None:
    for name in node.fields:
        spec = schema[name]
        fam = effective_family(spec)
        lo = spec.options.get("min_val")
        hi = spec.options.get("max_val")
        if fam != "IntegerCategorical" or lo != 0 or hi is None:
            raise StructureError(
                f"TreeOverFields field {name!r} needs family 'IntegerCategorical' "
                "with options min_val=0 and max_val set (integer codes 0..max_val); "
                f"it has family {fam!r}, min_val={lo!r}, max_val={hi!r}."
            )
        if hi >= node.num_states:
            raise StructureError(
                f"TreeOverFields field {name!r} has max_val={hi}, which needs "
                f"num_states of at least {hi + 1}; the node has {node.num_states}."
            )
        if spec.optional:
            raise StructureError(
                f"TreeOverFields field {name!r} is optional; the tree needs "
                "every value present."
            )


def _check_gaussian_block(schema: Schema, node: GaussianBlock) -> None:
    for name in node.fields:
        spec = schema[name]
        fam = effective_family(spec)
        if fam != "Gaussian":
            raise StructureError(
                f"GaussianBlock field {name!r} has family {fam!r}; it needs "
                "family 'Gaussian'. Swap the family first (for example, take the "
                "log of a positive field)."
            )
        if spec.optional:
            raise StructureError(
                f"GaussianBlock field {name!r} is optional; the multivariate "
                "Gaussian needs every value present."
            )


def _est_composite(schema: Schema, node: Composite, pc: Optional[float]) -> Any:
    names = node_fields(schema, node)
    return CompositeEstimator([_field_estimator(schema[n], pc) for n in names])


def _est_sequence(schema: Schema, node: Sequence, pc: Optional[float]) -> Any:
    return _field_estimator(_field(schema, node.field, node), pc)


def _est_mixture(schema: Schema, node: Mixture, pc: Optional[float]) -> Any:
    return MixtureEstimator([_estimator(schema, node.child, pc)] * node.k)


def _est_blocks(schema: Schema, node: Blocks, pc: Optional[float]) -> Any:
    return CompositeEstimator([_estimator(schema, c, pc) for c in node.children_])


def _est_coupled(schema: Schema, node: Coupled, pc: Optional[float]) -> Any:
    left = _estimator(schema, node.left, pc)
    right = _estimator(schema, node.right, pc)
    return JointMixtureEstimator([left] * node.k_left, [right] * node.k_right)


def _est_hierarchical(schema: Schema, node: Hierarchical, pc: Optional[float]) -> Any:
    spec = schema[node.field]
    if spec.role not in _COLLECTION_ROLES:
        raise StructureError(
            f"Hierarchical field {spec.name!r} has role {spec.role.value!r}; it "
            "needs a collection field (role set, sequence, text_sequence or "
            "text_bag). Use Mixture for flat records."
        )
    topic = CategoricalEstimator(pseudo_count=spec.options.get("pseudo_count", pc))
    return HierarchicalMixtureEstimator([topic] * node.k_inner, node.k_outer)


def _est_keyed(schema: Schema, node: Keyed, pc: Optional[float]) -> Any:
    mix = node.child
    assert isinstance(mix, Mixture)  # enforced by Keyed.__post_init__
    comp = _estimator(schema, mix.child, pc)
    by_group: Dict[Any, ParameterEstimator] = {
        g: MixtureEstimator([comp] * mix.k, keys=(None, node.key)) for g in node.groups
    }
    return ConditionalDistributionEstimator(by_group)


def _est_gaussian_block(
    schema: Schema, node: GaussianBlock, _pc: Optional[float]
) -> Any:
    # No smoothing: the multivariate Gaussian has no data-free prior to shrink to.
    _check_gaussian_block(schema, node)
    return MultivariateGaussianEstimator(dim=len(node.fields))


def _est_tree(schema: Schema, node: TreeOverFields, pc: Optional[float]) -> Any:
    _check_tree(schema, node)
    return ICLTreeEstimator(
        num_features=len(node.fields), num_states=node.num_states, pseudo_count=pc
    )


_ESTIMATORS: Dict[type, Callable[[Schema, Any, Optional[float]], Any]] = {
    Composite: _est_composite,
    Sequence: _est_sequence,
    Mixture: _est_mixture,
    Blocks: _est_blocks,
    Coupled: _est_coupled,
    Hierarchical: _est_hierarchical,
    Keyed: _est_keyed,
    TreeOverFields: _est_tree,
    GaussianBlock: _est_gaussian_block,
}


def _estimator(schema: Schema, node: Node, pc: Optional[float]) -> Any:
    build = _ESTIMATORS.get(type(node))
    if build is None:
        raise StructureError(f"Unsupported node type {type(node).__name__}.")
    return build(schema, node, pc)


def build_estimator(
    schema: Schema,
    node: Node,
    *,
    pseudo_count: Optional[float] = DEFAULT_PSEUDO_COUNT,
) -> Any:
    """Build a ``dmx.stats`` estimator for a structure node.

    Args:
        schema: The schema. Fields with no ``family`` use the role's default.
        node: The structure node.
        pseudo_count: Smoothing mass passed to the per-field estimators.

    Returns:
        The estimator. Fit it on the records from :func:`node_records`.

    Raises:
        StructureError: If the node uses an unknown, unmodeled, or repeated
            field, or a node does not fit the field's role or family.
    """
    _validate(schema, node)
    return _estimator(schema, node, pseudo_count)


def _group_value(value: Any) -> Any:
    value = value.item() if isinstance(value, np.generic) else value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _column(table: Table, spec: FieldSpec, family: str) -> List[Any]:
    if spec.name not in table.columns:
        raise StructureError(
            f"Field {spec.name!r} is not a column of the table. "
            f"Columns: {list(table.columns)}."
        )
    try:
        return field_values(table.column(spec.name), spec, family)
    except TableError as exc:
        raise StructureError(str(exc)) from None


def _rec_composite(table: Table, schema: Schema, node: Composite) -> List[Any]:
    names = node_fields(schema, node)
    cols = [_column(table, schema[n], effective_family(schema[n])) for n in names]
    return list(zip(*cols))


def _rec_sequence(table: Table, schema: Schema, node: Sequence) -> List[Any]:
    spec = _field(schema, node.field, node)
    return _column(table, spec, effective_family(spec))


def _rec_mixture(table: Table, schema: Schema, node: Mixture) -> List[Any]:
    return _records(table, schema, node.child)


def _rec_blocks(table: Table, schema: Schema, node: Node) -> List[Any]:
    parts = [_records(table, schema, c) for c in node.children()]
    return list(zip(*parts))


def _rec_hierarchical(table: Table, schema: Schema, node: Hierarchical) -> List[Any]:
    return _column(table, schema[node.field], "Sequence")


def _rec_keyed(table: Table, schema: Schema, node: Keyed) -> List[Any]:
    gname = node.group_field
    if gname not in table.columns:
        raise StructureError(f"Group column {gname!r} is not in the table.")
    group_col = [_group_value(v) for v in table.column(gname).tolist()]
    unseen = sorted({str(g) for g in group_col if g not in node.groups})
    if unseen:
        raise StructureError(
            f"Group column {gname!r} has values {unseen} that are not in the "
            f"Keyed node's groups {list(node.groups)}."
        )
    return list(zip(group_col, _records(table, schema, node.child)))


def _rec_tree(table: Table, schema: Schema, node: TreeOverFields) -> List[Any]:
    cols = [_column(table, schema[n], "IntegerCategorical") for n in node.fields]
    return [list(row) for row in zip(*cols)]


def _rec_gaussian_block(table: Table, schema: Schema, node: GaussianBlock) -> List[Any]:
    cols = [_column(table, schema[n], "Gaussian") for n in node.fields]
    return [np.asarray(row, dtype=float) for row in zip(*cols)]


_RECORDS: Dict[type, Callable[[Table, Schema, Any], List[Any]]] = {
    Composite: _rec_composite,
    Sequence: _rec_sequence,
    Mixture: _rec_mixture,
    Blocks: _rec_blocks,
    Coupled: _rec_blocks,
    Hierarchical: _rec_hierarchical,
    Keyed: _rec_keyed,
    TreeOverFields: _rec_tree,
    GaussianBlock: _rec_gaussian_block,
}


def _records(table: Table, schema: Schema, node: Node) -> List[Any]:
    rows = _RECORDS.get(type(node))
    if rows is None:
        raise StructureError(f"Unsupported node type {type(node).__name__}.")
    return rows(table, schema, node)


def node_records(table: Table, schema: Schema, node: Node) -> List[Any]:
    """Regroup a table's rows into the records a structure node consumes.

    Args:
        table: The loaded table.
        schema: The schema the node was built with.
        node: The structure node.

    Returns:
        One record per row. The shape follows the node (see
        :mod:`dmx.search.structure`): a tuple per field for ``Composite``, one
        entry per block for ``Blocks`` and ``Coupled``, ``(group, record)`` for
        ``Keyed``, an integer list for ``TreeOverFields``, and a float vector
        for ``GaussianBlock``.

    Raises:
        StructureError: If the node is invalid for the schema, a column is
            missing or cannot be converted, or a group value is unknown.
    """
    _validate(schema, node)
    for leaf in _leaves(node):
        if isinstance(leaf, TreeOverFields):
            _check_tree(schema, leaf)
        elif isinstance(leaf, GaussianBlock):
            _check_gaussian_block(schema, leaf)
    return _records(table, schema, node)
