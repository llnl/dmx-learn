"""Search moves proposed from diagnostics (#234, decision D28).

A *move* turns one candidate ``(schema, node)`` into another and carries the
diagnostic that triggered it, with its numbers. The move table follows the
roadmap (section 6.3); the code decides, never a prompt (D2):

==========================  ================================================
Diagnostic                  Move
==========================  ================================================
per-field swap suggestion   ``swap_family``: change one field's family
empty or duplicate comps    ``change_k``: fewer components
posterior entropy high      ``change_k``: one more component
irrelevant field            ``drop_field``: move it out of the mixture
residual dependence pair    ``split_blocks``: put the fields in their own
                            block (a mixture, and a full-covariance
                            ``GaussianBlock`` when all are Gaussian), or
                            ``tree_edge`` for integer-coded fields
group-weight divergence     ``keyed_sharing``: group weights, shared components
none (K neighbors)          ``change_k``: K - 1 and K + 1, judged by score alone
==========================  ================================================

Only ``Composite`` and ``Mixture(Composite)`` candidates have diagnostics (#359,
#362, #365). Any other node is a leaf of the search: it is scored but yields no
moves, and :func:`propose_moves` says so in ``skipped``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from dmx.search.build import build_estimator, composite_of, node_fields, node_records
from dmx.search.component_health import ComponentHealth, diagnose_components
from dmx.search.field_diagnostics import diagnose_fields
from dmx.search.fit import OBJECTIVES, derive_seed
from dmx.search.residual_dependence import ResidualDependence, residual_dependence
from dmx.search.structure import (
    Blocks,
    Composite,
    GaussianBlock,
    Keyed,
    Mixture,
    Node,
    StructureError,
    TreeOverFields,
)
from dmx.tabular import Schema, Table
from dmx.tabular.families import effective_family
from dmx.tabular.records import TableError
from dmx.tabular.schema import Role, SchemaError

__all__ = [
    "MOVE_KINDS",
    "MAX_SPLITS",
    "Move",
    "Proposal",
    "SearchSteering",
    "Skipped",
    "propose_moves",
]

MOVE_KINDS = (
    "swap_family",
    "change_k",
    "tree_edge",
    "split_blocks",
    "keyed_sharing",
    "drop_field",
)
"""Every kind of move; ``SearchSteering.forbid`` takes these names."""

MAX_SPLITS = 2
"""Most dependent field groups turned into a block move per candidate."""


@dataclass(frozen=True)
class SearchSteering:
    """The arguments that steer the search (the LLM sets these, code obeys).

    Attributes:
        forbid: Move kinds the search must not use (see :data:`MOVE_KINDS`).
        fixed_families: Field name to family: the field is set to that family at
            every root and is never swapped.
        start_nodes: Extra root nodes to search from (a pinned structure).
        k_range: Smallest and largest number of mixture components.
        objective: One of :data:`dmx.search.fit.OBJECTIVES`.
        beam_width: Candidates kept per level.
        max_depth: Most moves from a root.
        max_fits: Most candidates fitted and scored (a deterministic budget).
        time_budget: Wall-clock seconds, or ``None``. Where it cuts the search
            can differ between runs; ``max_fits`` cannot.
        k_folds: Folds for the held-out objective.
        max_its: Most EM iterations per fit.
    """

    forbid: Tuple[str, ...] = ()
    fixed_families: Mapping[str, str] = field(default_factory=dict)
    start_nodes: Tuple[Node, ...] = ()
    k_range: Tuple[int, int] = (2, 8)
    objective: str = "heldout_ll"
    beam_width: int = 3
    max_depth: int = 4
    max_fits: int = 40
    time_budget: Optional[float] = None
    k_folds: int = 3
    max_its: int = 30

    def __post_init__(self) -> None:
        """Validate the arguments."""
        object.__setattr__(self, "forbid", tuple(self.forbid))
        object.__setattr__(self, "start_nodes", tuple(self.start_nodes))
        object.__setattr__(self, "fixed_families", dict(self.fixed_families))
        bad = sorted(set(self.forbid) - set(MOVE_KINDS))
        if bad:
            raise ValueError(
                f"Unknown move kinds {bad}. Valid: {', '.join(MOVE_KINDS)}."
            )
        if self.objective not in OBJECTIVES:
            raise ValueError(
                f"Unknown objective {self.objective!r}. Valid: {', '.join(OBJECTIVES)}."
            )
        lo, hi = self.k_range
        if not 2 <= lo <= hi:
            raise ValueError(f"k_range must satisfy 2 <= low <= high, got {(lo, hi)}.")
        for name in ("beam_width", "max_fits", "k_folds", "max_its"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1.")
        if self.k_folds < 2:
            raise ValueError("k_folds must be at least 2.")
        if self.max_depth < 0:
            raise ValueError("max_depth must not be negative.")
        if self.time_budget is not None and self.time_budget <= 0:
            raise ValueError("time_budget must be positive seconds or None.")

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-ready dict of the arguments."""
        return {
            "forbid": list(self.forbid),
            "fixed_families": dict(self.fixed_families),
            "start_nodes": [n.to_dict() for n in self.start_nodes],
            "k_range": list(self.k_range),
            "objective": self.objective,
            "beam_width": self.beam_width,
            "max_depth": self.max_depth,
            "max_fits": self.max_fits,
            "time_budget": self.time_budget,
            "k_folds": self.k_folds,
            "max_its": self.max_its,
        }


@dataclass(frozen=True, eq=False)
class Move:
    """One proposed change to a candidate.

    Attributes:
        kind: One of :data:`MOVE_KINDS`.
        description: One line saying what changes (for the report; the agent
            explains it).
        node: The structure node after the move.
        schema: The schema after the move (family swaps change it).
        trigger: The diagnostic that proposed the move and its numbers.
    """

    kind: str
    description: str
    node: Node
    schema: Schema
    trigger: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Skipped:
    """A move the diagnostics proposed that was not built.

    Attributes:
        kind: The move kind.
        reason: Why it was dropped.
    """

    kind: str
    reason: str


@dataclass(frozen=True)
class Proposal:
    """The moves proposed for one candidate.

    Attributes:
        moves: The valid moves, in a fixed order.
        skipped: Moves that were proposed but dropped, with the reason.
    """

    moves: Tuple[Move, ...] = ()
    skipped: Tuple[Skipped, ...] = ()


def _copy(schema: Schema) -> Schema:
    return Schema(schema.fields)


def _components(pairs: Sequence[Tuple[str, str]]) -> List[List[str]]:
    """Group fields linked by flagged pairs (first-seen order)."""
    groups: List[List[str]] = []
    for a, b in pairs:
        hit = [g for g in groups if a in g or b in g]
        merged = [x for g in hit for x in g]
        for g in hit:
            groups.remove(g)
        merged.extend(x for x in (a, b) if x not in merged)
        groups.append(merged)
    return groups


class _Builder:
    """Collects valid moves for one candidate and records the dropped ones."""

    def __init__(self, table: Table, steering: SearchSteering) -> None:
        self.table = table
        self.steering = steering
        self.moves: List[Move] = []
        self.skipped: List[Skipped] = []

    def allowed(self, kind: str) -> bool:
        return kind not in self.steering.forbid

    def add(
        self,
        kind: str,
        description: str,
        schema: Schema,
        node: Node,
        trigger: Dict[str, Any],
    ) -> None:
        try:
            build_estimator(schema, node)
            node_records(self.table, schema, node)
        except (SchemaError, TableError, ValueError) as exc:
            self.skipped.append(Skipped(kind, str(exc)))
            return
        self.moves.append(Move(kind, description, node, schema, trigger))


def _rest_block(node: Node, rest: Tuple[str, ...]) -> Node:
    """Return the node for the fields left after a block is carved out."""
    child = Composite(rest)
    return Mixture(child, node.k) if isinstance(node, Mixture) else child


def _swap_moves(
    bld: _Builder, table: Table, schema: Schema, node: Node, seed: int
) -> None:
    if not bld.allowed("swap_family"):
        return
    fixed = bld.steering.fixed_families
    diag = diagnose_fields(
        table,
        schema,
        node,
        k_folds=bld.steering.k_folds,
        max_its=bld.steering.max_its,
        seed=derive_seed(seed, "fields"),
    )
    for d in diag.suggestions:
        if d.field in fixed or d.best_family is None or d.best_role is None:
            continue
        new = _copy(schema)
        if d.best_role != d.current_role:
            new.set_role(d.field, d.best_role)
        new.set_family(d.field, d.best_family)
        bld.add(
            "swap_family",
            f"Swap {d.field!r} from {d.current_family} to {d.best_family}.",
            new,
            node,
            {
                "diagnostic": "field_diagnostics",
                "field": d.field,
                "from": d.current_family,
                "to": d.best_family,
                "gain": d.gain,
                "z": d.z,
            },
        )


def _k_moves(
    bld: _Builder, node: Mixture, health: ComponentHealth, schema: Schema
) -> None:
    if not bld.allowed("change_k"):
        return
    lo, hi = bld.steering.k_range
    removed = set(health.empty)
    for pair in health.duplicates:
        if pair.a not in removed and pair.b not in removed:
            removed.add(pair.b)
    targets: Dict[int, Dict[str, Any]] = {}
    if removed:
        trig = {
            "diagnostic": "component_health",
            "empty": list(health.empty),
            "duplicates": [(p.a, p.b, p.sym_kl) for p in health.duplicates],
        }
        for k_new in (node.k - len(removed), node.k - 1):
            targets.setdefault(max(lo, k_new), trig)
    if health.entropy.ambiguous:
        targets.setdefault(
            node.k + 1,
            {
                "diagnostic": "component_health",
                "ambiguous_fraction": health.entropy.ambiguous_fraction,
            },
        )
    # The K ladder at the roots is coarse, so the neighbors of K are tried too.
    # They are not driven by a diagnostic; held-out score alone judges them.
    for k_new in (node.k - 1, node.k + 1):
        targets.setdefault(k_new, {"diagnostic": "k_neighbor", "k": node.k})
    for k_new, trig in targets.items():
        if k_new == node.k or not lo <= k_new <= hi:
            continue
        bld.add(
            "change_k",
            f"Change K from {node.k} to {k_new}.",
            schema,
            replace(node, k=k_new),
            trig,
        )


def _drop_move(
    bld: _Builder,
    node: Mixture,
    names: Tuple[str, ...],
    health: ComponentHealth,
    schema: Schema,
) -> None:
    gone = tuple(f for f in names if f in health.irrelevant)
    if not bld.allowed("drop_field") or not gone:
        return
    keep = tuple(f for f in names if f not in gone)
    if not keep:
        bld.skipped.append(Skipped("drop_field", "Every field is irrelevant."))
        return
    mi = {r.field: r.mi for r in health.relevance if r.field in gone}
    bld.add(
        "drop_field",
        f"Move {list(gone)} out of the mixture.",
        schema,
        Blocks((Mixture(Composite(keep), node.k), Composite(gone))),
        {"diagnostic": "component_health", "irrelevant": mi},
    )


def _tree_states(schema: Schema, fields: Sequence[str]) -> Optional[int]:
    """Return ``num_states`` for integer-coded fields, or ``None``."""
    top = 0
    for name in fields:
        spec = schema[name]
        opts = spec.options
        if spec.family != "IntegerCategorical" or opts.get("min_val") != 0:
            return None
        if not isinstance(opts.get("max_val"), int):
            return None
        top = max(top, int(opts["max_val"]) + 1)
    return max(top, 2)


def _split_moves(
    bld: _Builder,
    node: Node,
    names: Tuple[str, ...],
    dep: ResidualDependence,
    schema: Schema,
) -> None:
    flagged = dep.flagged
    if not flagged:
        return
    k_block = node.k if isinstance(node, Mixture) else 2
    groups = _components([(p.field_a, p.field_b) for p in flagged])
    for group in groups[:MAX_SPLITS]:
        block = tuple(f for f in names if f in group)
        rest = tuple(f for f in names if f not in group)
        gap = max(p.gap for p in flagged if p.field_a in block and p.field_b in block)
        trig = {"diagnostic": "residual_dependence", "fields": list(block), "gap": gap}
        if not rest:
            bld.skipped.append(
                Skipped("split_blocks", f"{list(block)} are every field of the node.")
            )
            continue
        other = _rest_block(node, rest)
        if bld.allowed("split_blocks"):
            bld.add(
                "split_blocks",
                f"Put {list(block)} in their own block.",
                schema,
                Blocks((Mixture(Composite(block), k_block), other)),
                trig,
            )
            if all(effective_family(schema[f]) == "Gaussian" for f in block):
                # The block is one component; the rest keeps its mixture or not.
                for rest_node in dict.fromkeys((Composite(rest), other)):
                    bld.add(
                        "split_blocks",
                        f"Model {list(block)} as one full-covariance Gaussian.",
                        schema,
                        Blocks((GaussianBlock(block), rest_node)),
                        trig,
                    )
        states = _tree_states(schema, block)
        if bld.allowed("tree_edge") and states is not None:
            bld.add(
                "tree_edge",
                f"Join {list(block)} with a dependency tree.",
                schema,
                Blocks((TreeOverFields(block, states), other)),
                trig,
            )


def _keyed_move(
    bld: _Builder,
    table: Table,
    schema: Schema,
    node: Mixture,
    names: Tuple[str, ...],
    health: ComponentHealth,
) -> None:
    if not bld.allowed("keyed_sharing") or not health.group_flagged:
        return
    gf = health.group_field
    assert gf is not None  # group_flagged implies a group field
    groups = sorted({_py(v) for v in table.column(gf).dropna()}, key=str)
    bld.add(
        "keyed_sharing",
        f"Give each {gf!r} group its own weights over shared components.",
        schema,
        Keyed(Mixture(Composite(names), node.k), gf, tuple(groups)),
        {
            "diagnostic": "component_health",
            "group_field": gf,
            "divergence": health.group_total,
            "floor": health.group_total_floor,
        },
    )


def _py(value: Any) -> Any:
    value = value.item() if hasattr(value, "item") else value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _group_field(schema: Schema) -> Optional[str]:
    for spec in schema:
        if spec.role is Role.GROUP_KEY:
            return spec.name
    return None


def propose_moves(
    table: Table,
    schema: Schema,
    node: Node,
    *,
    seed: int,
    steering: Optional[SearchSteering] = None,
    model: Optional[Any] = None,
) -> Proposal:
    """Run the diagnostics on a candidate and turn their flags into moves.

    Args:
        table: The loaded table.
        schema: The candidate's schema.
        node: The candidate's node. Only ``Composite`` and ``Mixture(Composite)``
            have diagnostics; any other node returns no moves.
        seed: Seed for the diagnostics. Each one derives its own from it.
        steering: Forbidden kinds, fixed families and the K range.
        model: The candidate's model fitted to all rows, if the caller has it;
            the diagnostics fit it themselves otherwise.

    Returns:
        The moves and the proposals that were dropped.
    """
    steer = steering or SearchSteering()
    bld = _Builder(table, steer)
    try:
        composite_of(node, "Moves are proposed for")
    except StructureError as exc:
        return Proposal((), (Skipped("*", str(exc)),))
    names = node_fields(schema, node)

    _swap_moves(bld, table, schema, node, seed)
    if isinstance(node, Mixture):
        gf = _group_field(schema) if bld.allowed("keyed_sharing") else None
        health = diagnose_components(
            table,
            schema,
            node,
            group_field=gf,
            model=model,
            max_its=steer.max_its,
            seed=derive_seed(seed, "components"),
        )
        _k_moves(bld, node, health, schema)
        _drop_move(bld, node, names, health, schema)
        _keyed_move(bld, table, schema, node, names, health)
    if len(names) >= 2 and (bld.allowed("split_blocks") or bld.allowed("tree_edge")):
        dep = residual_dependence(
            table,
            schema,
            node,
            model=model,
            max_its=steer.max_its,
            seed=derive_seed(seed, "dependence"),
        )
        _split_moves(bld, node, names, dep, schema)
    return Proposal(tuple(bld.moves), tuple(bld.skipped))
