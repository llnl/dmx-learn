"""Tests for moves proposed from diagnostics (#234)."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

from dmx.search import (
    MOVE_KINDS,
    Blocks,
    Composite,
    GaussianBlock,
    Keyed,
    Mixture,
    SearchSteering,
    TreeOverFields,
    propose_moves,
)
from dmx.tabular import FieldSpec, Schema, Table
from dmx.tabular.schema import Role
from tests.agent_bench.generators import make_case

SEED = 3


def _table(name: str, seed: int = 0) -> Table:
    case = make_case(name, seed=seed)
    return Table(pd.DataFrame(case.train, columns=list(case.field_names)))


def _kinds(moves: Any) -> List[str]:
    return [m.kind for m in moves.moves]


def _wrong_schema() -> Schema:
    return Schema(
        [
            FieldSpec("amount", Role.CONTINUOUS, family="Gaussian"),
            FieldSpec("cat", Role.CATEGORICAL),
        ]
    )


def _k(move: Any) -> int:
    """Number of components of a move's mixture node."""
    assert isinstance(move.node, Mixture)
    return int(move.node.k)


def _diagnostic_moves(moves: Any, kind: str) -> List[Any]:
    """Moves of ``kind`` that a diagnostic (not the K neighbors) proposed."""
    return [
        m
        for m in moves.moves
        if m.kind == kind and m.trigger["diagnostic"] != "k_neighbor"
    ]


def test_swap_family_move_and_quiet_case() -> None:
    """A Gaussian on log-normal data gives a swap; the right family gives none."""
    table = _table("wrong_family")
    node = Mixture(Composite(), 2)
    wrong = propose_moves(table, _wrong_schema(), node, seed=SEED)
    swaps = [m for m in wrong.moves if m.kind == "swap_family"]
    assert len(swaps) == 1
    move = swaps[0]
    assert move.trigger["field"] == "amount" and move.trigger["to"] == "LogGaussian"
    assert move.schema["amount"].family == "LogGaussian"
    assert move.schema["amount"].role is Role.POSITIVE_CONTINUOUS
    assert move.node == node
    assert _wrong_schema()["amount"].family == "Gaussian"  # the input is untouched

    right = propose_moves(table, table.infer_schema(), node, seed=SEED)
    assert "swap_family" not in _kinds(right)


def test_change_k_down_on_duplicates_and_quiet_when_right() -> None:
    """K=5 on K=3 data proposes fewer components; K=3 proposes none from health."""
    table = _table("planted_k")
    schema = table.infer_schema()
    over = propose_moves(table, schema, Mixture(Composite(), 5), seed=SEED)
    down = [m for m in _diagnostic_moves(over, "change_k") if _k(m) < 5]
    assert down and (down[0].trigger["duplicates"] or down[0].trigger["empty"])
    assert all(_k(m) >= 2 for m in down)

    right = propose_moves(table, schema, Mixture(Composite(), 3), seed=SEED)
    assert not _diagnostic_moves(right, "change_k")
    assert not {"drop_field", "split_blocks", "keyed_sharing"} & set(_kinds(right))


def test_change_k_up_when_posteriors_are_ambiguous() -> None:
    """Overlapping components (high posterior entropy) propose one more component."""
    rs = np.random.RandomState(0)
    z = rs.randint(0, 2, 600)
    table = Table(pd.DataFrame({"x": rs.normal(1.0 * z, 1.0), "y": rs.normal(1.0 * z)}))
    moves = propose_moves(table, table.infer_schema(), Mixture(Composite(), 2), seed=1)
    up = [
        m
        for m in _diagnostic_moves(moves, "change_k")
        if "ambiguous_fraction" in m.trigger
    ]
    assert up and _k(up[0]) == 3


def test_k_range_bounds_every_change_k() -> None:
    """No proposed K leaves ``k_range``."""
    table = _table("planted_k")
    steering = SearchSteering(k_range=(3, 4))
    moves = propose_moves(
        table,
        table.infer_schema(),
        Mixture(Composite(), 4),
        seed=SEED,
        steering=steering,
    )
    ks = [_k(m) for m in moves.moves if m.kind == "change_k"]
    assert ks and all(3 <= k <= 4 for k in ks)


def test_drop_field_moves_irrelevant_field_out_of_the_mixture() -> None:
    """The noise field leaves the mixture; a clean case drops nothing."""
    table = _table("redundant_field")
    schema = table.infer_schema()
    moves = propose_moves(table, schema, Mixture(Composite(), 3), seed=SEED)
    drops = [m for m in moves.moves if m.kind == "drop_field"]
    assert len(drops) == 1
    node = drops[0].node
    assert isinstance(node, Blocks)
    assert node.children_[0] == Mixture(Composite(("x", "cat")), 3)
    assert node.children_[1] == Composite(("noise",))
    assert drops[0].trigger["irrelevant"].keys() == {"noise"}

    clean = _table("planted_k")
    quiet = propose_moves(clean, clean.infer_schema(), Mixture(Composite(), 3), seed=1)
    assert "drop_field" not in _kinds(quiet)


def test_split_blocks_from_residual_dependence_and_quiet_case() -> None:
    """The coupled pair gets its own block; a fitted mixture proposes no split."""
    table = _table("dependent_fields")
    schema = table.infer_schema()
    moves = propose_moves(table, schema, Composite(), seed=SEED)
    splits = [m for m in moves.moves if m.kind == "split_blocks"]
    assert len(splits) == 2
    node = splits[0].node
    assert isinstance(node, Blocks)
    assert node.children_[0] == Mixture(Composite(("u", "v")), 2)
    assert node.children_[1] == Composite(("cat",))
    assert splits[0].trigger["fields"] == ["u", "v"] and splits[0].trigger["gap"] > 0

    planted = _table("planted_k")
    quiet = propose_moves(
        planted, planted.infer_schema(), Mixture(Composite(), 3), seed=1
    )
    assert "split_blocks" not in _kinds(quiet)


def test_gaussian_block_move_for_gaussian_pair() -> None:
    """A flagged Gaussian pair also gets a one-component full-covariance block."""
    table = _table("dependent_fields")
    schema = table.infer_schema()
    moves = propose_moves(table, schema, Composite(), seed=SEED)
    splits = [m for m in moves.moves if m.kind == "split_blocks"]
    mvn = [m for m in splits if "gaussian_block" in m.node.to_json()]
    assert [m.node for m in mvn] == [
        Blocks((GaussianBlock(("u", "v")), Composite(("cat",))))
    ]
    assert mvn[0].trigger == splits[0].trigger
    assert "full-covariance" in mvn[0].description

    # Inside a mixture the rest may stay a mixture or become independent.
    inside = propose_moves(table, schema, Mixture(Composite(), 2), seed=SEED)
    kids = [
        m.node.children_[1]
        for m in inside.moves
        if m.kind == "split_blocks"
        and isinstance(m.node, Blocks)
        and isinstance(m.node.children_[0], GaussianBlock)
    ]
    assert set(kids) <= {Composite(("cat",)), Mixture(Composite(("cat",)), 2)}

    forbidden = propose_moves(
        table,
        schema,
        Composite(),
        seed=SEED,
        steering=SearchSteering(forbid=("split_blocks",)),
    )
    assert "split_blocks" not in _kinds(forbidden)


def test_no_gaussian_block_for_a_non_gaussian_pair() -> None:
    """A flagged pair that is not all Gaussian gets only the mixture block."""
    case = make_case("dependent_fields", seed=0)
    frame = pd.DataFrame(case.train, columns=list(case.field_names))
    frame["v"] = np.exp(frame["v"])
    table = Table(frame)
    schema = table.infer_schema().set_family("v", "LogGaussian")
    moves = propose_moves(table, schema, Composite(), seed=SEED)
    assert all("gaussian_block" not in m.node.to_json() for m in moves.moves)


def test_tree_edge_for_integer_coded_fields() -> None:
    """Dependent integer-coded fields get a tree move beside the block move."""
    rs = np.random.RandomState(0)
    a = rs.randint(0, 3, 800)
    b = (a + (rs.rand(800) < 0.1) * rs.randint(1, 3, 800)) % 3
    table = Table(pd.DataFrame({"a": a, "b": b, "c": rs.normal(size=800)}))
    opts: Dict[str, Any] = {"min_val": 0, "max_val": 2}
    schema = Schema(
        [
            FieldSpec("a", Role.CATEGORICAL, family="IntegerCategorical", options=opts),
            FieldSpec("b", Role.CATEGORICAL, family="IntegerCategorical", options=opts),
            FieldSpec("c", Role.CONTINUOUS),
        ]
    )
    moves = propose_moves(table, schema, Composite(), seed=SEED)
    trees = [m for m in moves.moves if m.kind == "tree_edge"]
    assert len(trees) == 1
    node = trees[0].node
    assert isinstance(node, Blocks) and node.children_[0] == TreeOverFields(
        ("a", "b"), 3
    )
    assert "split_blocks" in _kinds(moves)

    plain = propose_moves(
        _table("dependent_fields"),
        _table("dependent_fields").infer_schema(),
        Composite(),
        seed=SEED,
    )
    assert "tree_edge" not in _kinds(plain)


def test_keyed_sharing_for_group_weights_and_quiet_when_shuffled() -> None:
    """Group-specific weights propose Keyed; shuffled labels do not."""
    table = _table("group_weights")
    schema = table.infer_schema()
    schema.set_role("group", "group_key")
    moves = propose_moves(table, schema, Mixture(Composite(), 2), seed=SEED)
    keyed = [m for m in moves.moves if m.kind == "keyed_sharing"]
    assert len(keyed) == 1
    node = keyed[0].node
    assert isinstance(node, Keyed)
    assert node.groups == ("g0", "g1", "g2") and node.group_field == "group"
    assert node.child == Mixture(Composite(("x", "cat")), 2)

    shuffled = Table(
        table.df.assign(group=np.random.RandomState(0).permutation(table.df["group"]))
    )
    quiet = propose_moves(shuffled, schema, Mixture(Composite(), 2), seed=SEED)
    assert "keyed_sharing" not in _kinds(quiet)


def test_forbid_and_fixed_families_are_obeyed() -> None:
    """Forbidden kinds and fixed families never produce a move."""
    table = _table("wrong_family")
    node = Mixture(Composite(), 2)
    forbid = SearchSteering(forbid=("swap_family",))
    assert "swap_family" not in _kinds(
        propose_moves(table, _wrong_schema(), node, seed=SEED, steering=forbid)
    )
    fixed = SearchSteering(fixed_families={"amount": "Gaussian"})
    assert "swap_family" not in _kinds(
        propose_moves(table, _wrong_schema(), node, seed=SEED, steering=fixed)
    )
    red = _table("redundant_field")
    no_k = SearchSteering(forbid=("change_k", "drop_field"))
    kinds = _kinds(
        propose_moves(
            red, red.infer_schema(), Mixture(Composite(), 5), seed=SEED, steering=no_k
        )
    )
    assert "change_k" not in kinds and "drop_field" not in kinds


def test_unsupported_node_is_a_leaf_with_a_reason() -> None:
    """A node without diagnostics yields no moves and says why."""
    table = _table("dependent_fields")
    node = Blocks((Mixture(Composite(("u", "v")), 2), Composite(("cat",))))
    result = propose_moves(table, table.infer_schema(), node, seed=SEED)
    assert not result.moves
    assert result.skipped and "Blocks" in result.skipped[0].reason


def test_proposals_are_reproducible() -> None:
    """The same seed gives the same moves in the same order."""
    table = _table("redundant_field")
    schema = table.infer_schema()
    node = Mixture(Composite(), 4)
    a = propose_moves(table, schema, node, seed=SEED)
    b = propose_moves(table, schema, node, seed=SEED)
    assert [(m.kind, m.node, m.trigger) for m in a.moves] == [
        (m.kind, m.node, m.trigger) for m in b.moves
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"forbid": ("nope",)},
        {"k_range": (1, 4)},
        {"k_range": (5, 3)},
        {"objective": "mse"},
        {"beam_width": 0},
        {"max_depth": -1},
        {"time_budget": 0.0},
        {"k_folds": 1},
    ],
)
def test_steering_rejects_bad_arguments(kwargs: Dict[str, Any]) -> None:
    """Invalid steering raises ``ValueError`` with a clear message."""
    with pytest.raises(ValueError):
        SearchSteering(**kwargs)


def test_move_kinds_listed() -> None:
    """Every kind the table names exists."""
    assert set(MOVE_KINDS) == {
        "swap_family",
        "change_k",
        "tree_edge",
        "split_blocks",
        "keyed_sharing",
        "drop_field",
    }


def test_unused_optional_import_guard() -> None:
    """``propose_moves`` takes an optional steering (default is permissive)."""
    table = _table("planted_k")
    out: Optional[Any] = propose_moves(
        table, table.infer_schema(), Mixture(Composite(), 3), seed=SEED
    )
    assert out is not None
