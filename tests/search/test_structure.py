"""Tests for ``dmx.search`` structure nodes and builder (#233)."""

import json
from typing import Any, List

import numpy as np
import pandas as pd
import pytest

from dmx.search import (
    STRUCTURE_VERSION,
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
    build_estimator,
    node_fields,
    node_records,
)
from dmx.stats import (
    CompositeEstimator,
    ConditionalDistributionEstimator,
    HierarchicalMixtureEstimator,
    ICLTreeEstimator,
    JointMixtureEstimator,
    MixtureEstimator,
    MultivariateGaussianEstimator,
)
from dmx.tabular import FieldSpec, Role, Schema, load_table
from dmx.utils.estimation import optimize

N = 240
SEED = 7


@pytest.fixture(scope="module", name="table")
def fixture_table() -> Any:
    """Mixed table: two latent classes, a group, a set, a sequence, int codes."""
    rng = np.random.RandomState(SEED)
    z = rng.randint(0, 2, N)
    g = rng.randint(0, 3, N)
    pools = (list("pqr"), list("rst"))
    seqs = [",".join(rng.choice(["u", "v"] if zi else ["v", "w"], size=4)) for zi in z]
    df = pd.DataFrame(
        {
            "x": rng.normal(4.0 * z, 1.0),
            "y": rng.normal(-3.0 * z, 1.0),
            "c": [str(rng.choice(pools[zi])) for zi in z],
            "n": rng.poisson(2.0 + 3.0 * z),
            "grp": [f"g{i}" for i in g],
            "items": [",".join(rng.choice(pools[zi], size=3)) for zi in z],
            "seq": seqs,
            "a": (z + (rng.rand(N) < 0.2)) % 2,
            "b": (z + (rng.rand(N) < 0.2)) % 2,
        }
    )
    return load_table(df)


@pytest.fixture(scope="module", name="schema")
def fixture_schema() -> Schema:
    """Schema with an explicit role for every column."""
    return Schema(
        [
            FieldSpec("x", Role.CONTINUOUS),
            FieldSpec("y", Role.CONTINUOUS),
            FieldSpec("c", Role.CATEGORICAL),
            FieldSpec("n", Role.COUNT),
            FieldSpec("grp", Role.GROUP_KEY),
            FieldSpec("items", Role.SET),
            FieldSpec("seq", Role.SEQUENCE, options={"num_states": 2}),
            FieldSpec(
                "a",
                Role.CATEGORICAL,
                family="IntegerCategorical",
                options={"min_val": 0, "max_val": 1},
            ),
            FieldSpec(
                "b",
                Role.CATEGORICAL,
                family="IntegerCategorical",
                options={"min_val": 0, "max_val": 1},
            ),
        ]
    )


def _nodes() -> List[Node]:
    comp = Composite(("x", "y"))
    mix = Mixture(Composite(("x", "c")), 2)
    return [
        Composite(),
        Mixture(Mixture(Composite(("x", "y")), 2), 2),
        comp,
        mix,
        Blocks((Mixture(Composite(("x", "y")), 2), Mixture(Composite(("c", "n")), 2))),
        Coupled(Composite(("x", "y")), Composite(("c", "n")), 2, 3),
        Hierarchical("items", 2, 2),
        Keyed(Mixture(Composite(("x", "c")), 2), "grp", ("g0", "g1", "g2")),
        TreeOverFields(("a", "b"), 2),
        GaussianBlock(("x", "y")),
        Mixture(GaussianBlock(("x", "y")), 2),
        Blocks((GaussianBlock(("x", "y")), Composite(("c",)))),
        Sequence("seq", "HiddenMarkovModel", 2),
        Sequence("seq", "MarkovChain"),
        Blocks((Sequence("seq"), Mixture(Blocks((comp, Composite(("c",)))), 3))),
    ]


@pytest.mark.parametrize("node", _nodes(), ids=lambda n: n.TYPE)
def test_json_round_trip(node: Node) -> None:
    """Every node type round-trips through JSON, nested or not."""
    text = node.to_json()
    assert json.loads(text)["version"] == STRUCTURE_VERSION
    assert Node.from_json(text) == node
    assert Node.from_dict(node.to_dict()) == node


def _fit(schema: Schema, table: Any, node: Node) -> Any:
    est = build_estimator(schema, node)
    data = node_records(table, schema, node)
    assert len(data) == N
    model = optimize(
        data, est, max_its=5, rng=np.random.RandomState(SEED), verbose=False
    )
    assert model is not None
    enc = model.dist_to_encoder().seq_encode(data)
    assert np.all(np.isfinite(model.seq_log_density(enc)))
    return est


@pytest.mark.parametrize("node", _nodes(), ids=lambda n: n.TYPE)
def test_every_node_builds_and_fits(node: Node, schema: Schema, table: Any) -> None:
    """Every node type builds an estimator, regroups records, and fits."""
    if isinstance(node, Composite) and node.fields is None:
        schema = Schema([f for f in schema if f.name in ("x", "y", "c", "n")])
    est = _fit(schema, table, node)
    expect = {
        "composite": CompositeEstimator,
        "mixture": MixtureEstimator,
        "blocks": CompositeEstimator,
        "coupled": JointMixtureEstimator,
        "hierarchical": HierarchicalMixtureEstimator,
        "keyed": ConditionalDistributionEstimator,
        "tree": ICLTreeEstimator,
        "gaussian_block": MultivariateGaussianEstimator,
    }
    if node.TYPE in expect:
        assert isinstance(est, expect[node.TYPE])


def test_keyed_shares_components_and_weights_differ(schema: Schema, table: Any) -> None:
    """Groups get their own weights over shared components."""
    node = Keyed(Mixture(Composite(("x", "c")), 2), "grp", ("g0", "g1", "g2"))
    est = build_estimator(schema, node)
    keys = {g: e.keys for g, e in est.estimator_map.items()}
    assert set(keys.values()) == {(None, "comps")}
    data = node_records(table, schema, node)
    assert data[0][0] in ("g0", "g1", "g2")
    model: Any = optimize(
        data, est, max_its=5, rng=np.random.RandomState(SEED), verbose=False
    )
    w = [model.dmap[g].w for g in ("g0", "g1", "g2")]
    assert not np.allclose(w[0], w[1])


def test_mixture_of_composite_matches_schema_estimator(
    schema: Schema, table: Any
) -> None:
    """``Mixture(Composite())`` fits like ``schema.to_estimator('mixture')``."""
    small = Schema([f for f in schema if f.name in ("x", "y", "c", "n")])
    node = Mixture(Composite(), 2)
    mine = build_estimator(small, node)
    ref = small.to_estimator("mixture", 2)
    assert isinstance(mine, MixtureEstimator)
    data = node_records(table, small, node)
    assert data == table.to_records(small)
    fits = [
        optimize(data, e, max_its=4, rng=np.random.RandomState(3), verbose=False)
        for e in (mine, ref)
    ]
    assert str(fits[0]) == str(fits[1])


def test_same_seed_same_fit(schema: Schema, table: Any) -> None:
    """The same seed gives the same fitted model."""
    node = Coupled(Composite(("x", "y")), Composite(("c", "n")), 2, 2)
    est = build_estimator(schema, node)
    data = node_records(table, schema, node)
    runs = [
        optimize(data, est, max_its=4, rng=np.random.RandomState(3), verbose=False)
        for _ in range(2)
    ]
    assert str(runs[0]) == str(runs[1])


def test_node_fields(schema: Schema) -> None:
    """``node_fields`` lists fields in consumption order."""
    node = Blocks((Composite(("y", "x")), Sequence("seq")))
    assert node_fields(schema, node) == ("y", "x", "seq")
    assert node_fields(Schema([FieldSpec("x", Role.CONTINUOUS)]), Composite()) == ("x",)


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        '{"node": {"type": "composite"}}',
        '{"version": 99, "node": {"type": "composite"}}',
        '{"version": 1, "node": {"type": "nope"}}',
        '{"version": 1, "node": {"type": "mixture", "k": 2}}',
        '{"version": 1, "node": {"type": "composite", "extra": 1}}',
        '{"version": 1, "node": {"type": "mixture", "child": {"type": '
        '"composite"}, "k": 1}}',
        '{"version": 1, "node": {"type": "blocks", "children_": "x"}}',
    ],
)
def test_bad_json(text: str) -> None:
    """Bad JSON, versions, types, keys, and values raise StructureError."""
    with pytest.raises(StructureError):
        Node.from_json(text)


def test_invalid_nodes() -> None:
    """Constructors reject invalid values."""
    with pytest.raises(StructureError):
        Composite(("x", "x"))
    with pytest.raises(StructureError):
        Composite(())
    with pytest.raises(StructureError):
        Mixture(Composite(), 1)
    with pytest.raises(StructureError):
        Blocks((Composite(("x",)),))
    with pytest.raises(StructureError):
        Keyed(Composite(("x",)), "g", ("a", "b"))
    with pytest.raises(StructureError):
        Keyed(Mixture(Composite(), 2), "g", ("a",))
    with pytest.raises(StructureError):
        Sequence("seq", "Gaussian")
    with pytest.raises(StructureError):
        TreeOverFields(("a",), 2)
    with pytest.raises(StructureError):
        GaussianBlock(("x",))
    with pytest.raises(StructureError):
        GaussianBlock(("x", "x"))


_BAD = {
    "unknown_field": Composite(("nope",)),
    "unmodeled": Composite(("grp",)),
    "repeated": Blocks((Composite(("x",)), Composite(("x", "y")))),
    "open_composite_with_others": Blocks((Composite(), Composite(("x",)))),
    "hierarchical_flat_field": Hierarchical("x", 2, 2),
    "sequence_on_a_set": Sequence("items"),
    "tree_on_real_field": TreeOverFields(("x", "y"), 2),
    "gaussian_block_on_count": GaussianBlock(("x", "n")),
    "gaussian_block_on_category": GaussianBlock(("x", "c")),
    "gaussian_block_field_reused": Blocks(
        (GaussianBlock(("x", "y")), Composite(("x",)))
    ),
    "group_modeled": Keyed(Mixture(Composite(("x", "grp")), 2), "grp", ("a", "b")),
    "group_missing": Keyed(Mixture(Composite(("x",)), 2), "zzz", ("a", "b")),
}


@pytest.mark.parametrize("node", _BAD.values(), ids=list(_BAD))
def test_unsupported_combinations(node: Node, schema: Schema) -> None:
    """Unsupported node/field pairs fail with a clear error, never a fallback."""
    with pytest.raises(StructureError, match=r"\S"):
        build_estimator(schema, node)


def test_unseen_group(schema: Schema, table: Any) -> None:
    """A group value missing from the node's groups is reported."""
    unseen = Keyed(Mixture(Composite(("x",)), 2), "grp", ("g0", "g1"))
    with pytest.raises(StructureError, match="g2"):
        node_records(table, schema, unseen)


def test_tree_needs_enough_states(schema: Schema) -> None:
    """The tree's ``num_states`` must cover ``max_val``."""
    wide = Schema(
        [
            FieldSpec(
                n,
                Role.CATEGORICAL,
                family="IntegerCategorical",
                options={"min_val": 0, "max_val": 3},
            )
            for n in ("a", "b")
        ]
    )
    with pytest.raises(StructureError, match="num_states"):
        build_estimator(wide, TreeOverFields(("a", "b"), 2))
    assert build_estimator(wide, TreeOverFields(("a", "b"), 4)) is not None
    _ = schema


def test_missing_table_column(schema: Schema) -> None:
    """A schema field absent from the table is reported."""
    table = load_table(pd.DataFrame({"x": [1.0, 2.0, 3.0]}))
    with pytest.raises(StructureError, match="not a column"):
        node_records(table, schema, Composite(("x", "y")))


def test_gaussian_block_records_and_covariance(schema: Schema, table: Any) -> None:
    """A block's record is a float vector, and the fit recovers the covariance."""
    node = GaussianBlock(("x", "y"))
    records = node_records(table, schema, node)
    assert all(isinstance(r, np.ndarray) and r.shape == (2,) for r in records)
    nested = node_records(table, schema, Blocks((node, Composite(("c",)))))
    assert nested[0][0].shape == (2,) and len(nested[0][1]) == 1
    model: Any = optimize(
        records,
        build_estimator(schema, node),
        max_its=1,
        rng=np.random.RandomState(SEED),
        verbose=False,
    )
    assert model is not None
    expect = np.cov(np.asarray(records).T, bias=True)
    assert np.allclose(model.covar, expect, atol=1e-6)
    assert model.covar[0, 1] != 0.0


def test_gaussian_block_rejects_optional_field(table: Any) -> None:
    """A field that may be missing cannot go in a multivariate Gaussian."""
    schema = Schema(
        [
            FieldSpec("x", Role.CONTINUOUS, optional=True),
            FieldSpec("y", Role.CONTINUOUS),
        ]
    )
    with pytest.raises(StructureError, match="optional"):
        build_estimator(schema, GaussianBlock(("x", "y")))
    _ = table
