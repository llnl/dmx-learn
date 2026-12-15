"""Tests for per-field fit diagnostics and family-swap suggestions (#230)."""

import math

import pandas as pd
import pytest

from dmx.search import (
    MIN_GAIN,
    MIN_Z,
    Blocks,
    Composite,
    FieldDiagnostics,
    Mixture,
    StructureError,
    diagnose_fields,
)
from dmx.tabular import FieldSpec, Role, Schema, SchemaError, Table
from tests.agent_bench.generators import make_case

SEED = 3


def _table() -> Table:
    """Train rows of the planted wrong-family case (log-normal ``amount``)."""
    case = make_case("wrong_family", seed=0)
    return Table(pd.DataFrame(case.train, columns=list(case.field_names)))


def _schema(amount_family: str) -> Schema:
    """Gaussian needs role ``continuous``; LogGaussian needs ``positive_continuous``."""
    role = Role.CONTINUOUS if amount_family == "Gaussian" else Role.POSITIVE_CONTINUOUS
    return Schema(
        [
            FieldSpec("amount", role, family=amount_family),
            FieldSpec("cat", Role.CATEGORICAL),
        ]
    )


@pytest.fixture(scope="module", name="table")
def fixture_table() -> Table:
    """The planted wrong-family table."""
    return _table()


@pytest.fixture(scope="module", name="wrong")
def fixture_wrong(table: Table) -> FieldDiagnostics:
    """Diagnostics with a Gaussian on the log-normal field."""
    return diagnose_fields(
        table, _schema("Gaussian"), Mixture(Composite(), 2), seed=SEED
    )


def test_detects_planted_wrong_family(wrong: FieldDiagnostics) -> None:
    """A Gaussian on log-normal data is the top suggestion, swapped to LogGaussian."""
    top = wrong.suggestions[0]
    assert top.field == "amount" and top.current_family == "Gaussian"
    assert top.best_family == "LogGaussian"
    assert top.current_role == "continuous" and top.best_role == "positive_continuous"
    assert top.gain >= MIN_GAIN and top.z >= MIN_Z
    assert [d.field for d in wrong.suggestions] == ["amount"]


def test_quiet_on_correct_fields(table: Table, wrong: FieldDiagnostics) -> None:
    """The categorical field is quiet, and so is a correctly specified amount."""
    cat = next(d for d in wrong.fields if d.field == "cat")
    assert not cat.suggest
    right = diagnose_fields(
        table, _schema("LogGaussian"), Mixture(Composite(), 2), seed=SEED
    )
    assert not right.suggestions
    assert all(not d.suggest for d in right.fields)


def test_composite_node_and_evidence(table: Table) -> None:
    """A plain Composite works and reports finite in-model evidence."""
    res = diagnose_fields(table, _schema("Gaussian"), Composite(), seed=SEED)
    assert [d.field for d in res.fields] == ["amount", "cat"]
    assert all(math.isfinite(d.model_ll) for d in res.fields)
    assert res.suggestions[0].field == "amount"
    amount = res.fields[0]
    assert amount.fits[0].family == "Gaussian" and amount.fits[0].usable
    assert len(amount.fits[0].fold_lls) == res.k_folds == 5
    assert res.num_obs == len(table)


def test_seed_is_reported_and_reproducible(table: Table) -> None:
    """The same seed gives the same result; ``None`` resolves to a reported seed."""
    schema, node = _schema("Gaussian"), Mixture(Composite(), 2)
    a = diagnose_fields(table, schema, node, seed=SEED)
    b = diagnose_fields(table, schema, node, seed=SEED)
    assert a.seed == SEED
    assert a.to_frame().equals(b.to_frame())  # NaN-safe: unusable fits hold NaN
    c = diagnose_fields(table, schema, node)
    assert isinstance(c.seed, int)
    again = diagnose_fields(table, schema, node, seed=c.seed)
    assert again.to_frame().equals(c.to_frame())


def test_frame_is_tidy(wrong: FieldDiagnostics) -> None:
    """One row per field and family; the suggested row is marked."""
    frame = wrong.to_frame()
    assert len(frame) == sum(len(d.fits) for d in wrong.fields)
    rows = frame[frame["suggested"]]
    assert list(rows["field"]) == ["amount"]
    assert list(rows["family"]) == ["LogGaussian"]
    cur = frame[(frame["field"] == "amount") & frame["is_current"]]
    assert list(cur["family"]) == ["Gaussian"]


def test_candidates_override_and_unusable_family(table: Table) -> None:
    """Given candidates are used; a family that cannot be fitted is reported."""
    res = diagnose_fields(
        table,
        _schema("Gaussian"),
        Composite(),
        candidates={"amount": ["LogGaussian", "Exponential"]},
        seed=SEED,
    )
    fams = [f.family for f in res.fields[0].fits]
    assert fams == ["Gaussian", "LogGaussian", "Exponential"]
    assert res.fields[0].best_family == "LogGaussian"
    thin = diagnose_fields(
        table,
        _schema("Gaussian"),
        Composite(),
        candidates={"amount": ["LogGaussian"]},
        min_gain=1e6,
        seed=SEED,
    )
    assert not thin.suggestions


def test_errors(table: Table) -> None:
    """Unsupported nodes, bad candidates, and bad fold counts fail clearly."""
    schema = _schema("Gaussian")
    with pytest.raises(StructureError, match="Blocks"):
        diagnose_fields(
            table, schema, Blocks((Composite(("amount",)), Composite(("cat",))))
        )
    with pytest.raises(StructureError, match="Mixture"):
        diagnose_fields(table, schema, Mixture(Mixture(Composite(), 2), 2))
    with pytest.raises(SchemaError, match="Poisson"):
        diagnose_fields(table, schema, Composite(), candidates={"amount": ["Poisson"]})
    with pytest.raises(StructureError, match="not use"):
        diagnose_fields(table, schema, Composite(), candidates={"nope": ["Gaussian"]})
    for bad in (1, len(table) + 1):
        with pytest.raises(ValueError, match="k_folds"):
            diagnose_fields(table, schema, Composite(), k_folds=bad)


def test_unfit_family_is_reported_not_dropped() -> None:
    """A family that cannot model the data shows as unusable with a reason."""
    df = pd.DataFrame({"x": [-1.0, 2.0, 3.0, -0.5] * 20})
    schema = Schema([FieldSpec("x", Role.CONTINUOUS)])
    res = diagnose_fields(
        Table(df), schema, Composite(), candidates={"x": ["LogGaussian"]}, seed=1
    )
    fit = res.fields[0].fits[1]
    assert fit.family == "LogGaussian"
    assert not fit.usable and fit.reason
    assert res.fields[0].best_family is None and not res.fields[0].suggest
