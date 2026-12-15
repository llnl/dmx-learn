"""Per-field fit diagnostics and family-swap suggestions (#230).

:func:`diagnose_fields` asks, for each field of a ``Composite`` or
``Mixture(Composite)`` structure, whether another candidate family would model
that field better. Everything is held-out, and every fit shares the same folds.

For each field it reports:

* ``model_ll``: the field's marginal held-out log-likelihood *inside* the fitted
  structure (for a mixture, ``log sum_k w_k f_kj``), averaged per observation.
  It is evidence, not the baseline.
* a single-field k-fold fit of every candidate family, including the field's
  current family.

Candidates come from the field's role. A ``continuous`` field also tries the
``positive_continuous`` families, and the reverse, because a Gaussian on skewed
positive data is the typical wrong family and the role table puts ``LogGaussian``
under ``positive_continuous``. A suggestion therefore names the role to use with
the family. A family the data cannot support (for example ``LogGaussian`` on
negative values) is reported as unusable, not dropped.

A candidate is compared with the single-field fit of the *current* family. The
in-model number is not the baseline, because a mixture marginal is a more
flexible density than any one family and would hide a wrong family. A swap is
suggested when the best candidate beats the current family by at least
``MIN_GAIN`` nats per observation and the gain is consistent across folds (a
paired t statistic of at least ``MIN_Z``).

The result holds numbers only. The agent explains them (D2, D6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from numpy.random import RandomState

from dmx.arithmetic import maxrandint
from dmx.search.build import build_estimator, node_fields, node_records
from dmx.search.structure import Composite, Mixture, Node, StructureError
from dmx.tabular.families import available_candidates
from dmx.tabular.families import build_estimator as build_field_estimator
from dmx.tabular.families import effective_family
from dmx.tabular.records import TableError, field_values
from dmx.tabular.schema import FieldSpec, Role, Schema, SchemaError, allowed_families
from dmx.tabular.table import Table
from dmx.utils.estimation import k_fold_split_index, optimize
from dmx.utils.scores import kfold_log_likelihood
from dmx.utils.seeding import resolve_seed

__all__ = [
    "MIN_GAIN",
    "MIN_Z",
    "FamilyFit",
    "FieldDiagnostic",
    "FieldDiagnostics",
    "diagnose_fields",
]

MIN_GAIN = 0.05
"""Smallest gain, in nats per observation, that triggers a swap suggestion.

It is about the size of the held-out log-likelihood noise of a field fitted on a
few hundred rows, so a gain below it is not worth a model change. It is
deliberately larger than the fold noise the ``MIN_Z`` test already screens."""

MIN_Z = 3.0
"""Smallest paired t statistic of the per-fold gain that triggers a suggestion.

With five folds, a statistic of 3 is about a 4% two-sided chance level (four
degrees of freedom), and it rules out a gain driven by one fold."""

_SWAP_ROLES = {
    Role.CONTINUOUS: (Role.POSITIVE_CONTINUOUS,),
    Role.POSITIVE_CONTINUOUS: (Role.CONTINUOUS,),
}
_FitFailures = (SchemaError, TableError, ValueError, ArithmeticError)


@dataclass(frozen=True)
class FamilyFit:
    """Held-out score of one family fitted to one field alone.

    Attributes:
        family: Family name.
        role: Role the family belongs to (the field's own role, or the swap role
            that holds the family).
        usable: False if the family could not be built or fitted, or its
            held-out log-likelihood is not finite (for example a value seen only
            in held-out rows, TD-32).
        fold_lls: Held-out log-likelihood of each fold (empty if unusable).
        fold_sizes: Number of observations in each fold (empty if unusable).
        mean_ll: Held-out log-likelihood per observation (``nan`` if unusable).
        reason: Why the family is unusable, else the empty string.
    """

    family: str
    role: str
    usable: bool
    fold_lls: Tuple[float, ...] = ()
    fold_sizes: Tuple[int, ...] = ()
    mean_ll: float = math.nan
    reason: str = ""


@dataclass(frozen=True)
class FieldDiagnostic:
    """Fit diagnostic for one field.

    Attributes:
        field: Field name.
        current_family: Family the structure uses for the field.
        current_role: The field's role.
        model_ll: Held-out log-likelihood per observation of the field's marginal
            inside the fitted structure.
        current_ll: Held-out log-likelihood per observation of the current family
            fitted to the field alone (``nan`` if unusable).
        best_family: Best-scoring other family, or ``None`` if none is usable.
        best_role: Role that holds ``best_family`` (differs from ``current_role``
            for a continuous/positive swap), or ``None``.
        best_ll: Its held-out log-likelihood per observation (``nan`` if none).
        gain: ``best_ll - current_ll`` in nats per observation (``inf`` when the
            current family is unusable and another is not, ``nan`` if no other).
        z: Paired t statistic of the per-fold gain (``inf`` when every fold agrees
            exactly, ``nan`` if there is no other family).
        suggest: True if the swap meets ``min_gain`` and ``min_z``.
        fits: Every candidate family's single-field fit, current family first.
    """

    field: str
    current_family: str
    current_role: str
    model_ll: float
    current_ll: float
    best_family: Optional[str]
    best_role: Optional[str]
    best_ll: float
    gain: float
    z: float
    suggest: bool
    fits: Tuple[FamilyFit, ...]


@dataclass(frozen=True)
class FieldDiagnostics:
    """Per-field diagnostics for one structure.

    Attributes:
        fields: One diagnostic per field, in the structure's field order.
        seed: Seed that fixed the folds and every fit.
        k_folds: Number of folds.
        num_obs: Number of rows.
        min_gain: Gain threshold used, nats per observation.
        min_z: Paired t threshold used.
    """

    fields: Tuple[FieldDiagnostic, ...]
    seed: int
    k_folds: int
    num_obs: int
    min_gain: float
    min_z: float

    @property
    def suggestions(self) -> Tuple[FieldDiagnostic, ...]:
        """Return the fields with a swap suggestion, largest gain first."""
        hits = [d for d in self.fields if d.suggest]
        return tuple(sorted(hits, key=lambda d: d.gain, reverse=True))

    def to_frame(self) -> pd.DataFrame:
        """Return a tidy table with one row per field and candidate family.

        Returns:
            Columns: ``field``, ``current_family``, ``family``, ``role``,
            ``is_current``, ``usable``, ``mean_ll``, ``gain_vs_current``, ``model_ll``,
            ``suggested`` (true on the row of the suggested family), ``reason``.
        """
        rows: List[Dict[str, Any]] = []
        for d in self.fields:
            for fit in d.fits:
                rows.append(
                    {
                        "field": d.field,
                        "current_family": d.current_family,
                        "family": fit.family,
                        "role": fit.role,
                        "is_current": fit.family == d.current_family,
                        "usable": fit.usable,
                        "mean_ll": fit.mean_ll,
                        "gain_vs_current": fit.mean_ll - d.current_ll,
                        "model_ll": d.model_ll,
                        "suggested": d.suggest and fit.family == d.best_family,
                        "reason": fit.reason,
                    }
                )
        return pd.DataFrame(
            rows,
            columns=[
                "field",
                "current_family",
                "family",
                "role",
                "is_current",
                "usable",
                "mean_ll",
                "gain_vs_current",
                "model_ll",
                "suggested",
                "reason",
            ],
        )


def _supported(node: Node) -> Composite:
    """Return the ``Composite`` of a supported node or raise."""
    if isinstance(node, Composite):
        return node
    if isinstance(node, Mixture) and isinstance(node.child, Composite):
        return node.child
    raise StructureError(
        f"Per-field diagnostics support Composite and Mixture(Composite), not "
        f"{type(node).__name__}"
        f"{'(' + type(node.child).__name__ + ')' if isinstance(node, Mixture) else ''}."
    )


def _field_log_densities(model: Any, records: Sequence[Any], mixture: bool) -> Any:
    """Return an ``(n, num_fields)`` array of marginal log densities."""
    enc = model.dist_to_encoder().seq_encode(records)
    if not mixture:
        return np.column_stack(
            [d.seq_log_density(e) for d, e in zip(model.dists, enc.data)]
        )
    comp_enc = enc.data.data
    num_fields = len(comp_enc)
    out = np.empty((len(records), num_fields))
    with np.errstate(divide="ignore"):
        log_w = np.log(np.asarray(model.w, dtype=float))
    for j in range(num_fields):
        per_comp = np.column_stack(
            [c.dists[j].seq_log_density(comp_enc[j]) for c in model.components]
        )
        shifted = per_comp + log_w
        top = np.max(shifted, axis=1, keepdims=True)
        top = np.where(np.isfinite(top), top, 0.0)
        out[:, j] = (
            top + np.log(np.sum(np.exp(shifted - top), axis=1, keepdims=True))
        )[:, 0]
    return out


def _model_contributions(
    table: Table,
    schema: Schema,
    node: Node,
    folds: np.ndarray,
    rng: RandomState,
    max_its: int,
) -> np.ndarray:
    """Return each field's held-out marginal log-likelihood per observation."""
    mixture = isinstance(node, Mixture)
    records = node_records(table, schema, node)
    estimator = build_estimator(schema, node)
    num_folds = int(folds.max()) + 1
    totals: Optional[np.ndarray] = None
    for fold in range(num_folds):
        train = [records[i] for i in np.flatnonzero(folds != fold)]
        test = [records[i] for i in np.flatnonzero(folds == fold)]
        model = optimize(
            train,
            estimator,
            max_its=max_its,
            rng=RandomState(rng.randint(maxrandint)),
            verbose=False,
        )
        lls = _field_log_densities(model, test, mixture).sum(axis=0)
        totals = lls if totals is None else totals + lls
    assert totals is not None
    return totals / len(records)


def _fit_family(
    table: Table,
    spec: FieldSpec,
    role: Role,
    family: str,
    k_folds: int,
    seed: int,
    max_its: int,
) -> FamilyFit:
    """Fit one family to one field with k-fold cross-validation."""
    try:
        cand = spec if role is spec.role else replace(spec, role=role, family=None)
        values = field_values(table.column(spec.name), cand, family)
        estimator = build_field_estimator(cand, family)
        score = kfold_log_likelihood(
            values, estimator, k=k_folds, seed=seed, max_its=max_its
        )
        if not all(math.isfinite(x) for x in score.fold_log_likelihoods):
            raise ValueError("held-out log-likelihood is not finite")
    except _FitFailures as exc:
        return FamilyFit(
            family, role.value, False, reason=f"{type(exc).__name__}: {exc}"
        )
    return FamilyFit(
        family,
        role.value,
        True,
        score.fold_log_likelihoods,
        score.fold_sizes,
        score.mean_log_likelihood,
    )


def _paired_z(best: FamilyFit, current: FamilyFit) -> Tuple[float, float]:
    """Return mean per-observation gain over folds and its paired t statistic."""
    diffs = np.array(
        [
            (b - c) / n
            for b, c, n in zip(best.fold_lls, current.fold_lls, best.fold_sizes)
        ]
    )
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    if sd == 0.0:
        return mean, math.inf if mean > 0 else 0.0
    return mean, mean / (sd / math.sqrt(len(diffs)))


def _diagnose_field(
    name: str,
    fits: Sequence[FamilyFit],
    model_ll: float,
    min_gain: float,
    min_z: float,
) -> FieldDiagnostic:
    cur = fits[0]
    others = [f for f in fits[1:] if f.usable]
    best = max(others, key=lambda f: f.mean_ll) if others else None
    if best is None:
        gain = z = math.nan
        suggest = False
    elif not cur.usable:
        gain = z = math.inf
        suggest = True
    else:
        _, z = _paired_z(best, cur)
        gain = best.mean_ll - cur.mean_ll
        suggest = bool(gain >= min_gain and z >= min_z)
    return FieldDiagnostic(
        field=name,
        current_family=cur.family,
        current_role=cur.role,
        model_ll=model_ll,
        current_ll=cur.mean_ll,
        best_family=best.family if best else None,
        best_role=best.role if best else None,
        best_ll=best.mean_ll if best else math.nan,
        gain=gain,
        z=z,
        suggest=suggest,
        fits=tuple(fits),
    )


def _family_roles(spec: FieldSpec) -> Dict[str, Role]:
    """Map each family the field may try to the role that holds it."""
    out: Dict[str, Role] = {}
    for role in (spec.role, *_SWAP_ROLES.get(spec.role, ())):
        for fam in allowed_families(role):
            out.setdefault(fam, role)
    return out


def _candidate_lists(
    schema: Schema,
    names: Sequence[str],
    candidates: Optional[Mapping[str, Sequence[str]]],
) -> Dict[str, Tuple[Tuple[Role, str], ...]]:
    given = dict(candidates or {})
    unknown = sorted(set(given) - set(names))
    if unknown:
        raise StructureError(
            f"Candidates given for fields the structure does not use: {unknown}."
        )
    out: Dict[str, Tuple[Tuple[Role, str], ...]] = {}
    for name in names:
        spec = schema[name]
        current = effective_family(spec)
        roles = _family_roles(spec)
        if name in given:
            bad = [f for f in given[name] if f not in roles]
            if bad:
                raise SchemaError(
                    f"Field {name!r}: candidates {bad} are not valid for role "
                    f"{spec.role.value!r}. Allowed families: {', '.join(roles)}."
                )
            pool: Tuple[str, ...] = tuple(given[name])
        else:
            pool = spec.candidates or available_candidates(spec)
            for swap in _SWAP_ROLES.get(spec.role, ()):
                pool += allowed_families(swap)
        rest = [f for f in dict.fromkeys(pool) if f not in (current, "Ignored")]
        out[name] = tuple((roles[f], f) for f in (current, *rest))
    return out


def diagnose_fields(
    table: Table,
    schema: Schema,
    node: Node,
    *,
    k_folds: int = 5,
    candidates: Optional[Mapping[str, Sequence[str]]] = None,
    min_gain: float = MIN_GAIN,
    min_z: float = MIN_Z,
    max_its: int = 50,
    seed: Optional[int] = None,
) -> FieldDiagnostics:
    """Rank family-swap suggestions for the fields of a structure.

    Args:
        table: The loaded table.
        schema: The schema. Each field's family is its ``family``, else the role's
            default.
        node: ``Composite`` or ``Mixture(Composite)``.
        k_folds: Number of folds, between 2 and the number of rows.
        candidates: Optional families to try per field, by field name. Without an
            entry, a field uses its schema ``candidates``, else every family its
            role and options allow (:func:`dmx.tabular.families.available_candidates`),
            plus the swap role's families for ``continuous`` and
            ``positive_continuous`` fields.
        min_gain: Smallest gain in nats per observation to suggest a swap.
        min_z: Smallest paired t statistic of the per-fold gain.
        max_its: Maximum optimizer iterations per fit.
        seed: Seed for the folds and every fit. ``None`` draws one; the seed used
            is on the result. The same seed gives the same result.

    Returns:
        The per-field diagnostics.

    Raises:
        StructureError: If the node is not ``Composite`` or ``Mixture(Composite)``,
            or is invalid for the schema.
        SchemaError: If a given candidate is not valid for the field's role.
        ValueError: If ``k_folds`` is outside ``[2, len(table)]``.
    """
    inner = _supported(node)
    names = node_fields(schema, inner)
    n = len(table)
    if not 2 <= k_folds <= n:
        raise ValueError(f"k_folds must be between 2 and the number of rows ({n}).")
    used = resolve_seed(seed)
    pools = _candidate_lists(schema, names, candidates)

    rng = RandomState(used)
    folds = k_fold_split_index(n, k_folds, rng)
    contrib = _model_contributions(table, schema, node, folds, rng, max_its)

    out: List[FieldDiagnostic] = []
    for j, name in enumerate(names):
        fits = [
            _fit_family(table, schema[name], role, fam, k_folds, used, max_its)
            for role, fam in pools[name]
        ]
        out.append(_diagnose_field(name, fits, float(contrib[j]), min_gain, min_z))
    return FieldDiagnostics(tuple(out), used, k_folds, n, min_gain, min_z)
