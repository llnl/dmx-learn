"""Candidate distribution families per field role, and an estimator factory.

The role-to-families table lives in :mod:`dmx.tabular.schema` (it validates
edits): the first family listed for a role is its default, and the rest are
the alternatives structure search may try. This module adds:

* :func:`default_family` and :func:`candidate_families` to read the table;
* :func:`available_candidates` to drop families a field cannot use yet;
* :func:`build_estimator` to build a ``dmx.stats`` (or ``dmx.bstats``)
  estimator for a field;
* :func:`apply_defaults` to fill ``family`` and ``candidates`` on a schema.

**Record values.** Each family consumes a fixed kind of value per row. Nothing
is one-hot encoded; ``Table.to_records`` (#215) must produce these values:

=========================  ===================================================
Family                     Record value
=========================  ===================================================
Gaussian, LogGaussian,     ``float`` (``LogGaussian``, ``Gamma`` and
Gamma, Exponential         ``Exponential`` need values above 0)
Poisson, Binomial          ``int`` at least 0 (``Binomial``: at most
                           ``max_val``; binary fields use 0 or 1)
Geometric                  ``int`` at least 1
Categorical                any hashable (string, bool, int)
IntegerCategorical         ``int``
Multinomial                list of ``(token, count)`` pairs
IntegerMultinomial         list of ``(int, count)`` pairs
Sequence, MarkovChain,     list of hashable items (``IntegerHiddenMarkovModel``:
HiddenMarkovModel          list of ints below ``num_words``)
BernoulliSet               list of hashable items
IntegerBernoulliSet        list of ints below ``num_vals``
Ignored                    anything
=========================  ===================================================

A field with ``optional=True`` is wrapped in ``OptionalEstimator`` and its
missing rows are ``None``.

**Options read from** ``FieldSpec.options``: ``min_val`` and ``max_val``
(integer bounds), ``num_vals``, ``num_words``, ``num_states`` (default 2), and
``pseudo_count`` (overrides the factory argument for that field).

``MarkovChain`` ignores the factory's ``pseudo_count`` and is unsmoothed unless
the field sets ``options["pseudo_count"]``: with smoothing the estimator builds
a dense table over every pair of states, which took about 45 times longer on a
1000-label vocabulary.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from dmx.bstats import BernoulliSetEstimator as BBernoulliSetEstimator
from dmx.bstats import CategoricalEstimator as BCategoricalEstimator
from dmx.bstats import ExponentialEstimator as BExponentialEstimator
from dmx.bstats import GammaEstimator as BGammaEstimator
from dmx.bstats import GaussianEstimator as BGaussianEstimator
from dmx.bstats import GeometricEstimator as BGeometricEstimator
from dmx.bstats import IgnoredEstimator as BIgnoredEstimator
from dmx.bstats import IntegerCategoricalEstimator as BIntegerCategoricalEstimator
from dmx.bstats import OptionalEstimator as BOptionalEstimator
from dmx.bstats import PoissonEstimator as BPoissonEstimator
from dmx.bstats import SequenceEstimator as BSequenceEstimator
from dmx.stats import (
    BernoulliSetEstimator,
    BinomialEstimator,
    CategoricalEstimator,
    ExponentialEstimator,
    GammaEstimator,
    GaussianEstimator,
    GeometricEstimator,
    HiddenMarkovEstimator,
    IgnoredEstimator,
    IntegerBernoulliSetEstimator,
    IntegerCategoricalEstimator,
    IntegerHiddenMarkovEstimator,
    IntegerMultinomialEstimator,
    LogGaussianEstimator,
    MarkovChainEstimator,
    OptionalEstimator,
    PoissonEstimator,
    SequenceEstimator,
)
from dmx.stats.catmultinomial import MultinomialEstimator
from dmx.tabular.schema import FieldSpec, Role, Schema, SchemaError, allowed_families

DEFAULT_PSEUDO_COUNT = 1.0
"""Default smoothing mass for ``dmx.stats`` estimators.

It shrinks fitted probabilities slightly. It does not give probability to a
value that never appeared in training data.
"""

Builder = Callable[[FieldSpec, Optional[float]], Any]


def _pc(spec: FieldSpec, pseudo_count: Optional[float]) -> Optional[float]:
    return spec.options.get("pseudo_count", pseudo_count)


def _cat(spec: FieldSpec, pc: Optional[float]) -> Any:
    return CategoricalEstimator(pseudo_count=_pc(spec, pc))


def _binomial(spec: FieldSpec, _smoothing: Optional[float]) -> Any:
    max_val = 1 if spec.role is Role.BINARY else spec.options["max_val"]
    return BinomialEstimator(
        max_val=max_val, min_val=spec.options.get("min_val", 0), pseudo_count=None
    )


def _hmm(spec: FieldSpec, pc: Optional[float]) -> Any:
    k = int(spec.options.get("num_states", 2))
    p = _pc(spec, pc)
    return HiddenMarkovEstimator(
        [_cat(spec, pc) for _ in range(k)], pseudo_count=(p, p)
    )


def _int_hmm(spec: FieldSpec, pc: Optional[float]) -> Any:
    p = _pc(spec, pc)
    return IntegerHiddenMarkovEstimator(
        spec.options["num_words"],
        int(spec.options.get("num_states", 2)),
        pseudo_count=(p, p, p),
    )


_STATS: Dict[str, Builder] = {
    "Gaussian": lambda s, pc: GaussianEstimator(),
    "LogGaussian": lambda s, pc: LogGaussianEstimator(),
    "Gamma": lambda s, pc: GammaEstimator(),
    "Exponential": lambda s, pc: ExponentialEstimator(),
    "Poisson": lambda s, pc: PoissonEstimator(),
    "Geometric": lambda s, pc: GeometricEstimator(),
    "Binomial": _binomial,
    "Categorical": _cat,
    "IntegerCategorical": lambda s, pc: IntegerCategoricalEstimator(
        min_val=s.options.get("min_val"),
        max_val=s.options.get("max_val"),
        pseudo_count=_pc(s, pc),
    ),
    "Multinomial": lambda s, pc: MultinomialEstimator(
        _cat(s, pc), pseudo_count=_pc(s, pc)
    ),
    "IntegerMultinomial": lambda s, pc: IntegerMultinomialEstimator(
        min_val=s.options.get("min_val"),
        max_val=s.options.get("max_val"),
        pseudo_count=_pc(s, pc),
    ),
    "Sequence": lambda s, pc: SequenceEstimator(_cat(s, pc)),
    "MarkovChain": lambda s, pc: MarkovChainEstimator(
        pseudo_count=s.options.get("pseudo_count")
    ),
    "HiddenMarkovModel": _hmm,
    "IntegerHiddenMarkovModel": _int_hmm,
    "BernoulliSet": lambda s, pc: BernoulliSetEstimator(pseudo_count=_pc(s, pc)),
    "IntegerBernoulliSet": lambda s, pc: IntegerBernoulliSetEstimator(
        s.options["num_vals"], pseudo_count=_pc(s, pc)
    ),
    "Ignored": lambda s, pc: IgnoredEstimator(),
}

# ``dmx.bstats`` estimators carry priors instead of pseudo-counts.
_BSTATS: Dict[str, Builder] = {
    "Gaussian": lambda s, pc: BGaussianEstimator(),
    "Gamma": lambda s, pc: BGammaEstimator(),
    "Exponential": lambda s, pc: BExponentialEstimator(),
    "Poisson": lambda s, pc: BPoissonEstimator(),
    "Geometric": lambda s, pc: BGeometricEstimator(),
    "Categorical": lambda s, pc: BCategoricalEstimator(),
    "IntegerCategorical": lambda s, pc: BIntegerCategoricalEstimator(
        min_index=s.options.get("min_val"), max_index=s.options.get("max_val")
    ),
    "Sequence": lambda s, pc: BSequenceEstimator(BCategoricalEstimator()),
    "BernoulliSet": lambda s, pc: BBernoulliSetEstimator(),
    "Ignored": lambda s, pc: BIgnoredEstimator(),
}

# Option keys a family needs, by role where it differs.
_NEEDS: Dict[str, Tuple[str, ...]] = {
    "Binomial": ("max_val",),
    "IntegerBernoulliSet": ("num_vals",),
    "IntegerHiddenMarkovModel": ("num_words",),
}
# Families that need every value at least this large (``options["min_val"]``).
_MIN_VALUE: Dict[str, int] = {"Geometric": 1}


def default_family(role: Any) -> str:
    """Return the default family for a role.

    Args:
        role: A :class:`Role` or its string value.

    Returns:
        The first family in the role's candidate list.

    Raises:
        SchemaError: If the role is unknown.
    """
    return allowed_families(role)[0]


DPM_UNSUPPORTED = ("Gamma", "BernoulliSet")
"""``dmx.bstats`` families that cannot be a component of a Dirichlet-process
mixture today: ``Gamma`` exposes no prior and ``BernoulliSet`` fails on set
data inside a DPM (TD-28)."""


def bstats_families(role: Any, *, dpm: bool = False) -> Tuple[str, ...]:
    """Return the role's candidate families that exist in ``dmx.bstats``.

    Args:
        role: A :class:`Role` or its string value.
        dpm: Keep only families that work inside a Dirichlet-process mixture
            (see ``DPM_UNSUPPORTED``).

    Returns:
        Family names, default-first order; empty if none qualify.

    Raises:
        SchemaError: If the role is unknown.
    """
    return tuple(
        f
        for f in allowed_families(role)
        if f in _BSTATS and not (dpm and f in DPM_UNSUPPORTED)
    )


def _default_for(spec: FieldSpec, use_bstats: bool, dpm: bool = False) -> str:
    if not use_bstats:
        return default_family(spec.role)
    options = bstats_families(spec.role, dpm=dpm)
    if not options:
        raise SchemaError(
            f"Field {spec.name!r}: no family for role {spec.role.value!r} exists "
            f"in dmx.bstats{' that works in a DPM' if dpm else ''}. Ignore the "
            "field or use the dmx.stats backend."
        )
    return options[0]


def candidate_families(role: Any) -> Tuple[str, ...]:
    """Return every candidate family for a role, default first.

    Args:
        role: A :class:`Role` or its string value.

    Returns:
        Family names. Some may need options a field does not have; see
        :func:`available_candidates`.

    Raises:
        SchemaError: If the role is unknown.
    """
    return allowed_families(role)


def _missing_options(spec: FieldSpec, family: str) -> List[str]:
    if family == "Binomial" and spec.role is Role.BINARY:
        return []  # a binary field is one Bernoulli trial: max_val is 1
    return [k for k in _NEEDS.get(family, ()) if k not in spec.options]


def _usable(spec: FieldSpec, family: str) -> bool:
    if _missing_options(spec, family):
        return False
    floor = _MIN_VALUE.get(family)
    return floor is None or spec.options.get("min_val", floor - 1) >= floor


def available_candidates(spec: FieldSpec) -> Tuple[str, ...]:
    """Return the role's candidates that this field can use.

    A family is dropped when the field lacks an option it needs (for example
    ``Binomial`` needs ``max_val``) or when its value range rules it out
    (``Geometric`` needs ``min_val`` of at least 1).

    Args:
        spec: The field.

    Returns:
        Candidate family names in default-first order.
    """
    return tuple(f for f in allowed_families(spec.role) if _usable(spec, f))


def build_estimator(
    spec: FieldSpec,
    family: Optional[str] = None,
    *,
    use_bstats: bool = False,
    pseudo_count: Optional[float] = DEFAULT_PSEUDO_COUNT,
    dpm: bool = False,
) -> Any:
    """Build an estimator for one field.

    Args:
        spec: The field. Its ``options`` supply sizes and bounds.
        family: Family to build. Defaults to ``spec.family``, then to the
            role's default family (for ``dmx.bstats``, the first candidate that
            exists there).
        use_bstats: Build ``dmx.bstats`` estimators (default priors) instead
            of ``dmx.stats``. Only some families exist there.
        pseudo_count: Smoothing mass for discrete ``dmx.stats`` families;
            ``options["pseudo_count"]`` overrides it per field. ``None``
            gives unsmoothed estimates.
        dpm: The estimator will be a component of a Dirichlet-process
            mixture (needs ``use_bstats``): pick defaults that work there, and
            reject ``DPM_UNSUPPORTED`` families.

    Returns:
        The estimator, wrapped in ``OptionalEstimator`` (missing value
        ``None``) when ``spec.optional`` is true and the family is not
        ``Ignored``.

    Raises:
        SchemaError: If the family is not valid for the role, is not in the
            chosen backend, or the field lacks an option the family needs.
    """
    fam = family or spec.family or _default_for(spec, use_bstats, dpm)
    if fam not in allowed_families(spec.role):
        raise SchemaError(
            f"Field {spec.name!r}: family {fam!r} is not valid for role "
            f"{spec.role.value!r}. Allowed families: "
            f"{', '.join(allowed_families(spec.role))}."
        )
    missing = _missing_options(spec, fam)
    if missing:
        raise SchemaError(
            f"Field {spec.name!r}: family {fam!r} needs options {missing}. "
            f"Set them in the field's options."
        )
    if dpm and fam in DPM_UNSUPPORTED:
        raise SchemaError(
            f"Field {spec.name!r}: family {fam!r} cannot be a Dirichlet-process "
            f"mixture component. For role {spec.role.value!r} a DPM can use: "
            f"{', '.join(bstats_families(spec.role, dpm=True)) or 'none'}."
        )
    table = _BSTATS if use_bstats else _STATS
    if fam not in table:
        raise SchemaError(
            f"Field {spec.name!r}: family {fam!r} is not available in "
            f"dmx.bstats. For role {spec.role.value!r} dmx.bstats has: "
            f"{', '.join(bstats_families(spec.role)) or 'none'}."
        )
    est = table[fam](spec, pseudo_count)
    if spec.optional and fam != "Ignored":
        wrap = BOptionalEstimator if use_bstats else OptionalEstimator
        est = wrap(est, missing_value=None)
    return est


def apply_defaults(schema: Schema, *, backend: str = "stats") -> Schema:
    """Fill each field's missing ``family`` and ``candidates``.

    A field without a family gets its role's default. A field without
    candidates gets :func:`available_candidates` (so ``Binomial`` appears only
    once ``max_val`` is known). Fields that already have either are left alone.

    Args:
        schema: The schema, edited in place.
        backend: ``"stats"`` (default), ``"bstats"`` (keep families that exist
            in ``dmx.bstats``) or ``"dpm"`` (also drop ``DPM_UNSUPPORTED``). A
            field left with no family is left unset.

    Returns:
        ``schema``.

    Raises:
        SchemaError: If ``backend`` is not one of those.
    """
    if backend not in ("stats", "bstats", "dpm"):
        raise SchemaError(f"Unknown backend {backend!r}. Valid: stats, bstats, dpm.")
    for spec in schema.fields:
        cands = available_candidates(spec)
        if backend != "stats":
            keep = bstats_families(spec.role, dpm=backend == "dpm")
            cands = tuple(c for c in cands if c in keep)
        if spec.family is None and cands:
            schema.set_family(spec.name, cands[0])
        if not spec.candidates:
            schema.set_candidates(spec.name, cands)
    return schema


def effective_family(spec: FieldSpec) -> str:
    """Return the family a field is modeled with.

    Args:
        spec: The field.

    Returns:
        ``spec.family``, or the role's default when it is unset.
    """
    return spec.family or default_family(spec.role)


def modeled_fields(schema: Schema) -> Tuple[FieldSpec, ...]:
    """Return the fields that appear in records and estimators, in order.

    Fields with role ``ignored`` or whose effective family is ``Ignored`` (by
    default ``id`` and ``group_key`` fields) are left out. Set an ``id`` field's
    family to ``Categorical`` to model it. The order is the schema's order, so
    ``Table.to_records`` and the estimator agree on field positions.

    Args:
        schema: The schema.

    Returns:
        The modeled fields in schema order.
    """
    return tuple(
        f
        for f in schema
        if f.role is not Role.IGNORED and effective_family(f) != "Ignored"
    )
