"""Build a whole-model estimator from a :class:`~dmx.tabular.schema.Schema`.

Three structures are available, all over the same per-field estimators from
:func:`~dmx.tabular.families.build_estimator`, in the field order of
:func:`~dmx.tabular.families.modeled_fields` (the order of the records from
``Table.to_records``):

``"composite"``
    One independent estimator per field (the independence baseline).
``"mixture"``
    A ``k``-component mixture whose components are that composite: one latent
    class.
``"dpm"``
    A Dirichlet-process mixture with up to ``k`` components over a
    ``dmx.bstats`` composite. Every modeled field needs a family that exists in
    ``dmx.bstats``.

**Differences from** ``dmx.utils.automatic.get_estimator`` (which inspects the
data instead of reading a schema; both give a composite of per-field
estimators):

=================  =====================  =================================
Field kind         ``get_estimator``      ``schema.to_estimator``
=================  =====================  =================================
string label       ``Categorical``        same
real number        ``Gaussian``           same (``continuous``)
skewed positive    ``Gaussian``           ``LogGaussian``; ``Gamma`` in
                                          ``dmx.bstats``
integer            ``Categorical``        ``Poisson`` for ``count``; same
                                          for small ``categorical`` codes
missing values     ``Optional`` wrapper   same (the schema's ``optional``)
list of items      ``Sequence`` of the    ``BernoulliSet`` for ``set``,
                   item estimator         ``MarkovChain`` for ``sequence``
                                          (``Sequence`` in ``dmx.bstats``)
id, group key      ``Categorical``        left out of the model
free text          inspected as a list    ``Multinomial`` token bag
=================  =====================  =================================

The schema is explicit, so every difference is a role the user can see and
change; ``get_estimator`` guesses from values and cannot tell a count from a
code. ``tests/tabular/test_build.py`` pins these differences on the repo CSVs.
"""

from __future__ import annotations

from typing import Any, List, Optional

from dmx.bstats import CompositeEstimator as BCompositeEstimator
from dmx.bstats import MixtureEstimator as BMixtureEstimator
from dmx.bstats.dpm import DirichletProcessMixtureEstimator
from dmx.stats import CompositeEstimator, MixtureEstimator
from dmx.tabular.families import DEFAULT_PSEUDO_COUNT, build_estimator, modeled_fields
from dmx.tabular.schema import Schema, SchemaError

STRUCTURES = ("composite", "mixture", "dpm")
DEFAULT_DPM_COMPONENTS = 20
"""Truncation level of a ``"dpm"`` when ``k`` is not given (as ``get_dpm_mixture``)."""


def _check_k(structure: str, k: Optional[int]) -> int:
    if structure == "composite":
        if k is not None:
            raise SchemaError("k applies to the 'mixture' and 'dpm' structures only.")
        return 0
    if k is None:
        if structure == "mixture":
            raise SchemaError(
                "The 'mixture' structure needs k, the number of components."
            )
        k = DEFAULT_DPM_COMPONENTS
    if isinstance(k, bool) or not isinstance(k, int) or k < 2:
        raise SchemaError(f"k must be an integer of at least 2, got {k!r}.")
    return k


def to_estimator(
    schema: Schema,
    structure: str = "composite",
    k: Optional[int] = None,
    *,
    use_bstats: Optional[bool] = None,
    pseudo_count: Optional[float] = DEFAULT_PSEUDO_COUNT,
) -> Any:
    """Build an estimator for the records of a schema.

    Args:
        schema: The schema. Fields with no ``family`` use the role's default.
        structure: ``"composite"``, ``"mixture"`` or ``"dpm"``.
        k: Components for ``"mixture"`` (required) or the most a ``"dpm"``
            may use (default 20). Not allowed for ``"composite"``.
        use_bstats: Build ``dmx.bstats`` estimators. Defaults to false, and to
            true for ``"dpm"`` (which cannot be anything else).
        pseudo_count: Passed to ``build_estimator``.

    Returns:
        A ``CompositeEstimator``, ``MixtureEstimator`` or
        ``DirichletProcessMixtureEstimator`` from the chosen package.

    Raises:
        SchemaError: On an unknown structure, a bad ``k``, no modeled fields,
            a family missing from ``dmx.bstats``, or ``use_bstats=False`` with
            ``"dpm"``.
    """
    if structure not in STRUCTURES:
        raise SchemaError(
            f"Unknown structure {structure!r}. Valid: {', '.join(STRUCTURES)}."
        )
    count = _check_k(structure, k)
    if structure == "dpm":
        if use_bstats is False:
            raise SchemaError(
                "The 'dpm' structure is built from dmx.bstats estimators."
            )
        use_bstats = True
    use_bstats = bool(use_bstats)
    fields = modeled_fields(schema)
    if not fields:
        raise SchemaError("The schema has no modeled fields.")
    parts: List[Any] = [
        build_estimator(
            f,
            use_bstats=use_bstats,
            pseudo_count=pseudo_count,
            dpm=structure == "dpm",
        )
        for f in fields
    ]
    composite: Any = (BCompositeEstimator if use_bstats else CompositeEstimator)(parts)
    if structure == "composite":
        return composite
    comps: List[Any] = [composite] * count
    if structure == "dpm":
        return DirichletProcessMixtureEstimator(comps)
    return (BMixtureEstimator if use_bstats else MixtureEstimator)(comps)
