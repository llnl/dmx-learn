"""Structure search for dmx models (Layer 2).

This package starts with the structure grammar (:mod:`dmx.search.structure`) and
the builder that turns a schema and a node into an estimator
(:mod:`dmx.search.build`). Per-field diagnostics
(:mod:`dmx.search.field_diagnostics`) and the residual dependence matrix
(:mod:`dmx.search.residual_dependence`), component health
(:mod:`dmx.search.component_health`) feed the moves
(:mod:`dmx.search.moves`) of the beam search (:mod:`dmx.search.beam`), and
:class:`~dmx.search.report.SearchReport` renders a search for a reader.

It imports ``dmx.stats``, ``dmx.bstats``, ``dmx.utils`` and ``dmx.tabular``, never
``dmx.agent``, and no optional extra at import time.
"""

from dmx.search.beam import (
    REFIT_TOP,
    SCALE_ROWS,
    SUBSAMPLE_ROWS,
    Candidate,
    SearchResult,
    structure_search,
)
from dmx.search.build import build_estimator, composite_of, node_fields, node_records
from dmx.search.component_health import (
    AMBIGUOUS_FRAC,
    AMBIGUOUS_P,
    DUP_KL,
    IRRELEVANT_MI,
    MIN_GROUP_DIV,
    MIN_WEIGHT,
    N_SAMPLES,
    ComponentHealth,
    ComponentPair,
    EntropySummary,
    FieldRelevance,
    GroupDivergence,
    diagnose_components,
)
from dmx.search.field_diagnostics import (
    MIN_GAIN,
    MIN_Z,
    FamilyFit,
    FieldDiagnostic,
    FieldDiagnostics,
    diagnose_fields,
)
from dmx.search.fit import OBJECTIVES, Fit, derive_seed, fit_candidate
from dmx.search.moves import (
    MAX_SPLITS,
    MOVE_KINDS,
    Move,
    Proposal,
    SearchSteering,
    Skipped,
    propose_moves,
)
from dmx.search.report import (
    REPORT_VERSION,
    LeaderboardRow,
    LineageNode,
    SearchReport,
    node_label,
)
from dmx.search.residual_dependence import (
    MAX_BINS,
    MAX_SYMBOLS,
    MIN_GAP,
    NOISE_Z,
    REPS,
    DependencePair,
    ResidualDependence,
    residual_dependence,
)
from dmx.search.structure import (
    SEQUENCE_FAMILIES,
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
)

__all__ = [
    "REFIT_TOP",
    "SCALE_ROWS",
    "SUBSAMPLE_ROWS",
    "Candidate",
    "SearchResult",
    "structure_search",
    "OBJECTIVES",
    "Fit",
    "derive_seed",
    "fit_candidate",
    "MAX_SPLITS",
    "MOVE_KINDS",
    "Move",
    "Proposal",
    "SearchSteering",
    "Skipped",
    "propose_moves",
    "AMBIGUOUS_FRAC",
    "AMBIGUOUS_P",
    "DUP_KL",
    "IRRELEVANT_MI",
    "MIN_GROUP_DIV",
    "MIN_WEIGHT",
    "N_SAMPLES",
    "ComponentHealth",
    "ComponentPair",
    "EntropySummary",
    "FieldRelevance",
    "GroupDivergence",
    "diagnose_components",
    "MAX_BINS",
    "MAX_SYMBOLS",
    "MIN_GAP",
    "NOISE_Z",
    "REPS",
    "DependencePair",
    "ResidualDependence",
    "residual_dependence",
    "REPORT_VERSION",
    "LeaderboardRow",
    "LineageNode",
    "SearchReport",
    "node_label",
    "composite_of",
    "MIN_GAIN",
    "MIN_Z",
    "FamilyFit",
    "FieldDiagnostic",
    "FieldDiagnostics",
    "diagnose_fields",
    "SEQUENCE_FAMILIES",
    "STRUCTURE_VERSION",
    "Blocks",
    "Composite",
    "Coupled",
    "GaussianBlock",
    "Hierarchical",
    "Keyed",
    "Mixture",
    "Node",
    "Sequence",
    "StructureError",
    "TreeOverFields",
    "build_estimator",
    "node_fields",
    "node_records",
]
