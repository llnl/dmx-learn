"""Structure search for dmx models (Layer 2).

This package starts with the structure grammar (:mod:`dmx.search.structure`) and
the builder that turns a schema and a node into an estimator
(:mod:`dmx.search.build`). Diagnostics and the search driver build on them.

It imports ``dmx.stats``, ``dmx.bstats``, ``dmx.utils`` and ``dmx.tabular``, never
``dmx.agent``, and no optional extra at import time.
"""

from dmx.search.build import build_estimator, node_fields, node_records
from dmx.search.structure import (
    SEQUENCE_FAMILIES,
    STRUCTURE_VERSION,
    Blocks,
    Composite,
    Coupled,
    Hierarchical,
    Keyed,
    Mixture,
    Node,
    Sequence,
    StructureError,
    TreeOverFields,
)

__all__ = [
    "SEQUENCE_FAMILIES",
    "STRUCTURE_VERSION",
    "Blocks",
    "Composite",
    "Coupled",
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
