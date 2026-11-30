"""Tabular layer (layer 1): schemas that describe heterogeneous table fields.

The schema is the object a user and an agent edit in plain language. It never
involves an encoding step, so nothing here one-hot encodes a field.
"""

from dmx.tabular.build import DEFAULT_DPM_COMPONENTS, STRUCTURES, to_estimator
from dmx.tabular.families import (
    DEFAULT_PSEUDO_COUNT,
    apply_defaults,
    available_candidates,
    bstats_families,
    build_estimator,
    candidate_families,
    default_family,
    effective_family,
    modeled_fields,
)
from dmx.tabular.infer import InferenceConfig, infer_schema
from dmx.tabular.records import TableError
from dmx.tabular.schema import (
    SCHEMA_VERSION,
    FieldSpec,
    Role,
    Schema,
    SchemaError,
    allowed_families,
)
from dmx.tabular.table import Table, load_table

__all__ = [
    "DEFAULT_DPM_COMPONENTS",
    "DEFAULT_PSEUDO_COUNT",
    "SCHEMA_VERSION",
    "STRUCTURES",
    "FieldSpec",
    "InferenceConfig",
    "Role",
    "Schema",
    "SchemaError",
    "Table",
    "TableError",
    "allowed_families",
    "apply_defaults",
    "available_candidates",
    "bstats_families",
    "build_estimator",
    "candidate_families",
    "default_family",
    "effective_family",
    "modeled_fields",
    "infer_schema",
    "load_table",
    "to_estimator",
]
