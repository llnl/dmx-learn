"""Tabular layer (layer 1): schemas that describe heterogeneous table fields.

The schema is the object a user and an agent edit in plain language. It never
involves an encoding step, so nothing here one-hot encodes a field.
"""

from dmx.tabular.families import (
    DEFAULT_PSEUDO_COUNT,
    apply_defaults,
    available_candidates,
    build_estimator,
    candidate_families,
    default_family,
)
from dmx.tabular.infer import InferenceConfig, infer_schema
from dmx.tabular.schema import (
    SCHEMA_VERSION,
    FieldSpec,
    Role,
    Schema,
    SchemaError,
    allowed_families,
)

__all__ = [
    "DEFAULT_PSEUDO_COUNT",
    "SCHEMA_VERSION",
    "FieldSpec",
    "InferenceConfig",
    "Role",
    "Schema",
    "SchemaError",
    "allowed_families",
    "apply_defaults",
    "available_candidates",
    "build_estimator",
    "candidate_families",
    "default_family",
    "infer_schema",
]
