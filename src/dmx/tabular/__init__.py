"""Tabular layer (layer 1): schemas that describe heterogeneous table fields.

The schema is the object a user and an agent edit in plain language. It never
involves an encoding step, so nothing here one-hot encodes a field.
"""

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
    "SCHEMA_VERSION",
    "FieldSpec",
    "InferenceConfig",
    "Role",
    "Schema",
    "SchemaError",
    "allowed_families",
    "infer_schema",
]
