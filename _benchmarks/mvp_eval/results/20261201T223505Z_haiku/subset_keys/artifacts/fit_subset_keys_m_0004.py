"""Refit dmx model m_0004 (mixture) with its seed.

Exported by dmx-mcp (dmx-learn 1.1.1). The script loads the data,
applies the schema, builds the estimator, and fits it as the agent did, with
the same seed and validation split. It prints the log-likelihoods as JSON;
they match the scores stored for m_0004 in the session registry.
"""

import json
import math
from typing import Any, List, Optional, Sequence, Tuple

from numpy.random import RandomState

from dmx.tabular import Schema, load_table
from dmx.utils.estimation import best_of
from dmx.utils.scores import heldout_log_likelihood

MODEL_ID = "m_0004"
DATA_PATH = (
    "/Users/walder2/dmx_github_llnl/dmx-learn/data/subset_keys/subset_keys_train.cs" "v"
)
EXPECTED_ROWS = 4140
SEED = 1
SPLIT_SEED = 1
VALIDATION_FRACTION = 0.2
MAX_ITS = 100
STRUCTURE = "mixture"
K = 4
RESTARTS = 5
DELTA = 1e-06
INIT_P = 0.1

SCHEMA = {
    "version": 1,
    "fields": [
        {
            "name": "key",
            "role": "ignored",
            "family": None,
            "candidates": [],
            "optional": False,
            "options": {
                "missing_rate": 0.0,
            },
            "sensitive": False,
        },
        {
            "name": "counter",
            "role": "count",
            "family": None,
            "candidates": [],
            "optional": False,
            "options": {
                "missing_rate": 0.0,
                "min_val": 0,
                "max_val": 30,
            },
            "sensitive": False,
        },
        {
            "name": "timer",
            "role": "positive_continuous",
            "family": None,
            "candidates": [],
            "optional": False,
            "options": {
                "missing_rate": 0.0,
            },
            "sensitive": False,
        },
        {
            "name": "key_sequence",
            "role": "sequence",
            "family": "Sequence",
            "candidates": [],
            "optional": False,
            "options": {
                "missing_rate": 0.0,
                "format": "literal",
            },
            "sensitive": False,
        },
    ],
}


def split_rows(records: Sequence[Any]) -> Tuple[List[Any], Optional[List[Any]]]:
    """Hold out a seeded validation sample, as the agent did."""
    if VALIDATION_FRACTION == 0.0:
        return list(records), None
    n = len(records)
    n_val = max(1, int(round(n * VALIDATION_FRACTION)))
    order = RandomState(SPLIT_SEED).permutation(n)
    val = [records[i] for i in order[:n_val]]
    train = [records[i] for i in order[n_val:]]
    return train, val


def fit(estimator: Any, train: Sequence[Any], val: Optional[Sequence[Any]]) -> Any:
    """Fit the best of RESTARTS random starts."""
    _, model = best_of(
        train,
        val,
        estimator,
        RESTARTS,
        MAX_ITS,
        INIT_P,
        DELTA,
        RandomState(SEED),
        verbose=False,
    )
    return model


def run() -> Tuple[Any, List[Any], Optional[List[Any]]]:
    """Load the data, apply the schema, split, and fit."""
    table = load_table(DATA_PATH)
    if len(table) != EXPECTED_ROWS:
        raise SystemExit(
            f"{DATA_PATH} has {len(table)} rows; expected {EXPECTED_ROWS}."
        )
    schema = Schema.from_dict(SCHEMA)
    train, val = split_rows(table.to_records(schema))
    model = fit(schema.to_estimator(STRUCTURE, K), train, val)
    return model, train, val


def finite(value: float) -> Optional[float]:
    """Return ``value``, or None if it is NaN or infinite."""
    return value if math.isfinite(value) else None


def main() -> None:
    """Fit the model and print its log-likelihoods as JSON."""
    model, train, val = run()
    held_out = None
    if val is not None:
        held_out = finite(heldout_log_likelihood(model, val).log_likelihood)
    report = {
        "model_id": MODEL_ID,
        "seed": SEED,
        "train_ll": finite(heldout_log_likelihood(model, train).log_likelihood),
        "heldout_ll": held_out,
    }
    print(json.dumps(report))


if __name__ == "__main__":
    main()
