"""Regenerate the schema-inference corpus (#217).

Run ``python tests/tabular/corpus/build_corpus.py`` to rewrite every
``<name>.csv`` and ``<name>.schema.json`` here. The expected schemas are
written by hand below (roles and ``optional`` flags only); they are not
produced by ``infer_schema``. ``test_corpus.py`` checks inference against
them. The tables are small and seeded, so the files are stable.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = HERE.parents[2] / "data"
N = 200

# name -> (role, optional[, delimiter]) per column.
Expected = Dict[str, tuple]


def _write(
    name: str, df: pd.DataFrame, expected: Expected, group_key: Optional[str] = None
) -> None:
    assert list(df.columns) == list(expected), name
    fields: List[dict] = []
    for col, spec in expected.items():
        field = {"name": col, "role": spec[0], "optional": spec[1]}
        if len(spec) > 2:
            field["options"] = {"delimiter": spec[2]}
        fields.append(field)
    df.to_csv(HERE / f"{name}.csv", index=False)
    payload = {"group_key": group_key, "fields": fields}
    (HERE / f"{name}.schema.json").write_text(
        __import__("json").dumps(payload, indent=2) + "\n"
    )


def ids_and_constants(rng: np.random.RandomState) -> None:
    df = pd.DataFrame(
        {
            "row_id": np.arange(1000, 1000 + N),
            "uuid": [f"u-{i:05d}-{rng.randint(1000):03d}" for i in range(N)],
            "source": ["import"] * N,
            "version": [3] * N,
        }
    )
    _write(
        "ids_and_constants",
        df,
        {
            "row_id": ("id", False),
            "uuid": ("id", False),
            "source": ("ignored", False),
            "version": ("ignored", False),
        },
    )


def skewed_numeric(rng: np.random.RandomState) -> None:
    df = pd.DataFrame(
        {
            "latency": rng.lognormal(0.0, 1.2, N),
            "height": rng.normal(170.0, 10.0, N),
            "balance": rng.randint(-50, 50, N),
            "ratio": rng.uniform(-1.0, 1.0, N),
        }
    )
    _write(
        "skewed_numeric",
        df,
        {
            "latency": ("positive_continuous", False),
            "height": ("continuous", False),
            "balance": ("continuous", False),
            "ratio": ("continuous", False),
        },
    )


def integer_cardinality(rng: np.random.RandomState) -> None:
    df = pd.DataFrame(
        {
            "flag": rng.randint(0, 2, N),
            "grade": rng.randint(0, 5, N),
            "clicks": rng.poisson(30, N),
            "visits": rng.poisson(12.0, N).astype(float),
        }
    )
    _write(
        "integer_cardinality",
        df,
        {
            "flag": ("binary", False),
            "grade": ("categorical", False),
            "clicks": ("count", False),
            "visits": ("count", False),
        },
    )


def list_like_strings(rng: np.random.RandomState) -> None:
    tags = [f"t{i}" for i in range(30)]
    sets = [
        "|".join(rng.choice(tags, rng.randint(2, 6), replace=False)) for _ in range(N)
    ]
    steps = ["a", "b", "c"]
    seqs = [",".join(rng.choice(steps, rng.randint(4, 9))) for _ in range(N)]
    lits = [
        str(list(rng.choice(tags, rng.randint(2, 6), replace=False))) for _ in range(N)
    ]
    df = pd.DataFrame({"tags": sets, "path": seqs, "labels": lits})
    _write(
        "list_like_strings",
        df,
        {
            "tags": ("set", False, "|"),
            "path": ("sequence", False, ","),
            "labels": ("set", False),
        },
    )


def text_and_datetimes(rng: np.random.RandomState) -> None:
    words = "the quick brown fox jumps over lazy dog and then runs home".split()
    text = [" ".join(rng.choice(words, rng.randint(6, 12))) for _ in range(N)]
    days = pd.date_range("2021-01-01", periods=N, freq="D")
    stamps = days + pd.to_timedelta(rng.randint(0, 86400, N), unit="s")
    df = pd.DataFrame(
        {
            "comment": text,
            "day": days.strftime("%Y-%m-%d"),
            "stamp": stamps.strftime("%Y-%m-%d %H:%M:%S"),
            "color": rng.choice(["red", "green", "blue", "gold"], N),
            "verdict": rng.choice(["yes", "no"], N),
        }
    )
    _write(
        "text_and_datetimes",
        df,
        {
            "comment": ("text_bag", False),
            "day": ("datetime", False),
            "stamp": ("datetime", False),
            "color": ("categorical", False),
            "verdict": ("binary", False),
        },
    )


def heavy_missingness(rng: np.random.RandomState) -> None:
    def holey(values: Any, rate: float) -> Any:
        s = pd.Series(values, dtype=object)
        s[rng.rand(N) < rate] = None
        return s

    df = pd.DataFrame(
        {
            "score": holey(rng.normal(0.0, 1.0, N), 0.6).astype(float),
            "grade": holey(rng.randint(0, 5, N), 0.8).astype(float),
            "city": holey(rng.choice(["x", "y", "z", "w"], N), 0.7),
            "empty": pd.Series([None] * N, dtype=object),
            "clean": rng.normal(0.0, 1.0, N),
        }
    )
    _write(
        "heavy_missingness",
        df,
        {
            "score": ("continuous", True),
            "grade": ("categorical", True),
            "city": ("categorical", True),
            "empty": ("ignored", True),
            "clean": ("continuous", False),
        },
    )


def group_key_panel(rng: np.random.RandomState) -> None:
    df = pd.DataFrame(
        {
            "account": np.repeat([f"acct_{i}" for i in range(10)], N // 10),
            "amount": rng.lognormal(3.0, 1.0, N),
            "n_items": rng.poisson(20, N),
        }
    )
    _write(
        "group_key_panel",
        df,
        {
            "account": ("categorical", False),
            "amount": ("positive_continuous", False),
            "n_items": ("count", False),
        },
        group_key="account",
    )


def derived() -> None:
    sd = pd.read_csv(DATA / "search_depth" / "search_depth_train_data.csv").head(300)
    _write(
        "search_depth",
        sd,
        {
            "user_id": ("categorical", False),
            "failed_logins": ("count", False),
            "session_time": ("count", False),
            "process_id": ("categorical", False),
        },
        group_key="user_id",
    )
    sk = pd.read_csv(DATA / "subset_keys" / "subset_keys_train.csv").head(150)
    _write(
        "subset_keys",
        sk,
        {
            "key": ("categorical", False),
            "counter": ("count", False),
            "timer": ("positive_continuous", False),
            "key_sequence": ("sequence", False),
        },
    )
    ps = pd.read_csv(DATA / "process_sequences" / "process_sequence_train.csv").head(
        150
    )
    _write(
        "process_sequences",
        ps,
        {"user_id": ("categorical", False), "process_sequence": ("ignored", False)},
        group_key="user_id",
    )


def main() -> None:
    rng = np.random.RandomState(0)
    for build in (
        ids_and_constants,
        skewed_numeric,
        integer_cardinality,
        list_like_strings,
        text_and_datetimes,
        heavy_missingness,
        group_key_panel,
    ):
        build(rng)
    derived()


if __name__ == "__main__":
    main()
