"""Run methods on synthetic cases and write a results table (#237).

A *method* is a function ``(case, seed) -> MethodResult``. The suite ships the
``get_dpm_mixture`` baseline and the structure search (``structure_search``,
#234). The external baselines (#238) are in :mod:`tests.agent_bench.baselines`,
kept out of :data:`METHODS` because they need benchmark-only dependencies.
"""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from dmx.search import (
    Blocks,
    Mixture,
    Node,
    SearchSteering,
    node_records,
    structure_search,
)
from dmx.tabular import Table
from dmx.utils.automatic import get_dpm_mixture, get_estimator
from tests.agent_bench.generators import Case, case_names, make_case
from tests.agent_bench.metrics import (
    adjusted_rand_index,
    heldout_ll_per_row,
    structure_recovery,
)

__all__ = [
    "MethodResult",
    "Row",
    "METHODS",
    "dpm_baseline",
    "search_method",
    "run_case",
    "run_suite",
    "to_markdown",
    "write_table",
]

#: Component cap and iteration limit for the baseline (small, to stay fast).
DPM_MAX_COMP = 10
DPM_MAX_ITS = 300


@dataclass(frozen=True)
class MethodResult:
    """What a method returns for one case.

    Attributes:
        model: Fitted distribution (must support ``seq_posterior``/density).
        k: Number of components found.
        blocks: Recovered field blocks, or ``None`` if the method has none.
        transform: Maps case records to the records ``model`` consumes, or
            ``None`` if the model takes the case's records as they are.
    """

    model: Any
    k: int
    blocks: Optional[Tuple[Tuple[int, ...], ...]] = None
    transform: Optional[Callable[[Sequence[Any]], Sequence[Any]]] = None


Method = Callable[[Case, int], MethodResult]


@dataclass(frozen=True)
class Row:
    """One results row (a method on a case)."""

    case: str
    method: str
    seed: int
    k_true: int
    k_hat: int
    heldout_ll: float
    ari: float
    structure: float
    k_exact: bool
    seconds: float


def dpm_baseline(case: Case, seed: int) -> MethodResult:
    """Fit ``get_dpm_mixture`` on the training records of ``case``.

    Args:
        case: Benchmark case.
        seed: Seed for the fit.

    Returns:
        The pruned Bayesian mixture and its component count.
    """
    est = get_estimator(case.train, use_bstats=True)
    model = get_dpm_mixture(
        case.train,
        estimator=est,
        max_comp=DPM_MAX_COMP,
        max_its=DPM_MAX_ITS,
        verbose=False,
        seed=seed,
    )
    return MethodResult(model, len(model.components))


def _mixture_k(node: Node) -> int:
    """Largest number of components of any mixture in ``node`` (1 if none)."""
    ks = [node.k] if isinstance(node, Mixture) else []
    ks += [_mixture_k(c) for c in node.children()]
    return max(ks, default=1)


def _search_blocks(node: Node, names: Sequence[str]) -> Tuple[Tuple[int, ...], ...]:
    """Field blocks a node keeps together; one block when it does not split."""
    if not isinstance(node, Blocks):
        return (tuple(range(len(names))),)
    out = []
    for child in node.children_:
        fields = set(_child_fields(child))
        out.append(tuple(i for i, n in enumerate(names) if n in fields))
    return tuple(b for b in out if b)


def _child_fields(node: Node) -> Sequence[str]:
    fields = getattr(node, "fields", None)
    if fields is not None:
        return tuple(fields)
    return tuple(f for c in node.children() for f in _child_fields(c))


def search_method(case: Case, seed: int) -> MethodResult:
    """Run :func:`dmx.search.structure_search` on the training records of ``case``.

    The case becomes a table and the schema is inferred; a first field planted
    as a group key (``truth.families[0] == "key"``) is given that role, because
    the generator documents it. The search runs with its default steering.

    Args:
        case: Benchmark case.
        seed: Search seed.

    Returns:
        The selected model, the largest mixture size in its structure, the field
        blocks it keeps, and the map from case records to the model's records.
    """
    names = list(case.field_names)
    table = Table(pd.DataFrame(case.train, columns=names))
    schema = table.infer_schema()
    if case.truth.families and case.truth.families[0] == "key":
        schema.set_role(names[0], "group_key")
    best = structure_search(table, schema, seed=seed, steering=SearchSteering()).best

    def transform(records: Sequence[Any]) -> Sequence[Any]:
        frame = Table(pd.DataFrame(list(records), columns=names))
        return node_records(frame, best.schema, best.node)

    return MethodResult(
        best.model,
        _mixture_k(best.node),
        _search_blocks(best.node, [f.name for f in schema]),
        transform,
    )


#: Registered methods (no external dependencies); see ``baselines.py`` for #238.
METHODS: Dict[str, Method] = {
    "get_dpm_mixture": dpm_baseline,
    "structure_search": search_method,
}


def _predict(model: Any, records: Sequence[Any]) -> Optional[np.ndarray]:
    """Most likely component per record, or ``None`` if the model has no single one.

    Independent blocks (a composite of mixtures) have no one latent class, so
    the adjusted Rand index is not defined for them and is reported as NaN.
    """
    if hasattr(model, "seq_posterior"):
        enc = model.dist_to_encoder().seq_encode(records)
        return np.asarray(np.argmax(model.seq_posterior(enc), axis=1))
    return None


def run_case(
    case: Case, methods: Optional[Dict[str, Method]] = None, seed: int = 0
) -> List[Row]:
    """Run every method on one case.

    Args:
        case: Benchmark case.
        methods: Name to method; defaults to :data:`METHODS`.
        seed: Seed passed to each method.

    Returns:
        One :class:`Row` per method.
    """
    rows = []
    for name, method in (methods or METHODS).items():
        start = time.perf_counter()
        res = method(case, seed)
        elapsed = time.perf_counter() - start
        rec = structure_recovery(res.k, case.truth.k, res.blocks, case.truth.blocks)
        convert = res.transform or (lambda records: records)
        labels = _predict(res.model, convert(case.train))
        rows.append(
            Row(
                case.name,
                name,
                seed,
                case.truth.k,
                res.k,
                heldout_ll_per_row(res.model, convert(case.test)),
                (
                    float("nan")
                    if labels is None
                    else adjusted_rand_index(case.truth.labels_train, labels)
                ),
                rec.score,
                rec.k_exact,
                elapsed,
            )
        )
    return rows


def run_suite(
    names: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (0,),
    methods: Optional[Dict[str, Method]] = None,
    **case_kwargs: Any,
) -> List[Row]:
    """Run methods on named cases over several seeds.

    Args:
        names: Case names; defaults to every generator.
        seeds: Seeds; each seeds both the generator and the methods.
        methods: Name to method; defaults to :data:`METHODS`.
        **case_kwargs: Passed to every generator (for example ``n_train``).

    Returns:
        All rows, ordered by seed, case, then method.
    """
    rows: List[Row] = []
    for seed in seeds:
        for name in names or case_names():
            case = make_case(name, seed=seed, **case_kwargs)
            rows.extend(run_case(case, methods, seed))
    return rows


_COLUMNS = (
    "case",
    "method",
    "seed",
    "k_true",
    "k_hat",
    "heldout_ll",
    "ari",
    "structure",
    "k_exact",
    "seconds",
)


def to_markdown(rows: Sequence[Row]) -> str:
    """Render rows as a Markdown table.

    Args:
        rows: Result rows.

    Returns:
        The table text.
    """
    lines = [
        "| " + " | ".join(_COLUMNS) + " |",
        "|" + "---|" * len(_COLUMNS),
    ]
    for row in rows:
        d = asdict(row)
        cells = [
            f"{d[c]:.3f}" if isinstance(d[c], float) else str(d[c]) for c in _COLUMNS
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_table(
    rows: Sequence[Row], out_dir: Path, stem: str = "results"
) -> Tuple[Path, Path]:
    """Write ``<stem>.md`` and ``<stem>.csv`` to ``out_dir``.

    Args:
        rows: Result rows.
        out_dir: Output directory (created if absent).
        stem: File name without extension.

    Returns:
        Paths of the Markdown and CSV files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    md, csv_path = out_dir / f"{stem}.md", out_dir / f"{stem}.csv"
    md.write_text(to_markdown(rows), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    return md, csv_path
