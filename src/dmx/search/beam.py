"""Deterministic beam search over model structures (#234, decision D28).

:func:`structure_search` starts from the independence model and a few mixtures,
asks the diagnostics (:mod:`dmx.search.moves`) what is wrong with each of the
best candidates, applies those moves, scores the results, and keeps the best
``beam_width``. It repeats until nothing new is proposed or a budget ends it.
Code drives the search and the caller steers it with
:class:`~dmx.search.moves.SearchSteering` (D2); no language model is needed.

**Seeds.** Every random step takes a seed derived from the search seed and a
label (:func:`dmx.search.fit.derive_seed`): a candidate's seed depends on its
structure, not on when the search reached it. The same seed therefore gives the
same path. The one exception is ``time_budget``, which cuts a run at a
wall-clock moment; use ``max_fits`` for a reproducible stop.

**Scale (D11).** Above ``subsample_threshold`` rows the search runs on a seeded
subsample, then refits the best ``refit_top`` candidates on all rows.

The result is a plain :class:`SearchResult` with every candidate, its parent,
the move and diagnostic that made it, and its scores. #235 renders it.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import numpy as np
import pandas as pd
from numpy.random import RandomState

from dmx.search.build import composite_of, node_fields
from dmx.search.fit import Fit, derive_seed, fit_candidate
from dmx.search.moves import Move, Proposal, SearchSteering, propose_moves
from dmx.search.structure import Composite, Mixture, Node, StructureError
from dmx.tabular import Schema, Table
from dmx.tabular.families import effective_family
from dmx.utils.progress import ProgressCallback, ProgressReporter
from dmx.utils.seeding import resolve_seed

__all__ = [
    "REFIT_TOP",
    "SCALE_ROWS",
    "SUBSAMPLE_ROWS",
    "Candidate",
    "SearchResult",
    "structure_search",
]

logger = logging.getLogger(__name__)

SCALE_ROWS = 100_000
"""Rows above which the search subsamples (the interactive scale target, D11)."""

SUBSAMPLE_ROWS = 20_000
"""Rows in the subsample the search runs on above :data:`SCALE_ROWS`."""

REFIT_TOP = 3
"""Candidates refit on all rows after a subsampled search."""


@dataclass(frozen=True, eq=False)
class Candidate:
    """One scored structure.

    Attributes:
        id: Position in :attr:`SearchResult.candidates`.
        parent: ``id`` of the candidate this one was derived from, or ``None``
            for a root.
        depth: Moves from a root.
        stage: ``"search"``, or ``"refit"`` for a refit on all rows.
        node: The structure node.
        schema: The schema (a family swap changes it).
        move: The move that produced it, with its diagnostic; ``None`` for a
            root or a refit.
        status: ``"scored"`` or ``"unscorable"`` (see ``reason``).
        reason: Why the candidate has no score.
        score: Objective score per row, higher is better; ``nan`` if unscorable.
        fold_lls: Held-out log-likelihood of each fold (``heldout_ll`` only).
        fold_sizes: Rows in each fold.
        num_params: Free parameters.
        seed: Seed of the candidate's fits.
        model: The fitted model (not in :meth:`to_dict`).
    """

    id: int
    parent: Optional[int]
    depth: int
    stage: str
    node: Node
    schema: Schema
    move: Optional[Move]
    status: str = "scored"
    reason: str = ""
    score: float = math.nan
    fold_lls: Tuple[float, ...] = ()
    fold_sizes: Tuple[int, ...] = ()
    num_params: int = 0
    seed: int = 0
    model: Any = field(default=None, repr=False)

    @property
    def key(self) -> str:
        """Return a string that is equal for equal structures and families."""
        return _key(self.schema, self.node)

    @property
    def se(self) -> float:
        """Return the standard error of the per-row score across folds.

        ``nan`` unless the candidate has at least two folds.
        """
        if len(self.fold_lls) < 2:
            return math.nan
        per_row = np.asarray(self.fold_lls) / np.asarray(self.fold_sizes)
        return float(per_row.std(ddof=1) / math.sqrt(len(per_row)))

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-ready dict (without the model and schema objects)."""
        move = None
        if self.move is not None:
            move = {
                "kind": self.move.kind,
                "description": self.move.description,
                "trigger": _jsonable(self.move.trigger),
            }
        return {
            "id": self.id,
            "parent": self.parent,
            "depth": self.depth,
            "stage": self.stage,
            "node": self.node.to_dict(),
            "families": _families(self.schema, self.node),
            "move": move,
            "status": self.status,
            "reason": self.reason,
            "score": self.score,
            "se": self.se,
            "fold_lls": list(self.fold_lls),
            "fold_sizes": list(self.fold_sizes),
            "num_params": self.num_params,
            "seed": self.seed,
        }


@dataclass(frozen=True, eq=False)
class SearchResult:
    """The outcome of :func:`structure_search`.

    Attributes:
        candidates: Every candidate, in the order it was fitted.
        best_id: ``id`` of the selected candidate.
        seed: The search seed (reported, and enough to repeat the search).
        steering: The arguments the search ran with.
        n_rows: Rows in the table.
        n_search_rows: Rows the search ran on (fewer than ``n_rows`` when it
            subsampled).
        subsampled: True if the search ran on a subsample and refit the top
            candidates on all rows (D11).
        fits: Candidates fitted (what ``max_fits`` limits).
        seconds: Wall-clock time of the search.
        stopped_by: ``"converged"``, ``"max_depth"``, ``"max_fits"`` or
            ``"time"``.
        skipped: Moves the diagnostics proposed that were not built, as
            ``(parent id, kind, reason)``.
    """

    candidates: Tuple[Candidate, ...]
    best_id: int
    seed: int
    steering: SearchSteering
    n_rows: int
    n_search_rows: int
    subsampled: bool
    fits: int
    seconds: float
    stopped_by: str
    skipped: Tuple[Tuple[int, str, str], ...] = ()

    @property
    def best(self) -> Candidate:
        """Return the selected candidate."""
        return self.candidates[self.best_id]

    def lineage(self, candidate_id: Optional[int] = None) -> Tuple[Candidate, ...]:
        """Return the chain of candidates from a root to ``candidate_id``.

        Args:
            candidate_id: Defaults to the selected candidate.

        Returns:
            Candidates in order, root first.
        """
        cur: Optional[int] = self.best_id if candidate_id is None else candidate_id
        chain: List[Candidate] = []
        while cur is not None:
            chain.append(self.candidates[cur])
            cur = self.candidates[cur].parent
        return tuple(reversed(chain))

    def leaderboard(self) -> pd.DataFrame:
        """Return the final-stage candidates, best score first.

        Returns:
            One row per scored candidate of the last stage (the refits when the
            search subsampled): ``id``, ``parent``, ``depth``, ``move``,
            ``score``, ``se``, ``num_params``, ``selected``, ``node``.
        """
        stage = "refit" if self.subsampled else "search"
        rows = [
            {
                "id": c.id,
                "parent": c.parent,
                "depth": c.depth,
                "move": c.move.kind if c.move else "",
                "score": c.score,
                "se": c.se,
                "num_params": c.num_params,
                "selected": c.id == self.best_id,
                "node": c.node.to_json(indent=None),
            }
            for c in self.candidates
            if c.stage == stage and c.status == "scored"
        ]
        frame = pd.DataFrame(
            rows,
            columns=[
                "id",
                "parent",
                "depth",
                "move",
                "score",
                "se",
                "num_params",
                "selected",
                "node",
            ],
        )
        return frame.sort_values(["score", "id"], ascending=[False, True]).reset_index(
            drop=True
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-ready dict of the whole search."""
        return {
            "seed": self.seed,
            "steering": self.steering.to_dict(),
            "n_rows": self.n_rows,
            "n_search_rows": self.n_search_rows,
            "subsampled": self.subsampled,
            "fits": self.fits,
            "seconds": self.seconds,
            "stopped_by": self.stopped_by,
            "best_id": self.best_id,
            "candidates": [c.to_dict() for c in self.candidates],
            "skipped": [list(s) for s in self.skipped],
        }


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars and tuples inside a trigger to JSON values."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _families(schema: Schema, node: Node) -> Dict[str, str]:
    names = sorted(set(_used(schema, node)))
    return {n: effective_family(schema[n]) for n in names}


def _used(schema: Schema, node: Node) -> Tuple[str, ...]:
    try:
        return node_fields(schema, node)
    except StructureError:  # pragma: no cover - nodes are validated before use
        return ()


def _key(schema: Schema, node: Node) -> str:
    fams = sorted(_families(schema, node).items())
    return node.to_json(indent=None) + "|" + repr(fams)


class _Stop(Exception):
    """Raised inside the search when a budget runs out."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Search:
    """State of one search (kept in a class so the budgets are shared)."""

    def __init__(
        self,
        table: Table,
        seed: int,
        steering: SearchSteering,
        reporter: ProgressReporter,
    ) -> None:
        self.table = table
        self.seed = seed
        self.steer = steering
        self.reporter = reporter
        self.candidates: List[Candidate] = []
        self.skipped: List[Tuple[int, str, str]] = []
        self.seen: Set[str] = set()
        self.fits = 0
        self.start = time.perf_counter()
        self.fold_seed = derive_seed(seed, "folds")

    def check(self) -> None:
        if self.fits >= self.steer.max_fits:
            raise _Stop("max_fits")
        budget = self.steer.time_budget
        if budget is not None and time.perf_counter() - self.start >= budget:
            raise _Stop("time")

    def evaluate(
        self,
        schema: Schema,
        node: Node,
        parent: Optional[Candidate],
        move: Optional[Move],
        stage: str = "search",
        table: Optional[Table] = None,
        prev: Optional[Any] = None,
    ) -> Optional[Candidate]:
        """Fit and score a candidate; ``None`` if its structure was seen."""
        key = _key(schema, node)
        if stage == "search":
            if key in self.seen:
                return None
            self.seen.add(key)
        if stage == "search":
            self.check()
        self.fits += 1
        seed = derive_seed(self.seed, f"{stage}|{key}")
        depth = 0 if parent is None else parent.depth + (stage == "search")
        base: Dict[str, Any] = {
            "id": len(self.candidates),
            "parent": None if parent is None else parent.id,
            "depth": depth,
            "stage": stage,
            "node": node,
            "schema": schema,
            "move": move,
            "seed": seed,
        }
        try:
            fit: Fit = fit_candidate(
                table or self.table,
                schema,
                node,
                seed=seed,
                objective=self.steer.objective,
                k_folds=self.steer.k_folds,
                max_its=self.steer.max_its,
                prev=prev,
                fold_seed=self.fold_seed,
            )
        except (TypeError, StructureError, ValueError) as exc:
            cand = Candidate(status="unscorable", reason=str(exc), **base)
        else:
            cand = Candidate(
                score=fit.score,
                fold_lls=fit.fold_lls,
                fold_sizes=fit.fold_sizes,
                num_params=fit.num_params,
                model=fit.model,
                **base,
            )
        self.candidates.append(cand)
        self.reporter.message(
            f"candidate {cand.id} ({move.kind if move else 'root'}): "
            f"{cand.status} score={cand.score:.4f}\n"
        )
        self.reporter.event(
            "result",
            metrics={
                "candidate": cand.id,
                "parent": cand.parent,
                "move": move.kind if move else None,
                "score": cand.score,
                "fits": self.fits,
            },
        )
        return cand


def _k_ladder(k_range: Tuple[int, int]) -> List[int]:
    lo, hi = k_range
    ks = []
    k = lo
    while k < hi:
        ks.append(k)
        k *= 2
    ks.append(hi)
    return ks


def _root_schema(schema: Schema, fixed: Mapping[str, str]) -> Schema:
    out = Schema(schema.fields)
    for name, family in fixed.items():
        out.set_family(name, family)
    return out


def _expandable(node: Node) -> bool:
    try:
        composite_of(node)
    except StructureError:
        return False
    return True


def _ranked(cands: List[Candidate]) -> List[Candidate]:
    ok = [c for c in cands if c.status == "scored"]
    return sorted(ok, key=lambda c: (-c.score, c.id))


def _select(cands: List[Candidate], objective: str) -> Candidate:
    """Pick the best candidate, with the one-standard-error rule for held-out LL.

    Among candidates within one standard error of the best score, the one with
    the fewest parameters wins (ties go to the higher score). Information
    criteria already penalize size, so they take the best score.
    """
    ranked = _ranked(cands)
    if not ranked:
        raise ValueError("No candidate could be scored.")
    best = ranked[0]
    if objective != "heldout_ll" or math.isnan(best.se):
        return best
    near = [c for c in ranked if c.score >= best.score - best.se]
    return min(near, key=lambda c: (c.num_params, -c.score, c.id))


def _roots(search: _Search, schema: Schema, steer: SearchSteering) -> List[Candidate]:
    roots: List[Candidate] = []
    base = _root_schema(schema, steer.fixed_families)
    nodes: List[Node] = [Composite()]
    if "change_k" not in steer.forbid or steer.k_range[0] == steer.k_range[1]:
        nodes += [Mixture(Composite(), k) for k in _k_ladder(steer.k_range)]
    else:
        nodes.append(Mixture(Composite(), steer.k_range[0]))
    nodes += list(steer.start_nodes)
    for node in nodes:
        cand = search.evaluate(base, node, None, None)
        if cand is not None:
            roots.append(cand)
    return roots


def _expand(search: _Search, parent: Candidate) -> List[Candidate]:
    """Propose, fit and return the new candidates derived from ``parent``."""
    if not _expandable(parent.node):
        return []
    search.check()
    prop: Proposal = propose_moves(
        search.table,
        parent.schema,
        parent.node,
        seed=derive_seed(search.seed, f"moves|{parent.key}"),
        steering=search.steer,
        model=parent.model,
    )
    for sk in prop.skipped:
        search.skipped.append((parent.id, sk.kind, sk.reason))
    out: List[Candidate] = []
    for move in prop.moves:
        cand = search.evaluate(move.schema, move.node, parent, move)
        if cand is not None:
            out.append(cand)
    return out


def _run(search: _Search, schema: Schema) -> str:
    steer = search.steer
    try:
        roots = _roots(search, schema, steer)
        beam = _ranked(roots)[: steer.beam_width]
        expanded: Set[int] = set()
        for _ in range(steer.max_depth):
            fresh: List[Candidate] = []
            for parent in beam:
                if parent.id in expanded:
                    continue
                expanded.add(parent.id)
                fresh.extend(_expand(search, parent))
            if not fresh:
                return "converged"
            beam = _ranked(beam + fresh)[: steer.beam_width]
        return "max_depth"
    except _Stop as stop:
        return stop.reason


def _subsample(table: Table, rows: int, seed: int) -> Table:
    idx = np.sort(
        RandomState(derive_seed(seed, "subsample")).choice(
            len(table), rows, replace=False
        )
    )
    return Table(table.df.iloc[idx].reset_index(drop=True), table.source)


def _refit(search: _Search, full: Table, top: int) -> None:
    """Refit the best candidates on all rows (D11); each is a ``refit`` stage."""
    pool = _ranked([c for c in search.candidates if c.stage == "search"])
    chosen = [_select(pool, search.steer.objective)]
    for cand in pool:
        if len(chosen) >= top:
            break
        if cand not in chosen:
            chosen.append(cand)
    # The refit is bounded by ``refit_top``, not by the search budgets.
    for cand in chosen:
        search.evaluate(cand.schema, cand.node, cand, None, "refit", full, cand.model)


def structure_search(
    table: Table,
    schema: Schema,
    *,
    seed: Optional[int] = None,
    steering: Optional[SearchSteering] = None,
    subsample_threshold: int = SCALE_ROWS,
    subsample_rows: int = SUBSAMPLE_ROWS,
    refit_top: int = REFIT_TOP,
    verbose: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
) -> SearchResult:
    """Search for a model structure that suits a table.

    Args:
        table: The loaded table.
        schema: The schema; families that are unset use the role's default.
        seed: Search seed. ``None`` draws one; the seed used is on the result
            and goes to ``progress_callback`` as a ``"start"`` event. The same
            seed gives the same search path.
        steering: What to forbid, fix, and spend. Defaults to
            :class:`~dmx.search.moves.SearchSteering` ``()``.
        subsample_threshold: Rows above which the search runs on a subsample
            and refits the top candidates on all rows (D11).
        subsample_rows: Rows in that subsample, at most ``subsample_threshold``.
        refit_top: Candidates refit on all rows after a subsampled search.
        verbose: Write one line per fitted candidate to standard output
            (always logged at DEBUG).
        progress_callback: Receives a
            :class:`~dmx.utils.progress.ProgressEvent` per fitted candidate.

    Returns:
        The :class:`SearchResult`.

    Raises:
        ValueError: If an argument is out of range or no candidate can be
            scored.
        StructureError: If a start node is invalid for the schema.
    """
    steer = steering or SearchSteering()
    if refit_top < 1 or not 1 <= subsample_rows <= max(subsample_threshold, 1):
        raise ValueError(
            "refit_top must be at least 1 and subsample_rows must be between 1 "
            "and subsample_threshold."
        )
    n = len(table)
    if n < 2 * steer.k_folds:
        raise ValueError(f"Search needs at least {2 * steer.k_folds} rows, got {n}.")
    used = resolve_seed(seed)
    reporter = ProgressReporter(
        "structure_search", logger, None, verbose, progress_callback
    )
    reporter.start(used)
    sub = n > subsample_threshold
    work = _subsample(table, subsample_rows, used) if sub else table
    search = _Search(work, used, steer, reporter)
    stopped = _run(search, schema)
    if sub:
        _refit(search, table, refit_top)
        final = [c for c in search.candidates if c.stage == "refit"]
    else:
        final = search.candidates
    best = _select(final, steer.objective)
    seconds = time.perf_counter() - search.start
    return SearchResult(
        candidates=tuple(search.candidates),
        best_id=best.id,
        seed=used,
        steering=steer,
        n_rows=n,
        n_search_rows=len(work),
        subsampled=sub,
        fits=sum(1 for c in search.candidates if c.stage == "search"),
        seconds=seconds,
        stopped_by=stopped,
        skipped=tuple(search.skipped),
    )
