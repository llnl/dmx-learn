"""A readable record of one structure search (#235, decision D29).

:class:`SearchReport` turns a :class:`~dmx.search.beam.SearchResult` into three
things a person (or an agent) can check:

* a **leaderboard** of the final candidates, with a confidence interval from the
  held-out folds;
* a **lineage tree** of every candidate: the move that made it, the diagnostic
  that proposed the move, and the score change against its parent;
* a **rationale** for the selection, including when the one-standard-error rule
  chose a smaller model than the top score.

The report states facts and numbers. It does not interpret them (D2: the agent
explains). It renders to a versioned dict, JSON text and Markdown. It holds
field names, family names and numbers, never data values: the group labels of a
``Keyed`` node are summarized by their count.

Building a report is deterministic and uses no random numbers, so it has no seed
of its own; it reports the seed of the search. ``dmx.search`` does not know the
session. The agent layer registers a report through
:meth:`dmx.agent.store.SessionStore.add_report`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
from scipy import stats as sps

from dmx.search.beam import Candidate, SearchResult
from dmx.search.build import node_fields
from dmx.search.structure import Node, StructureError
from dmx.tabular import Schema
from dmx.tabular.families import effective_family

__all__ = [
    "REPORT_VERSION",
    "LeaderboardRow",
    "LineageNode",
    "SearchReport",
    "node_label",
]

REPORT_VERSION = "dmx.search.report/1"
"""Version string of :meth:`SearchReport.to_dict`."""

_NA = "n/a"


def node_label(node: Node) -> str:
    """Return a short text for a structure node, without data values.

    Args:
        node: Any structure node.

    Returns:
        For example ``"Mixture(k=4, Composite)"``. A ``Keyed`` node's group
        labels are data values, so only their count is shown.
    """
    parts: List[str] = []
    kids: List[str] = []
    for f in fields(node):
        value = getattr(node, f.name)
        if f.name in node.SINGLE:
            kids.append(node_label(value))
        elif f.name in node.MANY:
            kids.extend(node_label(c) for c in value)
        elif f.name == "groups":
            parts.append(f"groups={len(value)}")
        elif value is None:
            continue
        elif isinstance(value, tuple):
            parts.append(f"{f.name}=[{', '.join(str(v) for v in value)}]")
        else:
            parts.append(f"{f.name}={value}")
    inner = ", ".join(parts + kids)
    name = type(node).__name__
    return f"{name}({inner})" if inner else name


def _clean(value: Any) -> Any:
    """Make a value JSON-safe: NaN and infinity become ``None``."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        return _clean(value.item())
    return value


def _num(value: Optional[float], places: int = 4) -> str:
    if value is None or not math.isfinite(value):
        return _NA
    return f"{value:.{places}f}"


def _trigger_text(trigger: Mapping[str, Any]) -> str:
    """Return ``diagnostic: name; key=value; ...`` for a move's trigger."""
    if not trigger:
        return "no diagnostic"
    out = [f"diagnostic: {trigger.get('diagnostic', 'unknown')}"]
    for key in sorted(k for k in trigger if k != "diagnostic"):
        out.append(f"{key}={_value_text(trigger[key])}")
    return "; ".join(out)


def _value_text(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{k}: {_value_text(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_value_text(v) for v in value) + "]"
    return str(value)


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


@dataclass(frozen=True)
class LeaderboardRow:
    """One final candidate on the leaderboard.

    Attributes:
        rank: 1 for the highest score.
        id: Candidate id in :attr:`SearchResult.candidates`.
        parent: Id of the candidate it was derived from, or ``None``.
        depth: Moves from a root.
        move: Kind of the move that made it (``""`` for a root or a refit).
        structure: :func:`node_label` of its node.
        families: Fields whose family differs from the first root's schema.
        score: Objective score per row, higher is better.
        se: Standard error across folds (``nan`` without two folds).
        ci_low: Lower end of the confidence interval (``nan`` if none).
        ci_high: Upper end of the confidence interval (``nan`` if none).
        num_params: Free parameters.
        within_1se: True if the score is within one standard error of the top.
        selected: True for the selected candidate.
    """

    rank: int
    id: int
    parent: Optional[int]
    depth: int
    move: str
    structure: str
    families: Dict[str, str]
    score: float
    se: float
    ci_low: float
    ci_high: float
    num_params: int
    within_1se: bool
    selected: bool

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-ready dict (NaN becomes ``None``)."""
        return dict(_clean({f.name: getattr(self, f.name) for f in fields(self)}))


@dataclass(frozen=True)
class LineageNode:  # pylint: disable=too-many-instance-attributes
    """One candidate in the lineage tree.

    Attributes:
        id: Candidate id.
        parent: Parent id, or ``None`` for a root.
        depth: Moves from a root.
        stage: ``"search"`` or ``"refit"``.
        move: Move kind, or ``None`` for a root or a refit.
        description: What the move changed (the search's own line).
        trigger: The diagnostic that proposed the move and its numbers.
        structure: :func:`node_label` of the node.
        families: Fields whose family differs from the first root's schema.
        status: ``"scored"`` or ``"unscorable"``.
        reason: Why it could not be scored.
        score: Objective score per row (``nan`` if unscorable).
        delta: Score minus the parent's score (``nan`` for a root, a refit or
            an unscorable candidate).
        selected: True for the selected candidate.
        on_selected_path: True on the chain from a root to the selected one.
        skipped: Moves proposed for this candidate but not built, as
            ``(kind, reason)``.
        children: Candidates derived from this one, by id.
    """

    id: int
    parent: Optional[int]
    depth: int
    stage: str
    move: Optional[str]
    description: str
    trigger: Dict[str, Any]
    structure: str
    families: Dict[str, str]
    status: str
    reason: str
    score: float
    delta: float
    selected: bool
    on_selected_path: bool
    skipped: Tuple[Tuple[str, str], ...]
    children: Tuple["LineageNode", ...]

    def to_dict(self) -> Dict[str, Any]:
        """Return a nested JSON-ready dict."""
        out = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in ("children", "skipped")
        }
        out["skipped"] = [list(s) for s in self.skipped]
        out["children"] = [c.to_dict() for c in self.children]
        return dict(_clean(out))


@dataclass(frozen=True)
class SearchReport:  # pylint: disable=too-many-instance-attributes
    """A report on one structure search. Build it with :meth:`from_result`.

    Attributes:
        seed: The search seed (enough to repeat the search).
        objective: The objective the candidates were scored by.
        ci_level: Coverage of the confidence intervals.
        n_rows: Rows in the table.
        n_search_rows: Rows the search ran on.
        subsampled: True if the search ran on a subsample (D11).
        fits: Candidates fitted.
        seconds: Wall-clock seconds of the search (JSON only).
        stopped_by: Why the search stopped.
        steering: The search arguments, with start nodes shown as labels.
        best_id: Id of the selected candidate.
        leaderboard: Final-stage scored candidates, best first.
        lineage: The root candidates of the lineage tree.
        path: Ids from a root to the selected candidate.
        rationale: Plain statements of why this candidate was selected.
        comparable: False if the leaderboard scores should not be ranked
            against each other (see ``warnings``).
        warnings: What the reader must know before trusting the ranking.
    """

    seed: int
    objective: str
    ci_level: float
    n_rows: int
    n_search_rows: int
    subsampled: bool
    fits: int
    seconds: float
    stopped_by: str
    steering: Dict[str, Any]
    best_id: int
    leaderboard: Tuple[LeaderboardRow, ...]
    lineage: Tuple[LineageNode, ...]
    path: Tuple[int, ...]
    rationale: Tuple[str, ...]
    comparable: bool
    warnings: Tuple[str, ...]

    @classmethod
    def from_result(
        cls, result: SearchResult, ci_level: float = 0.95
    ) -> "SearchReport":
        """Build the report for a search result.

        Args:
            result: The result of :func:`~dmx.search.beam.structure_search`.
            ci_level: Coverage of the confidence interval, in ``(0, 1)``.

        Returns:
            The report.

        Raises:
            ValueError: If ``ci_level`` is not in ``(0, 1)``.
        """
        if not 0.0 < ci_level < 1.0:
            raise ValueError(f"ci_level must be in (0, 1), got {ci_level}.")
        base = result.candidates[0].schema
        objective = result.steering.objective
        rows = _leaderboard(result, base, ci_level)
        path = tuple(c.id for c in result.lineage())
        warnings, comparable = _warnings(result, rows)
        return cls(
            seed=result.seed,
            objective=objective,
            ci_level=ci_level,
            n_rows=result.n_rows,
            n_search_rows=result.n_search_rows,
            subsampled=result.subsampled,
            fits=result.fits,
            seconds=result.seconds,
            stopped_by=result.stopped_by,
            steering=_steering(result),
            best_id=result.best_id,
            leaderboard=rows,
            lineage=_lineage(result, base, set(path)),
            path=path,
            rationale=_rationale(result, rows, base),
            comparable=comparable,
            warnings=warnings,
        )

    def to_frame(self) -> pd.DataFrame:
        """Return the leaderboard as a DataFrame, best first."""
        columns = [f.name for f in fields(LeaderboardRow)]
        data = [{c: getattr(r, c) for c in columns} for r in self.leaderboard]
        return pd.DataFrame(data, columns=columns)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-ready dict (NaN becomes ``None``).

        Returns:
            A dict with ``version`` (:data:`REPORT_VERSION`) and every
            attribute of the report.
        """
        cleaned: Dict[str, Any] = _clean(
            {
                "version": REPORT_VERSION,
                "seed": self.seed,
                "objective": self.objective,
                "ci_level": self.ci_level,
                "n_rows": self.n_rows,
                "n_search_rows": self.n_search_rows,
                "subsampled": self.subsampled,
                "fits": self.fits,
                "seconds": self.seconds,
                "stopped_by": self.stopped_by,
                "steering": self.steering,
                "best_id": self.best_id,
                "comparable": self.comparable,
                "warnings": list(self.warnings),
                "rationale": list(self.rationale),
                "path": list(self.path),
                "leaderboard": [r.to_dict() for r in self.leaderboard],
                "lineage": [n.to_dict() for n in self.lineage],
            }
        )
        return cleaned

    def to_json(self, indent: Optional[int] = 2) -> str:
        """Return :meth:`to_dict` as JSON text.

        Args:
            indent: JSON indent, or ``None`` for one line.

        Returns:
            Valid JSON (no ``NaN``).
        """
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def to_markdown(self, max_rows: int = 15) -> str:
        """Return the report as Markdown.

        The text has no wall-clock time, so the same search gives the same text.

        Args:
            max_rows: Leaderboard rows to show; the rest are in the JSON.

        Returns:
            Markdown text ending in a newline.
        """
        out: List[str] = ["# Structure search report", ""]
        out.append(self._summary_line())
        if self.warnings:
            out += ["", "## Warnings", ""]
            if not self.comparable:
                out.append(
                    "**Not comparable:** the scores below should not be ranked "
                    "against each other."
                )
            out += [f"- {w}" for w in self.warnings]
        out += ["", "## Why this model", ""]
        out += [f"- {line}" for line in self.rationale]
        out += ["", "## Leaderboard", ""]
        out += self._leaderboard_lines(max_rows)
        out += ["", "## Lineage", ""]
        out += [
            "Each line is a candidate: the move that made it, the diagnostic that "
            "proposed the move, and the score change against its parent.",
            "",
        ]
        for root in self.lineage:
            out += _lineage_lines(root, 0)
        return "\n".join(out) + "\n"

    def _summary_line(self) -> str:
        scale = (
            f"{self.n_rows} rows (searched on a subsample of {self.n_search_rows})"
            if self.subsampled
            else f"{self.n_rows} rows"
        )
        folds = self.steering.get("k_folds")
        obj = (
            f"{self.objective} ({folds} folds)"
            if self.objective == "heldout_ll"
            else self.objective
        )
        return (
            f"Seed {self.seed}. {scale}. {self.fits} candidates fitted, stopped by "
            f"`{self.stopped_by}`. Objective: {obj}, higher is better."
        )

    def _leaderboard_lines(self, max_rows: int) -> List[str]:
        pct = f"{round(100 * self.ci_level)}% CI"
        out = [
            f"| rank | id | structure | move | score | se | {pct} | params | note |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in self.leaderboard[:max_rows]:
            ci = (
                f"[{_num(r.ci_low)}, {_num(r.ci_high)}]"
                if math.isfinite(r.ci_low)
                else _NA
            )
            notes = []
            if r.selected:
                notes.append("selected")
            if r.within_1se and not r.selected:
                notes.append("within 1 se of top")
            if r.families:
                notes.append(
                    "families: " + ", ".join(f"{k}={v}" for k, v in r.families.items())
                )
            out.append(
                f"| {r.rank} | {r.id} | `{r.structure}` | {r.move or 'root'} | "
                f"{_num(r.score)} | {_num(r.se)} | {ci} | {r.num_params} | "
                f"{'; '.join(notes)} |"
            )
        if len(self.leaderboard) > max_rows:
            out += ["", f"{len(self.leaderboard) - max_rows} more in the JSON."]
        return out


def _swapped(schema: Schema, node: Node, base: Schema) -> Dict[str, str]:
    """Return fields of the node whose family differs from the base schema."""
    try:
        names = node_fields(schema, node)
    except StructureError:  # pragma: no cover - nodes are validated before use
        return {}
    return {
        n: effective_family(schema[n])
        for n in sorted(set(names))
        if effective_family(schema[n]) != effective_family(base[n])
    }


def _ci(cand: Candidate, level: float, objective: str) -> Tuple[float, float]:
    if objective != "heldout_ll" or not math.isfinite(cand.se):
        return math.nan, math.nan
    half = float(sps.t.ppf(0.5 + level / 2.0, len(cand.fold_lls) - 1)) * cand.se
    return cand.score - half, cand.score + half


def _leaderboard(
    result: SearchResult, base: Schema, level: float
) -> Tuple[LeaderboardRow, ...]:
    stage = "refit" if result.subsampled else "search"
    cands = sorted(
        (c for c in result.candidates if c.stage == stage and c.status == "scored"),
        key=lambda c: (-c.score, c.id),
    )
    objective = result.steering.objective
    top = cands[0]
    floor = top.score - top.se if math.isfinite(top.se) else math.inf
    rows = []
    for rank, c in enumerate(cands, start=1):
        low, high = _ci(c, level, objective)
        rows.append(
            LeaderboardRow(
                rank=rank,
                id=c.id,
                parent=c.parent,
                depth=c.depth,
                move=c.move.kind if c.move else "",
                structure=node_label(c.node),
                families=_swapped(c.schema, c.node, base),
                score=c.score,
                se=c.se,
                ci_low=low,
                ci_high=high,
                num_params=c.num_params,
                within_1se=objective == "heldout_ll" and c.score >= floor,
                selected=c.id == result.best_id,
            )
        )
    return tuple(rows)


def _warnings(
    result: SearchResult, rows: Sequence[LeaderboardRow]
) -> Tuple[Tuple[str, ...], bool]:
    out: List[str] = []
    comparable = True
    stage = "refit" if result.subsampled else "search"
    final = {c.id: c for c in result.candidates if c.stage == stage}
    modeled = {
        frozenset(node_fields(final[r.id].schema, final[r.id].node)) for r in rows
    }
    if len(modeled) > 1:
        comparable = False
        out.append(
            "The leaderboard candidates model different sets of fields, so their "
            "log-likelihoods are over different observations."
        )
    sizes = {sum(final[r.id].fold_sizes) for r in rows}
    if len(sizes) > 1:
        comparable = False
        out.append("The leaderboard candidates were scored on different row counts.")
    if result.subsampled:
        out.append(
            f"The search ran on a subsample of {result.n_search_rows} of "
            f"{result.n_rows} rows. The leaderboard lists the refits on all rows; "
            "search-stage scores in the lineage come from the subsample and are "
            "not comparable with them."
        )
    for c in result.candidates:
        if c.status != "scored":
            out.append(
                f"Candidate {c.id} ({node_label(c.node)}) could not be scored and "
                f"is not on the leaderboard: {_one_line(c.reason)}"
            )
    if result.stopped_by in ("max_fits", "time", "max_depth"):
        out.append(
            f"The search stopped by `{result.stopped_by}` before it converged, so "
            "a better structure may exist."
        )
    return tuple(out), comparable


def _steering(result: SearchResult) -> Dict[str, Any]:
    data = result.steering.to_dict()
    data["start_nodes"] = [node_label(n) for n in result.steering.start_nodes]
    return data


def _lineage(
    result: SearchResult, base: Schema, on_path: set
) -> Tuple[LineageNode, ...]:
    children: Dict[Optional[int], List[Candidate]] = {}
    for c in result.candidates:
        children.setdefault(c.parent, []).append(c)
    skipped: Dict[int, List[Tuple[str, str]]] = {}
    for parent, kind, reason in result.skipped:
        skipped.setdefault(parent, []).append((kind, _one_line(reason)))

    def build(c: Candidate) -> LineageNode:
        parent = None if c.parent is None else result.candidates[c.parent]
        delta = math.nan
        if parent is not None and c.stage == "search" and c.status == "scored":
            delta = c.score - parent.score
        move = c.move
        return LineageNode(
            id=c.id,
            parent=c.parent,
            depth=c.depth,
            stage=c.stage,
            move=move.kind if move else None,
            description=_one_line(
                move.description
                if move
                else ("refit on all rows" if c.stage == "refit" else "root")
            ),
            trigger=dict(move.trigger) if move else {},
            structure=node_label(c.node),
            families=_swapped(c.schema, c.node, base),
            status=c.status,
            reason=_one_line(c.reason),
            score=c.score,
            delta=delta,
            selected=c.id == result.best_id,
            on_selected_path=c.id in on_path,
            skipped=tuple(skipped.get(c.id, ())),
            children=tuple(build(k) for k in children.get(c.id, ())),
        )

    return tuple(build(c) for c in children.get(None, ()))


def _lineage_lines(node: LineageNode, indent: int) -> List[str]:
    pad = "  " * indent
    head = f"{pad}- **#{node.id}** `{node.structure}`"
    if node.stage == "refit":
        head += " (refit on all rows)"
    elif node.move is None:
        head += " (root)"
    if node.status == "scored":
        head += f", score {_num(node.score)}"
        if math.isfinite(node.delta):
            head += f" ({node.delta:+.4f} vs parent)"
    else:
        head += f", not scored ({node.reason})"
    if node.selected:
        head += " **<- selected**"
    elif node.on_selected_path:
        head += " (on the selected path)"
    out = [head]
    if node.move is not None:
        out.append(f"{pad}  - move `{node.move}`: {node.description}")
        out.append(f"{pad}  - trigger: {_trigger_text(node.trigger)}")
    for kind, reason in node.skipped:
        out.append(f"{pad}  - skipped move `{kind}`: {reason}")
    for child in node.children:
        out += _lineage_lines(child, indent + 1)
    return out


def _rationale(
    result: SearchResult, rows: Sequence[LeaderboardRow], base: Schema
) -> Tuple[str, ...]:
    best = result.best
    top = rows[0]
    objective = result.steering.objective
    out = [
        f"Selected candidate {best.id}, `{node_label(best.node)}`: score "
        f"{_num(best.score)}, {best.num_params} parameters."
    ]
    if top.id == best.id:
        out.append("It has the highest score on the leaderboard.")
    elif objective == "heldout_ll":
        out.append(
            f"Candidate {top.id}, `{top.structure}`, has the highest score "
            f"({_num(top.score)}, {top.num_params} parameters). Candidate {best.id} "
            f"is within one standard error ({_num(top.se)}) of it and has fewer "
            "parameters, so the one-standard-error rule selected it."
        )
    else:
        out.append(
            f"Candidate {top.id} has the highest score ({_num(top.score)}); "
            f"candidate {best.id} was selected instead."
        )
    chain = result.lineage()
    for step, cand in enumerate(chain):
        if cand.move is None:
            if cand.stage == "refit":
                out.append(f"Step {step}: refit on all rows.")
            else:
                out.append(
                    f"Step {step}: started from `{node_label(cand.node)}` "
                    f"(score {_num(cand.score)})."
                )
            continue
        prev = chain[step - 1]
        gain = (
            f", {cand.score - prev.score:+.4f} vs parent"
            if cand.stage == "search"
            else ""
        )
        out.append(
            f"Step {step}: `{cand.move.kind}`, {_one_line(cand.move.description)} "
            f"({_trigger_text(cand.move.trigger)}); score {_num(cand.score)}{gain}."
        )
    swapped = _swapped(best.schema, best.node, base)
    if swapped:
        out.append(
            "Families changed from the starting schema: "
            + ", ".join(f"{k}={v}" for k, v in swapped.items())
            + "."
        )
    return tuple(out)
