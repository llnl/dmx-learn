"""Search tools for diagnosing a model and searching its structure (#236, D30).

The tools are ``run_structure_search``, ``diagnose_model``, ``propose_moves`` and
``residual_dependence``. They wrap :mod:`dmx.search` and decide nothing (D2,
GP-08): the LLM picks the arguments and explains the result, and code runs the
search and the diagnostics. Every tool takes a ``seed``, draws one when it is
omitted, and reports the seed it used (GP-04).

``run_structure_search`` registers three things in the session: the
:class:`~dmx.search.report.SearchReport` (the tool does the registering, so
``dmx.search`` never imports ``dmx.agent``, D29), the winning schema (a family
swap changes it) and the winning model. The model's ``fit_config`` holds the
winning structure node, which is how the other three tools find the structure of
a model. For a model from ``fit_model`` the structure is ``composite`` or
``mixture`` and maps to ``Composite()`` or ``Mixture(Composite(), k)``.

Results hold numbers, ids and field names, never model text or data values,
and pass through the privacy filter like every other tool. The residual
dependence plot labels fields with the ``label`` function the registry passes in.
"""

from __future__ import annotations

import dataclasses
import io
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from dmx.agent.data_tools import guard
from dmx.agent.fit_tools import _score
from dmx.agent.registry import ImageContent, Tool, ToolError, ToolRegistry, ToolResult
from dmx.agent.store import ModelEntry, SessionStore
from dmx.search import (
    MOVE_KINDS,
    OBJECTIVES,
    Composite,
    Mixture,
    Node,
    SearchReport,
    SearchSteering,
    composite_of,
    derive_seed,
    diagnose_components,
    diagnose_fields,
    node_label,
    node_records,
    propose_moves,
    residual_dependence,
    structure_search,
)
from dmx.tabular import Schema, Table
from dmx.utils.optional import require_optional
from dmx.utils.seeding import resolve_seed

__all__ = ["model_records", "register_search_tools"]

SEARCH_TOOL = "run_structure_search"
MAX_PAIRS = 20
"""Most field pairs a ``residual_dependence`` result lists besides the flagged ones."""

Label = Callable[[str], str]
# Held-out detail that the report and the diagnostics keep per fold.
_FOLD_KEYS = ("fold_lls", "fold_sizes")


# ------------------------------------------------------------------ helpers
def _plain(obj: Any, drop: Sequence[str] = ()) -> Any:
    """Turn dataclasses, tuples and numpy values into JSON-ready data.

    NaN and infinity become ``None``. Keys in ``drop`` are left out.
    """
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: _plain(getattr(obj, f.name), drop)
            for f in dataclasses.fields(obj)
            if f.name not in drop
        }
    if isinstance(obj, Mapping):
        return {str(k): _plain(v, drop) for k, v in obj.items() if k not in drop}
    if isinstance(obj, (list, tuple)):
        return [_plain(v, drop) for v in obj]
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist(), drop)
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _config(entry: ModelEntry) -> Mapping[str, Any]:
    return entry.fit_config or {}


def _is_search_model(entry: ModelEntry) -> bool:
    return _config(entry).get("tool") == SEARCH_TOOL


def _node_for(entry: ModelEntry) -> Node:
    """Return the structure node of a registered model.

    Raises:
        ToolError: If the model is not one the diagnostics can read.
    """
    config = _config(entry)
    if _is_search_model(entry):
        return Node.from_dict(config["node"])
    structure = config.get("structure")
    if structure == "composite":
        return Composite()
    if structure == "mixture" and config.get("k"):
        return Mixture(child=Composite(), k=int(config["k"]))
    raise ToolError(
        f"Model {entry.id!r} (structure {entry.structure!r}) has no structure the "
        "diagnostics can read. Use a model from fit_model with structure "
        "'composite' or 'mixture', or from run_structure_search. Other nodes "
        "(blocks, keyed, trees) and DPMs are not diagnosed yet (#359, #362, #365)."
    )


def model_records(table: Table, schema: Schema, entry: ModelEntry) -> List[Any]:
    """Return the records a registered model was fitted to.

    A model from ``run_structure_search`` was fitted to the records of its
    structure node (which can regroup fields); every other model to the schema's
    records.

    Args:
        table: The model's dataset.
        schema: The model's schema.
        entry: The model's registry entry.

    Returns:
        One record per row.
    """
    if _is_search_model(entry):
        return node_records(table, schema, _node_for(entry))
    return list(table.to_records(schema))


def _max_k(node: Node) -> int:
    """Return the largest number of components of any mixture in ``node``."""
    own = [node.k] if isinstance(node, Mixture) else []
    return max(own + [_max_k(child) for child in node.children()], default=1)


def _steering(args: Mapping[str, Any]) -> SearchSteering:
    """Build the steering from the tool arguments; unset ones keep the defaults."""
    base = SearchSteering()
    kwargs: Dict[str, Any] = {
        key: args[key]
        for key in (
            "forbid",
            "fixed_families",
            "objective",
            "beam_width",
            "max_depth",
            "max_fits",
            "time_budget",
            "k_folds",
            "max_its",
        )
        if args.get(key) is not None
    }
    if "k_min" in args or "k_max" in args:
        kwargs["k_range"] = (
            int(args.get("k_min", base.k_range[0])),
            int(args.get("k_max", base.k_range[1])),
        )
    return SearchSteering(**kwargs)


def _figure() -> Any:
    """Return a new matplotlib ``Figure`` (no pyplot, so no global backend)."""
    module = require_optional(
        "matplotlib.figure", "viz", "The search tools", package="matplotlib"
    )
    return module.Figure(figsize=(6.0, 5.0), dpi=100, layout="constrained")


def _heatmap(dep: Any, show: Label) -> Any:
    """Draw the gap matrix of a ``ResidualDependence`` with labelled axes."""
    names = [show(f) for f in dep.fields]
    gap = dep.gap
    d = len(names)
    fig = _figure()
    ax = fig.subplots()
    top = max(float(gap.max()), float(dep.floor.max()), 1e-9)
    image = ax.imshow(gap, cmap="viridis", vmin=min(0.0, float(gap.min())), vmax=top)
    ax.set_xticks(range(d), labels=names, rotation=45, ha="right")
    ax.set_yticks(range(d), labels=names)
    for p in dep.flagged:
        i, j = dep.fields.index(p.field_a), dep.fields.index(p.field_b)
        for r, c in ((i, j), (j, i)):
            ax.text(c, r, "*", ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax, label="gap (nats)")
    ax.set_title("Residual dependence (empirical - model MI); * = flagged")
    return fig


# ------------------------------------------------------------------- tools
def register_search_tools(
    registry: ToolRegistry,
    store: SessionStore,
    label: Optional[Label] = None,
) -> ToolRegistry:
    """Register the four search tools.

    Args:
        registry: Registry to add the tools to.
        store: Session holding the datasets, schemas, models and reports.
        label: Maps a column name to the text a plot may show, normally
            ``PrivacyFilter.label``. Defaults to the name itself.

    Returns:
        The same registry.
    """
    show: Label = label or (lambda name: name)

    def target(args: Mapping[str, Any]) -> Tuple[ModelEntry, Any, Table, Schema, Node]:
        entry = store.model_entry(str(args["model_id"]))
        if entry.dataset_id is None or entry.schema_id is None:
            raise ToolError(f"Model {entry.id!r} has no dataset and schema.")
        schema = store.load_schema(entry.schema_id)
        table = store.load_dataset(entry.dataset_id)
        return entry, store.load_model(entry.id), table, schema, _node_for(entry)

    def run_search(args: Mapping[str, Any]) -> ToolResult:
        dataset_id, schema_id = str(args["dataset_id"]), str(args["schema_id"])
        schema = store.load_schema(schema_id)
        table = store.load_dataset(dataset_id)
        steering = _steering(args)
        result = structure_search(
            table,
            schema,
            seed=args.get("seed"),
            steering=steering,
        )
        report = SearchReport.from_result(result, float(args.get("ci_level", 0.95)))
        report_id = store.add_report(report, dataset_id=dataset_id, schema_id=schema_id)
        best = result.best
        best_schema_id = store.add_schema(best.schema)
        records = node_records(table, best.schema, best.node)
        scores = _score(best.model, records, None)
        scores.update(
            {
                "k": _max_k(best.node),
                "search_objective": steering.objective,
                "search_k_folds": steering.k_folds,
                "val_fraction": 0.0,
                "split_seed": None,
            }
        )
        if math.isfinite(best.score):
            scores["search_score"] = best.score
            if steering.objective == "heldout_ll":
                scores["heldout_ll_per_obs"] = best.score
        if math.isfinite(best.se):
            scores["search_se"] = best.se
        entry = store.add_model(
            best.model,
            seed=best.seed,
            scores=scores,
            schema_id=best_schema_id,
            dataset_id=dataset_id,
            parent_id=args.get("parent_id"),
            structure=node_label(best.node),
            notes=args.get("notes"),
            fit_config={
                "tool": SEARCH_TOOL,
                "seed": result.seed,
                "node": best.node.to_dict(),
                "stage": best.stage,
                "report_id": report_id,
                "start_schema_id": schema_id,
                "steering": steering.to_dict(),
            },
        )
        max_rows = int(args.get("max_rows", 15))
        return ToolResult(
            data={
                "report_id": report_id,
                "model_id": entry.id,
                "schema_id": best_schema_id,
                "seed": result.seed,
                "best_id": result.best_id,
                "structure": entry.structure,
                "fits": result.fits,
                "stopped_by": result.stopped_by,
                "comparable": report.comparable,
                "warnings": list(report.warnings),
                "scores": entry.scores,
                "report": report.to_dict(),
                "markdown": report.to_markdown(max_rows),
            }
        )

    def diagnose(args: Mapping[str, Any]) -> ToolResult:
        entry, model, table, schema, node = target(args)
        composite_of(node, "Diagnostics")
        used = resolve_seed(args.get("seed"))
        fields_d = diagnose_fields(
            table,
            schema,
            node,
            k_folds=int(args.get("k_folds", 5)),
            seed=derive_seed(used, "fields"),
        )
        data: Dict[str, Any] = {
            "model_id": entry.id,
            "structure": entry.structure,
            "seed": used,
            "fields": _plain(fields_d, _FOLD_KEYS),
            "suggestions": [d.field for d in fields_d.suggestions],
            "components": None,
        }
        if isinstance(node, Mixture):
            health = diagnose_components(
                table,
                schema,
                node,
                group_field=args.get("group_field"),
                model=model,
                n_samples=int(args.get("n_samples", 200)),
                seed=derive_seed(used, "components"),
            )
            data["components"] = {
                **_plain(health),
                "empty": list(health.empty),
                "duplicates": _plain(health.duplicates),
                "irrelevant": list(health.irrelevant),
                "flagged": health.flagged,
            }
        return ToolResult(data=data)

    def moves(args: Mapping[str, Any]) -> ToolResult:
        entry, model, table, schema, node = target(args)
        used = resolve_seed(args.get("seed"))
        steering = _steering(args)
        proposal = propose_moves(
            table, schema, node, seed=used, steering=steering, model=model
        )
        return ToolResult(
            data={
                "model_id": entry.id,
                "structure": entry.structure,
                "seed": used,
                "applied": False,
                "moves": [
                    {
                        "kind": m.kind,
                        "description": m.description,
                        "structure": node_label(m.node),
                        "trigger": _plain(m.trigger),
                    }
                    for m in proposal.moves
                ],
                "skipped": [_plain(s) for s in proposal.skipped],
            }
        )

    def residual(args: Mapping[str, Any]) -> ToolResult:
        entry, model, table, schema, node = target(args)
        used = resolve_seed(args.get("seed"))
        kwargs: Dict[str, Any] = {}
        for key in ("reps", "min_gap"):
            if args.get(key) is not None:
                kwargs[key] = args[key]
        dep = residual_dependence(
            table, schema, node, model=model, seed=derive_seed(used, "mi"), **kwargs
        )
        pairs = dep.pairs
        shown = [p for p in pairs if p.flagged] + [p for p in pairs if not p.flagged][
            :MAX_PAIRS
        ]
        images: List[ImageContent] = []
        path: Optional[str] = None
        warnings: List[str] = []
        try:
            png = _png(_heatmap(dep, show))
            plot = store.plot_path(f"residual_dependence_{entry.id}.png")
            plot.write_bytes(png)
            path = str(plot)
            images.append(ImageContent(data=png, path=path))
        except ImportError as exc:
            warnings.append(f"No plot: {exc}")
        return ToolResult(
            data={
                "model_id": entry.id,
                "structure": entry.structure,
                "seed": used,
                "fields": list(dep.fields),
                "n_flagged": len(dep.flagged),
                "pairs": _plain(shown),
                "reduction": dict(dep.reduction),
                "reps": dep.reps,
                "noise_z": dep.noise_z,
                "min_gap": dep.min_gap,
                "plot_path": path,
                "warnings": warnings,
            },
            images=images,
        )

    _register(registry, run_search, diagnose, moves, residual)
    return registry


def _png(fig: Any) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    return buffer.getvalue()


def _register(
    registry: ToolRegistry,
    run_search: Callable[[Mapping[str, Any]], ToolResult],
    diagnose: Callable[[Mapping[str, Any]], ToolResult],
    moves: Callable[[Mapping[str, Any]], ToolResult],
    residual: Callable[[Mapping[str, Any]], ToolResult],
) -> None:
    """Register the tool definitions (schemas and descriptions)."""
    str_t: Dict[str, Any] = {"type": "string"}
    int_t: Dict[str, Any] = {"type": "integer", "minimum": 1}
    seed_t: Dict[str, Any] = {
        "type": "integer",
        "minimum": 0,
        "description": "Seed; a fresh one is drawn and reported when omitted.",
    }
    steering: Dict[str, Any] = {
        "forbid": {
            "type": "array",
            "items": {"type": "string", "enum": list(MOVE_KINDS)},
            "uniqueItems": True,
            "description": "Move kinds the search must not use.",
        },
        "fixed_families": {
            "type": "object",
            "additionalProperties": str_t,
            "description": "Field name to family: set at every root, never swapped.",
        },
        "k_min": {"type": "integer", "minimum": 2},
        "k_max": {"type": "integer", "minimum": 2},
    }
    budget: Dict[str, Any] = {
        "objective": {"type": "string", "enum": list(OBJECTIVES)},
        "beam_width": int_t,
        "max_depth": {"type": "integer", "minimum": 0},
        "max_fits": int_t,
        "time_budget": {
            "type": "number",
            "exclusiveMinimum": 0,
            "description": "Seconds. A time cut can differ between runs; max_fits "
            "cannot.",
        },
        "k_folds": {"type": "integer", "minimum": 2},
        "max_its": int_t,
    }
    model_id: Dict[str, Any] = {"model_id": str_t}
    registry.register(
        Tool(
            "run_structure_search",
            "Search for a model structure with a deterministic beam search: it "
            "fits the independence model and some mixtures, asks the diagnostics "
            "what is wrong, applies the moves (family swap, change K, tree edge, "
            "split blocks, keyed sharing, drop field) and keeps the best by "
            "cross-validated held-out log-likelihood. Registers the report, the "
            "winning schema and the winning model, and returns the report: a "
            "leaderboard with confidence intervals, the lineage of moves with the "
            "diagnostic that proposed each, and why this model was selected. "
            "Steer it with forbid, fixed_families, k_min, k_max and the budgets.",
            {
                "type": "object",
                "properties": {
                    "dataset_id": str_t,
                    "schema_id": str_t,
                    **steering,
                    **budget,
                    "ci_level": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "exclusiveMaximum": 1,
                    },
                    "max_rows": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Leaderboard rows in the Markdown text.",
                    },
                    "seed": seed_t,
                    "parent_id": str_t,
                    "notes": str_t,
                },
                "required": ["dataset_id", "schema_id"],
                "additionalProperties": False,
            },
            guard(run_search),
        )
    )
    registry.register(
        Tool(
            "diagnose_model",
            "Say what is wrong with a registered model: per-field held-out "
            "log-likelihood against other families (family-swap suggestions with "
            "evidence), and for a mixture its near-empty and near-duplicate "
            "components, posterior entropy, irrelevant fields and, with "
            "group_field, group-weight divergence. Works on composite and "
            "mixture models from fit_model and on run_structure_search models "
            "whose structure is one of those. Reading a field: current_ll and "
            "best_ll come from fitting that field alone, while model_ll is the "
            "field inside the fitted structure. In a mixture a suggestion "
            "built on the alone fits is a hint, not a finding: compare it with "
            "model_ll, and let the search score (whole model) decide.",
            {
                "type": "object",
                "properties": {
                    **model_id,
                    "k_folds": {"type": "integer", "minimum": 2},
                    "n_samples": {"type": "integer", "minimum": 2},
                    "group_field": str_t,
                    "seed": seed_t,
                },
                "required": ["model_id"],
                "additionalProperties": False,
            },
            guard(diagnose),
        )
    )
    registry.register(
        Tool(
            "propose_moves",
            "List the structure moves the diagnostics propose for a registered "
            "model, each with the diagnostic and numbers that triggered it, and "
            "the moves that were dropped with the reason. Nothing is applied or "
            "fitted: use run_structure_search to act on them.",
            {
                "type": "object",
                "properties": {
                    **model_id,
                    **steering,
                    "max_its": int_t,
                    "seed": seed_t,
                },
                "required": ["model_id"],
                "additionalProperties": False,
            },
            guard(moves),
        )
    )
    registry.register(
        Tool(
            "residual_dependence",
            "Find dependence between fields that a registered model misses: "
            "pairwise mutual information in the data against what the model "
            "implies (sampled), with a noise floor. Returns the flagged pairs and "
            "the largest others, and a heatmap PNG of the gap. Continuous fields "
            "are binned; set, sequence and text fields are reduced to their size.",
            {
                "type": "object",
                "properties": {
                    **model_id,
                    "reps": {"type": "integer", "minimum": 2},
                    "min_gap": {"type": "number", "minimum": 0},
                    "seed": seed_t,
                },
                "required": ["model_id"],
                "additionalProperties": False,
            },
            guard(residual),
        )
    )
