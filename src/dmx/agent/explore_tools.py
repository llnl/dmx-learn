"""Exploration tools: ``embed``, ``cluster_summary``, ``search_depth`` (#224).

Each tool works on a model registered in the session and never refits it: the
embeddings reuse the model's posteriors (:func:`dmx.utils.humap.humap`,
:func:`dmx.utils.htsne.htsne` with ``mix_model=``), and the summaries read its
weights and posteriors. Each returns tidy columnar data, a PNG image, and the
path the PNG was saved to under the session's ``plots/`` directory (D6).

Plots show component numbers, ranks, and weights only. The few labels that
could carry a column name go through the ``label`` function the registry
passes in (:meth:`dmx.agent.privacy_filter.PrivacyFilter.label`), because an
image cannot be filtered after it is drawn.

Matplotlib comes from the ``viz`` extra and is imported when a tool runs.
"""

from __future__ import annotations

import io
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, cast

import numpy as np
from numpy.random import RandomState

from dmx.agent.data_tools import guard
from dmx.agent.fit_tools import _Progress
from dmx.agent.registry import ImageContent, Tool, ToolError, ToolRegistry, ToolResult
from dmx.agent.search_tools import model_records
from dmx.agent.store import ModelEntry, SessionStore
from dmx.bstats import MixtureDistribution as BstatsMixtureDistribution
from dmx.bstats.dpm import DirichletProcessMixtureDistribution
from dmx.bstats.pdist import ProbabilityDistribution as BayesianDistribution
from dmx.stats.mixture import MixtureDistribution as StatsMixtureDistribution
from dmx.tabular import Schema, modeled_fields
from dmx.utils.automatic import MixtureModel, encode_mixture_data
from dmx.utils.htsne import htsne
from dmx.utils.humap import Representation, humap
from dmx.utils.metrics import ranking_depth
from dmx.utils.optional import require_optional
from dmx.utils.seeding import resolve_seed

DEFAULT_MAX_POINTS = 1000
MAX_SCORED_PAIRS = 250_000
MIN_EMBED_ROWS = 10
DPM_MIN_COUNT = 0.5  # same default as get_dpm_mixture's mix_threshold_count
DIRECTIONS = ("forward", "reverse", "both")
METHODS = ("humap", "htsne")
REPRESENTATIONS = ("posterior", "fisher")
DEFAULT_REPRESENTATION = {"humap": "fisher", "htsne": "posterior"}

Label = Callable[[str], str]


# ------------------------------------------------------------------ helpers
def _figure() -> Any:
    """Return a new matplotlib ``Figure`` (no pyplot, so no global backend)."""
    module = require_optional(
        "matplotlib.figure", "viz", "The exploration tools", package="matplotlib"
    )
    return module.Figure(figsize=(6.0, 4.5), dpi=100, layout="constrained")


def _png(fig: Any) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    return buffer.getvalue()


def _image(store: SessionStore, filename: str, fig: Any) -> Tuple[ImageContent, str]:
    data = _png(fig)
    path = store.plot_path(filename)
    path.write_bytes(data)
    return ImageContent(data=data, path=str(path)), str(path)


def _load(
    store: SessionStore, model_id: str
) -> Tuple[ModelEntry, Any, List[Any], Schema]:
    """Load a registered model with the records it was fitted on."""
    entry = store.model_entry(model_id)
    if entry.dataset_id is None or entry.schema_id is None:
        raise ToolError(
            f"Model {model_id!r} has no dataset and schema, so there are no "
            "records to explore."
        )
    schema = store.load_schema(entry.schema_id)
    records = model_records(store.load_dataset(entry.dataset_id), schema, entry)
    return entry, store.load_model(model_id), records, schema


def _mixture(
    model: Any, n_rows: int, entry: ModelEntry
) -> Tuple[MixtureModel, np.ndarray]:
    """Return the model as a mixture the exploration code accepts.

    A Dirichlet-process mixture keeps all its truncated components, so it is
    pruned to the components with weight at least ``0.5 / n_rows``, as
    :func:`dmx.utils.automatic.get_dpm_mixture` does. The fitted components are
    reused, nothing is refitted.

    Returns:
        The mixture and, for each of its components, the index it had in the
        registered model.
    """
    if isinstance(model, DirichletProcessMixtureDistribution):
        keep = np.flatnonzero(model.w >= DPM_MIN_COUNT / n_rows)
        if len(keep) == 0:
            raise ToolError(f"Model {entry.id!r} has no component with enough weight.")
        mix = BstatsMixtureDistribution(
            [model.components[i] for i in keep], model.w[keep]
        )
        return mix, keep
    if isinstance(model, (StatsMixtureDistribution, BstatsMixtureDistribution)):
        return model, np.arange(len(model.w))
    raise ToolError(
        f"Model {entry.id!r} (structure {entry.structure!r}) is not a mixture; "
        "fit a 'mixture' or 'dpm' model, or run auto_model."
    )


def _sample_rows(n: int, limit: int, seed: int) -> np.ndarray:
    """Return up to ``limit`` row indices, sorted, chosen with ``seed``."""
    if n <= limit:
        return np.arange(n)
    return np.sort(RandomState(seed).choice(n, size=limit, replace=False))


def _floats(values: Any) -> List[Any]:
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(values)]


# --------------------------------------------------------------------- tools
def register_explore_tools(
    registry: ToolRegistry,
    store: SessionStore,
    label: Optional[Label] = None,
) -> ToolRegistry:
    """Register ``embed``, ``cluster_summary`` and ``search_depth``.

    Args:
        registry: Registry to add the tools to.
        store: Session holding the models, datasets, and plots directory.
        label: Maps a column name to the text a plot may show, normally
            ``PrivacyFilter.label``. Defaults to the name itself.

    Returns:
        The same registry.
    """
    show: Label = label or (lambda name: name)

    def embed(args: Mapping[str, Any]) -> ToolResult:
        entry, model, records, _ = _load(store, str(args["model_id"]))
        mix, _ = _mixture(model, len(records), entry)
        seed = resolve_seed(args.get("seed"))
        method = str(args.get("method", "humap"))
        explicit = args.get("representation")
        # humap defaults to Fisher features; htsne has only posterior features
        representation = str(
            explicit if explicit is not None else DEFAULT_REPRESENTATION[method]
        )
        fallback: Optional[str] = None
        rows = _sample_rows(
            len(records), int(args.get("max_points", DEFAULT_MAX_POINTS)), seed
        )
        if len(rows) < MIN_EMBED_ROWS:
            raise ToolError(f"Embedding needs at least {MIN_EMBED_ROWS} rows.")
        data = [records[i] for i in rows]
        progress = _Progress()
        if method == "htsne":
            if representation != "posterior":
                raise ToolError("htsne supports only the posterior representation.")
            coords = htsne(
                data,
                max_components=max(2, mix.num_components),
                mix_model=mix,
                max_its=int(args.get("max_its", 300)),
                seed=seed,
                verbose=False,
                progress_callback=progress,
            )
        else:

            def run_humap(kind: str, tracker: "_Progress") -> Any:
                return humap(
                    data,
                    max_components=max(2, mix.num_components),
                    mix_model=mix,
                    seed=seed,
                    umap_kwargs={
                        "random_state": seed,
                        "n_jobs": 1,
                        "n_neighbors": min(15, len(data) - 1),
                    },
                    verbose=False,
                    progress_callback=tracker,
                    representation=cast(Representation, kind),
                )[0]

            try:
                coords = run_humap(representation, progress)
            except NotImplementedError as exc:
                if explicit is not None:
                    raise ToolError(
                        f"The {representation} representation is not available "
                        f"for this model ({exc}). Use representation='posterior'."
                    ) from exc
                # the default fell short: a component family has no Fisher
                # score, so embed the posterior with UMAP instead
                fallback = f"fisher is not available for this model ({exc})"
                representation = "posterior"
                progress = _Progress()
                coords = run_humap(representation, progress)
        coords = np.asarray(coords, dtype=np.float64)
        post = mix.seq_posterior(encode_mixture_data(data, mix))
        comp = np.argmax(post, axis=1)
        fig = _figure()
        ax = fig.subplots()
        for c in np.unique(comp):
            sel = comp == c
            ax.scatter(coords[sel, 0], coords[sel, 1], s=12, label=f"component {c}")
        ax.set_xlabel(f"{method} 1")
        ax.set_ylabel(f"{method} 2")
        ax.set_title(
            f"{entry.id}: {method} {representation} embedding ({len(rows)} rows)"
        )
        if len(np.unique(comp)) <= 12:
            ax.legend(markerscale=2, fontsize=8)
        image, path = _image(store, f"embed_{entry.id}_{method}_{seed}.png", fig)
        return ToolResult(
            data={
                "model_id": entry.id,
                "method": method,
                "representation": representation,
                "fallback": fallback,
                "seed": seed,
                "n_rows": len(records),
                "n_points": len(rows),
                "n_components": int(mix.num_components),
                "points": {
                    "row": [int(i) for i in rows],
                    "x": _floats(coords[:, 0]),
                    "y": _floats(coords[:, 1]),
                    "component": [int(c) for c in comp],
                },
                "progress": progress.summary(),
                "plot_path": path,
            },
            images=[image],
        )

    def cluster_summary(args: Mapping[str, Any]) -> ToolResult:
        entry, model, records, _ = _load(store, str(args["model_id"]))
        n = len(records)
        mix, source = _mixture(model, n, entry)
        weights = np.asarray(mix.w, dtype=np.float64)
        post = np.asarray(mix.seq_posterior(_encode(mix, records)))
        assign = np.argmax(post, axis=1)
        hard = np.bincount(assign, minlength=post.shape[1])
        soft = post.sum(axis=0)
        confidence = [
            float(post[assign == k, k].mean()) if hard[k] else 0.0
            for k in range(post.shape[1])
        ]
        components = [
            {
                "component": k,
                "source_component": int(source[k]),
                "weight": float(weights[k]),
                "soft_count": float(soft[k]),
                "hard_count": int(hard[k]),
                "mean_confidence": float(confidence[k]),
            }
            for k in range(len(weights))
        ]
        active = components
        fig = _figure()
        ax = fig.subplots()
        x = np.arange(len(active))
        ax.bar(x - 0.2, [c["weight"] for c in active], 0.4, label="weight")
        ax.bar(
            x + 0.2,
            [c["hard_count"] / n for c in active],
            0.4,
            label="share of rows (hard assignment)",
        )
        ax.set_xticks(x, [str(c["component"]) for c in active])
        ax.set_xlabel("component")
        ax.set_ylabel("fraction")
        ax.set_title(f"{entry.id}: {len(active)} components")
        ax.legend(fontsize=8)
        image, path = _image(store, f"cluster_summary_{entry.id}.png", fig)
        return ToolResult(
            data={
                "model_id": entry.id,
                "n_rows": n,
                "n_components": len(components),
                "n_truncated": int(len(model.w)),
                "components": components,
                "plot_path": path,
            },
            images=[image],
        )

    def search_depth(args: Mapping[str, Any]) -> ToolResult:
        entry, model, records, schema = _load(store, str(args["model_id"]))
        names = [spec.name for spec in modeled_fields(schema)]
        if isinstance(model, DirichletProcessMixtureDistribution):
            model, _ = _mixture(model, len(records), entry)
        a_name, b_name = str(args["query_field"]), str(args["target_field"])
        for name in (a_name, b_name):
            if name not in names:
                raise ToolError(f"{name!r} is not a modeled field. Fields: {names}.")
        if a_name == b_name:
            raise ToolError("query_field and target_field must differ.")
        seed = resolve_seed(args.get("seed"))
        n_cand = min(int(args.get("n_candidates", 100)), len(records))
        n_query = min(int(args.get("n_queries", 100)), n_cand)
        if n_cand < 2 or n_query * n_cand > MAX_SCORED_PAIRS:
            raise ToolError(
                f"n_queries * n_candidates must be at most {MAX_SCORED_PAIRS} "
                "and there must be at least 2 candidates."
            )
        pool_rows = _sample_rows(len(records), n_cand, seed)
        pool = [records[i] for i in pool_rows]
        direction = str(args.get("direction", "both"))
        runs = {"forward": (a_name, b_name), "reverse": (b_name, a_name)}
        if direction != "both":
            runs = {direction: runs[direction]}
        results = {
            key: _depth(model, pool, names.index(dst), n_query)
            for key, (src, dst) in runs.items()
        }
        fig = _figure()
        ax = fig.subplots()
        grid = np.arange(n_cand)
        for key, (src, dst) in runs.items():
            ranks = np.asarray(results[key]["ranks"])
            ax.step(
                grid,
                [(ranks <= r).mean() for r in grid],
                where="post",
                label=f"{show(dst)} given {show(src)}",
            )
        ax.plot(grid, (grid + 1) / n_cand, "k--", linewidth=1, label="random")
        ax.set_xlabel("search depth (rank of the true partner, 0 = first)")
        ax.set_ylabel("fraction of queries found")
        ax.set_title(f"{entry.id}: {n_query} queries, {n_cand} candidates")
        ax.legend(fontsize=8)
        image, path = _image(store, f"search_depth_{entry.id}_{seed}.png", fig)
        data: Dict[str, Any] = {
            "model_id": entry.id,
            "seed": seed,
            "n_queries": n_query,
            "n_candidates": n_cand,
            "expected_random_rank": (n_cand - 1) / 2,
            "results": {
                key: {
                    "query_field": runs[key][0],
                    "target_field": runs[key][1],
                    **res,
                }
                for key, res in results.items()
            },
            "plot_path": path,
        }
        if len(results) == 2:
            data["better_direction"] = min(
                results, key=lambda k: (results[k]["mean_rank"], k)
            )
        return ToolResult(data=data, images=[image])

    str_t: Dict[str, Any] = {"type": "string"}
    seed_t: Dict[str, Any] = {
        "type": "integer",
        "minimum": 0,
        "description": "Seed; a fresh one is drawn and reported when omitted.",
    }
    count_t: Dict[str, Any] = {"type": "integer", "minimum": 1}
    registry.register(
        Tool(
            "embed",
            "Embed rows in 2-D from a registered mixture or dpm model, reusing "
            "the model (never refitting it), with humap or htsne. Returns "
            "coordinates with each row's most probable component, a PNG, and "
            "its saved path.",
            {
                "type": "object",
                "properties": {
                    "model_id": str_t,
                    "method": {"type": "string", "enum": list(METHODS)},
                    "representation": {
                        "type": "string",
                        "enum": list(REPRESENTATIONS),
                        "description": "Default: fisher for humap, falling "
                        "back to posterior when a component has no Fisher "
                        "score; htsne uses posterior only.",
                    },
                    "max_points": count_t,
                    "max_its": count_t,
                    "seed": seed_t,
                },
                "required": ["model_id"],
                "additionalProperties": False,
            },
            guard(embed),
        )
    )
    registry.register(
        Tool(
            "cluster_summary",
            "Summarize a registered mixture or dpm model: each component's "
            "weight, soft and hard posterior assignment counts, and mean "
            "confidence, with a PNG and its saved path.",
            {
                "type": "object",
                "properties": {"model_id": str_t},
                "required": ["model_id"],
                "additionalProperties": False,
            },
            guard(cluster_summary),
        )
    )
    registry.register(
        Tool(
            "search_depth",
            "Measure paired retrieval: for sampled rows, rank the true value of "
            "target_field among candidates by the model's joint density of the "
            "row with the target replaced (dmx.utils.metrics.ranking_depth). "
            "Every other field of the row conditions the score, not only "
            "query_field. direction 'both' checks each direction. Returns rank "
            "statistics, a PNG, and its saved path.",
            {
                "type": "object",
                "properties": {
                    "model_id": str_t,
                    "query_field": str_t,
                    "target_field": str_t,
                    "direction": {"type": "string", "enum": list(DIRECTIONS)},
                    "n_queries": count_t,
                    "n_candidates": count_t,
                    "seed": seed_t,
                },
                "required": ["model_id", "query_field", "target_field"],
                "additionalProperties": False,
            },
            guard(search_depth),
        )
    )
    return registry


def _encode(model: Any, data: Sequence[Any]) -> Any:
    if isinstance(model, BayesianDistribution):
        return model.seq_encode(data)
    return model.dist_to_encoder().seq_encode(data)


def _depth(
    model: Any, pool: Sequence[Any], target: int, n_query: int
) -> Dict[str, Any]:
    """Rank each query's true target value among the pool's target values.

    The score of candidate ``j`` for query ``i`` is the model's joint log
    density of row ``i`` with its target field replaced by row ``j``'s. With
    ``given`` fixed that is proportional to ``P(target = j | given)``.
    """
    n_cand = len(pool)
    pairs = []
    for i in range(n_query):
        for j in range(n_cand):
            row = list(pool[i])
            row[target] = pool[j][target]
            pairs.append(tuple(row))
    scores = np.asarray(model.seq_log_density(_encode(model, pairs)), dtype=np.float64)
    scores = np.nan_to_num(scores, nan=-np.inf).reshape(n_query, n_cand)
    entries = [
        (i, [(j, float(scores[i, j])) for j in range(n_cand)]) for i in range(n_query)
    ]
    ranks = np.asarray(ranking_depth(entries, k=1), dtype=np.float64)[:, 0]
    ranks = np.nan_to_num(ranks, nan=n_cand - 1)
    return {
        "ranks": [int(r) for r in ranks],
        "mean_rank": float(ranks.mean()),
        "median_rank": float(np.median(ranks)),
        "normalized_depth": float(ranks.mean() / (n_cand - 1)),
        "top1": float((ranks < 1).mean()),
        "top5": float((ranks < 5).mean()),
        "top10": float((ranks < 10).mean()),
    }


__all__ = ["register_explore_tools"]
