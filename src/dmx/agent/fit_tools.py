"""Fit tools: ``fit_model``, ``auto_model`` and ``compare_models`` (#223).

The tools wrap existing drivers and decide nothing themselves (D2): the LLM
picks the structure, ``k`` and restarts, and the tools run
:func:`dmx.utils.estimation.best_of`, :func:`dmx.bstats.bestimation.optimize`,
or :func:`dmx.utils.automatic.get_dpm_mixture` quietly, score the fit with
:mod:`dmx.utils.scores`, and register the model in the session with its seed
and scores.

Every fit splits the rows with a seeded shuffle. The split depends only on
``split_seed`` (default: the fit seed) and ``validation_fraction``, so two fits
that share both are scored on the same held-out rows and
:func:`compare_models` can rank them. Tool results contain numbers and ids,
never the model's text, because a distribution's repr can hold category
values.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from numpy.random import RandomState

from dmx.agent.data_tools import guard
from dmx.agent.registry import Tool, ToolError, ToolRegistry, ToolResult
from dmx.agent.store import ModelEntry, SessionStore
from dmx.bstats.bestimation import optimize as bstats_optimize
from dmx.tabular import STRUCTURES, Role, Schema, infer_schema, modeled_fields
from dmx.utils.automatic import get_dpm_mixture, get_estimator
from dmx.utils.estimation import best_of
from dmx.utils.progress import ProgressEvent
from dmx.utils.scores import aic, bic, heldout_log_likelihood, icl
from dmx.utils.seeding import resolve_seed

DEFAULT_VALIDATION_FRACTION = 0.2
DPM_MIN_COUNT = 0.5  # same default as get_dpm_mixture's mix_threshold_count
SORT_KEYS = ("auto", "heldout_ll_per_obs", "bic", "aic", "icl", "k")
# Scores where a larger value is better.
_HIGHER_IS_BETTER = {"heldout_ll_per_obs"}


class _Progress:
    """Collect progress events from a driver and summarize them."""

    def __init__(self) -> None:
        self.events: List[ProgressEvent] = []

    def __call__(self, event: ProgressEvent) -> None:
        self.events.append(event)

    def summary(self) -> Dict[str, Any]:
        """Return iteration and restart counts, and one entry per restart."""
        trials = [
            {
                "trial": e.trial,
                "log_likelihood": e.to_dict()["log_likelihood"],
                "metrics": e.to_dict()["metrics"],
            }
            for e in self.events
            if e.event == "trial"
        ]
        return {
            "n_iterations": sum(e.event == "iteration" for e in self.events),
            "trials": trials,
        }


def _finite(value: Any) -> Optional[float]:
    """Return ``value`` as a float, or ``None`` if it is NaN or infinite."""
    number = float(value)
    return number if np.isfinite(number) else None


# Roles whose values must also occur in the training rows to get a density.
_CLOSED_ROLES = (Role.CATEGORICAL, Role.LABEL, Role.BINARY, Role.GROUP_KEY)


def _unseen_fields(
    schema: Schema, train: Sequence[Any], val: Optional[Sequence[Any]]
) -> List[str]:
    """Name the categorical fields with validation values absent from training."""
    if val is None:
        return []
    names = []
    for i, spec in enumerate(modeled_fields(schema)):
        if spec.role not in _CLOSED_ROLES:
            continue
        seen = {row[i] for row in train if row[i] is not None}
        if any(row[i] is not None and row[i] not in seen for row in val):
            names.append(spec.name)
    return names


def _unseen_warning(fields: List[str]) -> str:
    listed = f" Fields with such values: {fields}." if fields else ""
    return (
        "Some validation rows have a category that does not occur in the "
        "training rows, which has zero probability, so held-out "
        f"log-likelihood is not finite.{listed} Set validation_fraction to 0, "
        "ignore or re-role those fields, or choose another split_seed."
    )


def _split(
    records: Sequence[Any], fraction: float, seed: int
) -> Tuple[List[Any], Optional[List[Any]]]:
    """Shuffle with ``seed`` and hold out ``fraction`` of the rows."""
    n = len(records)
    if not 0.0 <= fraction < 0.5:
        raise ToolError("validation_fraction must be in [0, 0.5).")
    if fraction == 0.0:
        return list(records), None
    n_val = max(1, int(round(n * fraction)))
    if n - n_val < 2:
        raise ToolError(f"{n} rows are too few to hold out {n_val} for validation.")
    order = RandomState(seed).permutation(n)
    val = [records[i] for i in order[:n_val]]
    train = [records[i] for i in order[n_val:]]
    return train, val


def _score(
    model: Any,
    train: Sequence[Any],
    val: Optional[Sequence[Any]],
    **extra: float,
) -> Dict[str, Any]:
    """Compute the scores that are stored with a model."""
    components = getattr(model, "components", None)
    num_params: Optional[int] = None
    k = 1 if components is None else len(components)
    if hasattr(model, "effective_num_params"):  # Dirichlet-process mixture
        min_weight = DPM_MIN_COUNT / len(train)
        num_params = int(model.effective_num_params(min_weight))
        k = int(model.effective_num_components(min_weight))
    train_ll = heldout_log_likelihood(model, train)
    scores: Dict[str, Any] = {
        "k": k,
        "num_params": int(model.num_params()) if num_params is None else num_params,
        "n_train": len(train),
        "n_val": 0 if val is None else len(val),
        "train_ll": float(train_ll.log_likelihood),
        "train_ll_per_obs": float(train_ll.mean_log_likelihood),
        "bic": _finite(bic(model, train, num_params).value),
        "aic": _finite(aic(model, train, num_params).value),
        "icl": None,
        "heldout_ll": None,
        "heldout_ll_per_obs": None,
    }
    try:
        scores["icl"] = _finite(icl(model, train, num_params).value)
    except TypeError:  # no seq_posterior: not a mixture
        pass
    if val is not None:
        held = heldout_log_likelihood(model, val)
        scores["heldout_ll"] = _finite(held.log_likelihood)
        scores["heldout_ll_per_obs"] = _finite(held.mean_log_likelihood)
    scores.update({k_: float(v) for k_, v in extra.items()})
    return scores


def _fit_dpm(
    train: Sequence[Any],
    val: Optional[Sequence[Any]],
    estimator: Any,
    restarts: int,
    settings: Mapping[str, Any],
    rng: RandomState,
    progress: _Progress,
) -> Any:
    """Run the Bayesian optimizer ``restarts`` times and keep the best fit."""
    best_rank: Tuple[float, float] = (-np.inf, -np.inf)
    best_model: Any = None
    for trial in range(1, restarts + 1):
        model = bstats_optimize(
            train,
            estimator,
            max_its=settings["max_its"],
            delta=settings["delta"],
            init_p=settings["init_p"],
            rng=rng,
            vdata=val,
            verbose=False,
            progress_callback=progress,
        )
        train_ll = heldout_log_likelihood(model, train).log_likelihood
        val_ll = _finite(
            heldout_log_likelihood(
                model, val if val is not None else train
            ).log_likelihood
        )
        progress(
            ProgressEvent("fit_model", "trial", trial=trial, log_likelihood=val_ll)
        )
        # a restart without a finite validation score ranks below the rest
        rank = (-np.inf if val_ll is None else val_ll, train_ll)
        if best_model is None or rank > best_rank:
            best_rank, best_model = rank, model
    return best_model


def _warnings(
    scores: Mapping[str, Any],
    schema: Schema,
    train: Sequence[Any],
    val: Optional[Sequence[Any]],
) -> List[str]:
    if val is not None and scores["heldout_ll"] is None:
        return [_unseen_warning(_unseen_fields(schema, train, val))]
    return []


def _schema_for(store: SessionStore, args: Mapping[str, Any]) -> Tuple[str, Schema]:
    """Load the schema named in ``args``, or infer and store one."""
    if args.get("schema_id"):
        return str(args["schema_id"]), store.load_schema(str(args["schema_id"]))
    schema = infer_schema(store.load_dataset(str(args["dataset_id"])).df)
    return store.add_schema(schema), schema


def _result(
    entry: ModelEntry,
    progress: _Progress,
    seed: int,
    split_seed: int,
    warnings: List[str],
) -> ToolResult:
    data = {
        "model_id": entry.id,
        "structure": entry.structure,
        "seed": seed,
        "split_seed": split_seed,
        "dataset_id": entry.dataset_id,
        "schema_id": entry.schema_id,
        "parent_id": entry.parent_id,
        "scores": entry.scores,
        "progress": progress.summary(),
        "warnings": warnings,
    }
    return ToolResult(data=data)


# ----------------------------------------------------------------- compare
def _leaderboard_key(sort_by: str, rows: List[Dict[str, Any]]) -> str:
    if sort_by != "auto":
        return sort_by
    return (
        "heldout_ll_per_obs"
        if all(r["heldout_ll_per_obs"] is not None for r in rows)
        else "bic"
    )


def compare_entries(
    entries: Sequence[ModelEntry], sort_by: str = "auto"
) -> Dict[str, Any]:
    """Rank registered models by their stored scores.

    Pure and deterministic: nothing is refitted or rescored. Ties and missing
    values sort by model id, with models lacking the sort key last.

    Args:
        entries: Registered models.
        sort_by: One of :data:`SORT_KEYS`. ``"auto"`` ranks by held-out
            log-likelihood per observation when every model has one, else by
            BIC.

    Returns:
        Dict with ``leaderboard``, ``sorted_by``, ``comparable``, and
        ``warnings``.
    """
    if sort_by not in SORT_KEYS:
        raise ToolError(f"sort_by must be one of {SORT_KEYS}.")
    rows: List[Dict[str, Any]] = [
        {
            "model_id": e.id,
            "structure": e.structure,
            "seed": e.seed,
            "dataset_id": e.dataset_id,
            "schema_id": e.schema_id,
            **{
                key: e.scores.get(key)
                for key in (
                    "k",
                    "heldout_ll_per_obs",
                    "bic",
                    "aic",
                    "icl",
                    "num_params",
                    "n_train",
                )
            },
        }
        for e in entries
    ]
    key = _leaderboard_key(sort_by, rows)
    sign = -1.0 if key in _HIGHER_IS_BETTER else 1.0
    rows.sort(
        key=lambda r: (
            r[key] is None,
            0.0 if r[key] is None else sign * float(r[key]),
            r["model_id"],
        )
    )
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    warnings = _comparability_warnings(entries)
    if any(r[key] is None for r in rows):
        warnings.append(f"Some models have no {key!r}; they are ranked last.")
    return {
        "leaderboard": rows,
        "sorted_by": key,
        "comparable": not warnings,
        "warnings": warnings,
    }


def _comparability_warnings(entries: Sequence[ModelEntry]) -> List[str]:
    """Say why scores of these models should not be ranked against each other."""
    warnings: List[str] = []
    checks: Dict[str, List[Any]] = {
        "dataset": [e.dataset_id for e in entries],
        "schema": [e.schema_id for e in entries],
        "training size": [e.scores.get("n_train") for e in entries],
        "validation split": [
            (e.scores.get("split_seed"), e.scores.get("val_fraction")) for e in entries
        ],
    }
    for name, values in checks.items():
        if len({repr(v) for v in values}) > 1:
            warnings.append(
                f"Models differ in {name}, so their scores are not comparable."
            )
    return warnings


# ------------------------------------------------------------------- tools
def register_fit_tools(registry: ToolRegistry, store: SessionStore) -> ToolRegistry:
    """Register ``fit_model``, ``auto_model``, and ``compare_models``.

    Args:
        registry: Registry to add the tools to.
        store: Session holding the datasets and schemas, and receiving models.

    Returns:
        The same registry.
    """

    def prepare(args: Mapping[str, Any]) -> Tuple[Any, ...]:
        seed = resolve_seed(args.get("seed"))
        split_seed = resolve_seed(args.get("split_seed", seed))
        schema_id, schema = _schema_for(store, args)
        table = store.load_dataset(str(args["dataset_id"]))
        records = table.to_records(schema)
        fraction = float(args.get("validation_fraction", DEFAULT_VALIDATION_FRACTION))
        train, val = _split(records, fraction, split_seed)
        return seed, split_seed, schema_id, schema, train, val, fraction

    def fit(args: Mapping[str, Any]) -> ToolResult:
        seed, split_seed, schema_id, schema, train, val, fraction = prepare(args)
        structure = str(args.get("structure", "composite"))
        k = args.get("k")
        estimator = schema.to_estimator(structure, k)
        restarts = int(args.get("restarts", 3))
        settings: Dict[str, Any] = {
            "max_its": int(args.get("max_its", 100)),
            "delta": float(args.get("delta", 1.0e-6)),
            "init_p": float(args.get("init_p", 0.1)),
        }
        rng, progress = RandomState(seed), _Progress()
        if structure == "dpm":
            model = _fit_dpm(train, val, estimator, restarts, settings, rng, progress)
        else:
            try:
                _, model = best_of(
                    train,
                    val,
                    estimator,
                    restarts,
                    settings["max_its"],
                    settings["init_p"],
                    settings["delta"],
                    rng,
                    verbose=False,
                    progress_callback=progress,
                )
            except RuntimeError as exc:  # every restart scored -inf or NaN
                raise ToolError(
                    _unseen_warning(_unseen_fields(schema, train, val))
                ) from exc
        scores = _score(
            model,
            train,
            val,
            val_fraction=fraction,
            split_seed=split_seed,
            restarts=restarts,
            max_its=settings["max_its"],
        )
        entry = store.add_model(
            model,
            seed=seed,
            scores=scores,
            schema_id=schema_id,
            dataset_id=str(args["dataset_id"]),
            parent_id=args.get("parent_id"),
            structure=structure,
            notes=args.get("notes"),
            fit_config={
                "tool": "fit_model",
                "structure": structure,
                "k": k,
                "validation_fraction": fraction,
                "seed": seed,
                "split_seed": split_seed,
                "restarts": restarts,
                **settings,
            },
        )
        return _result(
            entry, progress, seed, split_seed, _warnings(scores, schema, train, val)
        )

    def auto(args: Mapping[str, Any]) -> ToolResult:
        seed, split_seed, schema_id, schema, train, val, fraction = prepare(args)
        progress = _Progress()
        config: Dict[str, Any] = {
            "tool": "auto_model",
            "structure": "auto_dpm",
            "validation_fraction": fraction,
            "seed": seed,
            "split_seed": split_seed,
            "pseudo_count": float(args.get("pseudo_count", 1.0)),
            "max_components": int(args.get("max_components", 20)),
            "max_its": int(args.get("max_its", 100)),
            "mix_threshold_count": float(args.get("mix_threshold_count", 0.5)),
        }
        component = get_estimator(
            train, pseudo_count=config["pseudo_count"], use_bstats=True
        )
        model = get_dpm_mixture(
            train,
            estimator=component,
            max_comp=config["max_components"],
            max_its=config["max_its"],
            mix_threshold_count=config["mix_threshold_count"],
            verbose=False,
            progress_callback=progress,
            seed=seed,
        )
        scores = _score(
            model,
            train,
            val,
            val_fraction=fraction,
            split_seed=split_seed,
            max_its=config["max_its"],
        )
        entry = store.add_model(
            model,
            seed=seed,
            scores=scores,
            schema_id=schema_id,
            dataset_id=str(args["dataset_id"]),
            parent_id=args.get("parent_id"),
            structure="auto_dpm",
            notes=args.get("notes"),
            fit_config=config,
        )
        return _result(
            entry, progress, seed, split_seed, _warnings(scores, schema, train, val)
        )

    def compare(args: Mapping[str, Any]) -> ToolResult:
        entries = [store.model_entry(str(m)) for m in args["model_ids"]]
        return ToolResult(
            data=compare_entries(entries, str(args.get("sort_by", "auto")))
        )

    str_t: Dict[str, Any] = {"type": "string"}
    int_t: Dict[str, Any] = {"type": "integer", "minimum": 1}
    seeds: Dict[str, Any] = {
        "seed": {
            "type": "integer",
            "minimum": 0,
            "description": "Seed for the fit; a fresh one is drawn and reported "
            "when omitted.",
        },
        "split_seed": {
            "type": "integer",
            "minimum": 0,
            "description": "Seed for the validation split (default: seed). "
            "Fits that share it, the fraction, and the data are comparable.",
        },
        "validation_fraction": {
            "type": "number",
            "minimum": 0,
            "exclusiveMaximum": 0.5,
            "description": "Fraction of rows held out; 0 disables validation.",
        },
        "parent_id": str_t,
        "notes": str_t,
    }
    registry.register(
        Tool(
            "fit_model",
            "Fit a composite, mixture (needs k), or dpm model to a dataset under "
            "a schema, with random restarts. The model is registered with its "
            "seed and scores (held-out log-likelihood, BIC, AIC, ICL, K). "
            "Returns scores and the progress summary, not the model text.",
            {
                "type": "object",
                "properties": {
                    "dataset_id": str_t,
                    "schema_id": str_t,
                    "structure": {"type": "string", "enum": list(STRUCTURES)},
                    "k": int_t,
                    "restarts": int_t,
                    "max_its": int_t,
                    "delta": {"type": "number", "minimum": 0},
                    "init_p": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                    **seeds,
                },
                "required": ["dataset_id", "schema_id"],
                "additionalProperties": False,
            },
            guard(fit),
        )
    )
    registry.register(
        Tool(
            "auto_model",
            "Let dmx infer component estimators from the data and fit a pruned "
            "Dirichlet-process mixture (get_estimator and get_dpm_mixture). "
            "Uses the given schema's fields, or infers one. Registers the "
            "model with its seed and scores.",
            {
                "type": "object",
                "properties": {
                    "dataset_id": str_t,
                    "schema_id": str_t,
                    "max_components": int_t,
                    "max_its": int_t,
                    "pseudo_count": {"type": "number", "minimum": 0},
                    "mix_threshold_count": {"type": "number", "minimum": 0},
                    **seeds,
                },
                "required": ["dataset_id"],
                "additionalProperties": False,
            },
            guard(auto),
        )
    )
    registry.register(
        Tool(
            "compare_models",
            "Rank registered models by held-out log-likelihood, BIC, AIC, ICL, "
            "or K from their stored scores. Reports whether the models share a "
            "dataset, schema, and validation split, so their scores can be "
            "compared.",
            {
                "type": "object",
                "properties": {
                    "model_ids": {
                        "type": "array",
                        "items": str_t,
                        "minItems": 1,
                        "uniqueItems": True,
                    },
                    "sort_by": {"type": "string", "enum": list(SORT_KEYS)},
                },
                "required": ["model_ids"],
                "additionalProperties": False,
            },
            guard(compare),
        )
    )
    return registry


__all__ = ["compare_entries", "register_fit_tools"]
