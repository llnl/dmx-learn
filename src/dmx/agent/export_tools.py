"""The ``export_code`` tool: a standalone script that refits a registered model.

:func:`render_script` turns a model's registry entry (its ``fit_config``, the
schema, and the dataset location) into a Python script that uses only public
dmx APIs: it loads the data, applies the schema, builds the estimator, and
fits with the recorded seed and validation split. Running it reproduces the
registered model's log-likelihoods exactly (same machine and package
versions).

The script is written by the tool handler, before the privacy filter runs, so
the file on disk always has real column names. The ``code`` in the tool result
goes through the filter like any other output: at the ``aliased`` level it
shows tokens, and :meth:`dmx.agent.privacy_filter.PrivacyFilter.resolve` maps
it back.

A model from ``run_structure_search`` is exported as the one candidate that won,
not as a search: the script applies the winning schema, builds the winning
structure node, and calls :func:`dmx.search.fit_candidate` with the recorded seeds
(D34).

The generated text is formatted for black (line length 88), isort (black
profile), and the repository's pylint, mypy, and pydocstyle settings.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from dmx.agent.data_tools import guard
from dmx.agent.registry import Tool, ToolError, ToolRegistry, ToolResult
from dmx.agent.search_tools import SEARCH_TOOL
from dmx.agent.store import DatasetEntry, ModelEntry, SessionStore
from dmx.agent.version import dmx_version
from dmx.tabular import Schema

# Options that only document how a field was inferred; they are not read when
# building estimators or records, and a long reason would break the line limit.
_DOC_ONLY_OPTIONS = ("reason",)


def _literal(value: Any, indent: int = 0) -> List[str]:
    """Render JSON-like data as black-stable Python source lines.

    Non-empty containers are always exploded with a trailing comma, which
    black keeps as written.
    """
    pad = " " * indent
    if isinstance(value, Mapping) and value:
        lines = ["{"]
        for key, item in value.items():
            sub = _literal(item, indent + 4)
            sub[0] = f"{pad}    {json.dumps(str(key))}: {sub[0]}"
            sub[-1] += ","
            lines.extend(sub)
        lines.append(f"{pad}}}")
        return lines
    if isinstance(value, (list, tuple)) and value:
        lines = ["["]
        for item in value:
            sub = _literal(item, indent + 4)
            sub[0] = f"{pad}    {sub[0]}"
            sub[-1] += ","
            lines.extend(sub)
        lines.append(f"{pad}]")
        return lines
    if isinstance(value, Mapping):
        return ["{}"]
    if isinstance(value, (list, tuple)):
        return ["[]"]
    if isinstance(value, str):
        return [json.dumps(value)]
    return [repr(value)]


def _string_assignment(name: str, value: str, width: int = 88) -> List[str]:
    """Assign a string, as implicit concatenation if one line is too long."""
    single = f"{name} = {json.dumps(value)}"
    if len(single) <= width:
        return [single]
    pieces: List[str] = []
    chunk = ""
    for char in value:
        if len(json.dumps(chunk + char)) > width - 8:
            pieces.append(chunk)
            chunk = ""
        chunk += char
    pieces.append(chunk)
    return [f"{name} = (", *(f"    {json.dumps(p)}" for p in pieces), ")"]


def _schema_literal(schema: Schema) -> List[str]:
    data = schema.to_dict()
    for field in data["fields"]:
        for key in _DOC_ONLY_OPTIONS:
            field.get("options", {}).pop(key, None)
    lines = _literal(data)
    lines[0] = f"SCHEMA = {lines[0]}"
    return lines


def _is_search(config: Mapping[str, Any]) -> bool:
    return config.get("tool") == SEARCH_TOOL


def _search_imports(from_pickle: bool) -> List[str]:
    third = ["import pandas as pd", ""] if from_pickle else []
    own = [
        "from dmx.search import Fit, Node, derive_seed, fit_candidate",
        "from dmx.tabular import Schema, load_table",
        "from dmx.utils.scores import heldout_log_likelihood",
    ]
    return [
        "import json",
        "import math",
        "from typing import Optional",
        "",
        *third,
        *own,
    ]


def _imports(config: Mapping[str, Any], from_pickle: bool) -> List[str]:
    structure = config["structure"]
    stdlib = ["import json", "import math"]
    stdlib.append("from typing import Any, List, Optional, Sequence, Tuple")
    third = []
    if from_pickle:
        third.append("import pandas as pd")
    third.append("from numpy.random import RandomState")
    own: List[str] = []
    if structure == "dpm":
        own.append("from dmx.bstats.bestimation import optimize")
    own.append("from dmx.tabular import Schema, load_table")
    if structure == "auto_dpm":
        own.append("from dmx.utils.automatic import get_dpm_mixture, get_estimator")
    if structure in ("composite", "mixture"):
        own.append("from dmx.utils.estimation import best_of")
    own.append("from dmx.utils.scores import heldout_log_likelihood")
    return [*stdlib, "", *third, "", *own]


def _search_constants(
    entry: ModelEntry, config: Mapping[str, Any], dataset: DatasetEntry, path: str
) -> List[str]:
    """Constants of a searched model's script: seeds, objective, folds, node."""
    steering = config["steering"]
    node = _literal(config["node"])
    node[0] = f"NODE = {node[0]}"
    return [
        *_string_assignment("DATA_PATH", path),
        f"EXPECTED_ROWS = {dataset.n_rows}",
        f"SEARCH_SEED = {config['seed']}",
        f"SEED = {entry.seed}",
        f"OBJECTIVE = {json.dumps(steering['objective'])}",
        f"K_FOLDS = {steering['k_folds']}",
        f"MAX_ITS = {steering['max_its']}",
        "",
        *node,
    ]


def _constants(
    config: Mapping[str, Any], dataset: DatasetEntry, data_path: str
) -> List[str]:
    lines = [
        *_string_assignment("DATA_PATH", data_path),
        f"EXPECTED_ROWS = {dataset.n_rows}",
        f"SEED = {config['seed']}",
        f"SPLIT_SEED = {config['split_seed']}",
        f"VALIDATION_FRACTION = {config['validation_fraction']!r}",
        f"MAX_ITS = {config['max_its']}",
    ]
    if config["structure"] == "auto_dpm":
        lines += [
            f"PSEUDO_COUNT = {config['pseudo_count']!r}",
            f"MAX_COMPONENTS = {config['max_components']}",
            f"MIX_THRESHOLD_COUNT = {config['mix_threshold_count']!r}",
        ]
    else:
        lines += [
            f"STRUCTURE = {json.dumps(config['structure'])}",
            f"K = {config['k']!r}",
            f"RESTARTS = {config['restarts']}",
            f"DELTA = {config['delta']!r}",
            f"INIT_P = {config['init_p']!r}",
        ]
    return lines


_SPLIT = '''\
def split_rows(records: Sequence[Any]) -> Tuple[List[Any], Optional[List[Any]]]:
    """Hold out a seeded validation sample, as the agent did."""
    if VALIDATION_FRACTION == 0.0:
        return list(records), None
    n = len(records)
    n_val = max(1, int(round(n * VALIDATION_FRACTION)))
    order = RandomState(SPLIT_SEED).permutation(n)
    val = [records[i] for i in order[:n_val]]
    train = [records[i] for i in order[n_val:]]
    return train, val'''

_FIT_STATS = '''\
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
    return model'''

_FIT_DPM = '''\
def fit(estimator: Any, train: Sequence[Any], val: Optional[Sequence[Any]]) -> Any:
    """Fit RESTARTS times and keep the best validation score."""
    rng = RandomState(SEED)
    best_rank = (-math.inf, -math.inf)
    best_model = None
    for _ in range(RESTARTS):
        model = optimize(
            train,
            estimator,
            max_its=MAX_ITS,
            delta=DELTA,
            init_p=INIT_P,
            rng=rng,
            vdata=val,
            verbose=False,
        )
        train_ll = heldout_log_likelihood(model, train).log_likelihood
        val_ll = heldout_log_likelihood(
            model, val if val is not None else train
        ).log_likelihood
        rank = (val_ll if math.isfinite(val_ll) else -math.inf, train_ll)
        if best_model is None or rank > best_rank:
            best_rank, best_model = rank, model
    return best_model'''

_FIT_AUTO = '''def fit(train: Sequence[Any]) -> Any:
    """Infer component estimators and fit a pruned Dirichlet-process mixture."""
    component = get_estimator(train, pseudo_count=PSEUDO_COUNT, use_bstats=True)
    return get_dpm_mixture(
        train,
        estimator=component,
        max_comp=MAX_COMPONENTS,
        max_its=MAX_ITS,
        mix_threshold_count=MIX_THRESHOLD_COUNT,
        verbose=False,
        seed=SEED,
    )'''

_LOAD_FILE = "    table = load_table(DATA_PATH)"
_LOAD_PICKLE = "    table = load_table(pd.read_pickle(DATA_PATH))"

_MAIN_HEAD = '''def run() -> Tuple[Any, List[Any], Optional[List[Any]]]:
    """Load the data, apply the schema, split, and fit."""
{load}
    if len(table) != EXPECTED_ROWS:
        raise SystemExit(
            f"{{DATA_PATH}} has {{len(table)}} rows; expected {{EXPECTED_ROWS}}."
        )
    schema = Schema.from_dict(SCHEMA)
    train, val = split_rows(table.to_records(schema))'''

_MAIN_STATS = """    model = fit(schema.to_estimator(STRUCTURE, K), train, val)
    return model, train, val"""

_MAIN_AUTO = """    return fit(train), train, val"""

_FINITE = '''def finite(value: float) -> Optional[float]:
    """Return ``value``, or None if it is NaN or infinite."""
    return value if math.isfinite(value) else None'''

_REPORT = '''def main() -> None:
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
    main()'''

_RUN_SEARCH = '''def run() -> Fit:
    """Load the data, apply the winning schema, and refit the winning structure."""
{load}
    if len(table) != EXPECTED_ROWS:
        raise SystemExit(
            f"{{DATA_PATH}} has {{len(table)}} rows; expected {{EXPECTED_ROWS}}."
        )
    return fit_candidate(
        table,
        Schema.from_dict(SCHEMA),
        Node.from_dict(NODE),
        seed=SEED,
        objective=OBJECTIVE,
        k_folds=K_FOLDS,
        max_its=MAX_ITS,
        fold_seed=derive_seed(SEARCH_SEED, "folds"),
    )'''

_REPORT_SEARCH = '''def main() -> None:
    """Refit the model and print its scores as JSON."""
    fit = run()
    train = heldout_log_likelihood(fit.model, fit.records)
    report = {
        "model_id": MODEL_ID,
        "seed": SEED,
        "train_ll": finite(train.log_likelihood),
        "heldout_ll": None,
        "search_score": finite(fit.score),
    }
    print(json.dumps(report))


if __name__ == "__main__":
    main()'''


def _render_search(
    entry: ModelEntry,
    schema: Schema,
    dataset: DatasetEntry,
    data_path: str,
    from_pickle: bool,
) -> str:
    """Render the script that refits the winning candidate of a search."""
    config = entry.fit_config or {}
    if config.get("stage", "search") != "search":
        raise ToolError(
            f"Model {entry.id!r} is a search winner refit on all rows after a "
            "subsampled search (a warm start from the subsample fit), and the "
            "script cannot recreate that start, so it could not match the stored "
            "scores. Its structure node and seed are in the search report "
            f"({config.get('report_id')}); to rebuild it by hand use "
            "dmx.search.build_estimator."
        )
    head = [
        f'"""Refit dmx model {entry.id} (searched structure) with its seed.',
        "",
        f"Exported by dmx-mcp (dmx-learn {dmx_version()}). The script loads the data,",
        "applies the winning schema, builds the winning structure node, and refits",
        "it with the seeds and folds the search used. It does not rerun the search",
        f"(report {config.get('report_id')}). It prints the log-likelihoods as JSON;",
        f"they match the scores stored for {entry.id} in the session registry.",
        '"""',
        "",
        *_search_imports(from_pickle),
        "",
        f"MODEL_ID = {json.dumps(entry.id)}",
        *_search_constants(entry, config, dataset, data_path),
        "",
        *_schema_literal(schema),
    ]
    load = _LOAD_PICKLE if from_pickle else _LOAD_FILE
    body = [_FINITE, _RUN_SEARCH.format(load=load), _REPORT_SEARCH]
    return "\n".join(head) + "\n\n\n" + "\n\n\n".join(body) + "\n"


def render_script(
    entry: ModelEntry,
    schema: Schema,
    dataset: DatasetEntry,
    data_path: str,
    from_pickle: bool = False,
) -> str:
    """Render the script that refits a registered model.

    Args:
        entry: The model's registry entry; its ``fit_config`` is required.
        schema: The schema the model was fitted under.
        dataset: The dataset's metadata.
        data_path: File to load: the source file, or the stored pickle.
        from_pickle: True if ``data_path`` is the stored pickle of a DataFrame.

    Returns:
        The script text, ending in a newline.

    Raises:
        ToolError: If the model has no ``fit_config``.
    """
    config = entry.fit_config
    if not config:
        raise ToolError(
            f"Model {entry.id!r} was not fitted by fit_model or auto_model, so "
            "there is no recipe to export."
        )
    if _is_search(config):
        return _render_search(entry, schema, dataset, data_path, from_pickle)
    auto = config["structure"] == "auto_dpm"
    head = [
        f'"""Refit dmx model {entry.id} ({config["structure"]}) with its seed.',
        "",
        f"Exported by dmx-mcp (dmx-learn {dmx_version()}). The script loads the data,",
        "applies the schema, builds the estimator, and fits it as the agent did, with",
        "the same seed and validation split. It prints the log-likelihoods as JSON;",
        f"they match the scores stored for {entry.id} in the session registry.",
        '"""',
        "",
        *_imports(config, from_pickle),
        "",
        f"MODEL_ID = {json.dumps(entry.id)}",
        *_constants(config, dataset, data_path),
        "",
        *_schema_literal(schema),
    ]
    fit = (
        _FIT_AUTO if auto else _FIT_DPM if config["structure"] == "dpm" else _FIT_STATS
    )
    main_head = _MAIN_HEAD.format(load=_LOAD_PICKLE if from_pickle else _LOAD_FILE)
    body = [
        _SPLIT,
        fit,
        main_head + "\n" + (_MAIN_AUTO if auto else _MAIN_STATS),
        _FINITE,
        _REPORT,
    ]
    return "\n".join(head) + "\n\n\n" + "\n\n\n".join(body) + "\n"


def _data_location(store: SessionStore, dataset: DatasetEntry) -> Dict[str, Any]:
    """Pick the file the script loads: the source if it still exists."""
    if dataset.source:
        source = Path(dataset.source).expanduser().resolve()
        if source.is_file():
            return {"data_path": str(source), "from_pickle": False}
    return {
        "data_path": str(store.root.resolve() / "datasets" / f"{dataset.id}.pkl"),
        "from_pickle": True,
    }


def register_export_tools(registry: ToolRegistry, store: SessionStore) -> ToolRegistry:
    """Register ``export_code``.

    Args:
        registry: Registry to add the tool to.
        store: Session holding the models, schemas, and datasets.

    Returns:
        The same registry.
    """

    def export_code(args: Mapping[str, Any]) -> ToolResult:
        entry = store.model_entry(str(args["model_id"]))
        if entry.schema_id is None or entry.dataset_id is None:
            raise ToolError(f"Model {entry.id!r} has no dataset and schema to export.")
        dataset = store.dataset_entry(entry.dataset_id)
        code = render_script(
            entry,
            store.load_schema(entry.schema_id),
            dataset,
            **_data_location(store, dataset),
        )
        filename = str(args.get("filename") or f"fit_{entry.id}.py")
        if not filename.endswith(".py"):
            raise ToolError("filename must end in .py")
        path = store.export_path(filename)
        path.write_text(code, encoding="utf-8")
        scores = entry.scores
        expected: Dict[str, Optional[float]] = {
            "train_ll": scores.get("train_ll"),
            "heldout_ll": scores.get("heldout_ll"),
        }
        if _is_search(entry.fit_config or {}):
            expected["search_score"] = scores.get("search_score")
        return ToolResult(
            data={
                "model_id": entry.id,
                "path": str(path),
                "n_lines": code.count("\n"),
                "sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                "seed": entry.seed,
                "expected": expected,
                "run": f"python {path}",
                "code": code,
            }
        )

    registry.register(
        Tool(
            "export_code",
            "Write a standalone Python script that refits a registered model "
            "(loads the data, applies the schema, builds the estimator or the "
            "searched structure, fits with the recorded seed) and prints its "
            "log-likelihoods, which match the registered scores. The file has real "
            "column names; the returned code follows the session's privacy level.",
            {
                "type": "object",
                "properties": {
                    "model_id": {"type": "string"},
                    "filename": {
                        "type": "string",
                        "description": "Bare file name ending in .py "
                        "(default: fit_<model_id>.py), saved under exports/.",
                    },
                },
                "required": ["model_id"],
                "additionalProperties": False,
            },
            guard(export_code),
        )
    )
    return registry


__all__ = ["register_export_tools", "render_script"]
