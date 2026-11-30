#!/usr/bin/env python3
"""Generate the capability matrix of the dmx distribution families.

The matrix has one row per distribution family in ``dmx.stats``,
``dmx.bstats`` and ``dmx.torch_stats``. It is derived from the code, so it
cannot drift silently: CI regenerates it and fails when the committed copy
differs (``tests/harness/test_harness_checks.py``).

Columns are facts found by introspection, never hand-edited:

* ``sampler``, ``num_params``, ``seq_posterior``, ``fisher``, ``to_spec``: the
  distribution class (or a base other than the backend's root class) defines
  the method;
* ``keys``: the estimator accepts a ``keys`` argument;
* ``accumulator``: every accumulator class in the module implements the full
  accumulator protocol, which MPI and Spark fits rely on (the JSON lists any
  missing methods);
* ``bstats`` / ``torch`` / ``stats``: a class with the same name exists in
  that backend;
* ``docs``: the user docs contain an ``autoclass`` entry for the class, or an
  ``automodule`` entry for its module;
* ``examples`` / ``tests``: some file under ``examples/`` and ``notebooks/``
  (or the backend's test directory) mentions the class by name.

``n/a`` marks a capability the backend's protocol has no concept of.

Usage (needs the project environment with torch, so use ``poetry run``)::

    poetry run python harness/gen_capability_matrix.py
    poetry run python harness/gen_capability_matrix.py --check
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import pkgutil
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

OUT_DIR = ROOT / "harness" / "generated"
MARKDOWN = OUT_DIR / "capability-matrix.md"
JSON_FILE = OUT_DIR / "capability-matrix.json"
SCHEMA_VERSION = 1
AUTODOC_RE = re.compile(r"auto(?:class|module):: (?P<path>dmx\.[\w.]+)")


@dataclass(frozen=True)
class Backend:
    """Where a backend defines its protocol roots and which tests cover it."""

    name: str
    package: str
    pdist: str
    dist_root: str
    estimator_root: str
    accumulator_root: str
    test_dir: str


BACKENDS = (
    Backend(
        "stats",
        "dmx.stats",
        "dmx.stats.pdist",
        "ProbabilityDistribution",
        "ParameterEstimator",
        "StatisticAccumulator",
        "tests/stats",
    ),
    Backend(
        "bstats",
        "dmx.bstats",
        "dmx.bstats.pdist",
        "ProbabilityDistribution",
        "ParameterEstimator",
        "StatisticAccumulator",
        "tests/bstats",
    ),
    Backend(
        "torch_stats",
        "dmx.torch_stats",
        "dmx.torch_stats.pdist",
        "TorchProbabilityDistribution",
        "TorchParameterEstimator",
        "TorchStatisticAccumulator",
        "tests/torch_stats",
    ),
)

# capability -> (backends that have the concept, class-level method looked for)
DIST_METHODS: dict[str, tuple[tuple[str, ...], str]] = {
    "sampler": (("stats", "bstats", "torch_stats"), "sampler"),
    "num_params": (("stats", "bstats"), "_num_params"),
    "seq_posterior": (("stats", "bstats", "torch_stats"), "seq_posterior"),
    "fisher": (("stats", "bstats"), "seq_fisher_score"),
    "to_spec": (("stats", "bstats"), "to_spec"),
}
CAPABILITIES = ["sampler", "num_params", "keys", "seq_posterior", "fisher"]
CAPABILITIES += ["to_spec", "accumulator"]
NA = "n/a"


def public_methods(cls: type) -> set[str]:
    """Return the public method names a class defines itself."""
    return {
        name
        for name, value in vars(cls).items()
        if callable(value) and not name.startswith("_")
    }


def implements(cls: type, method: str, root_module: str) -> bool:
    """Return True if ``cls`` or a non-root base defines ``method``."""
    return any(
        method in vars(base) and base.__module__ != root_module for base in cls.__mro__
    )


def family_modules(backend: Backend) -> list[Any]:
    """Import and return the family modules of a backend, sorted by name."""
    package = importlib.import_module(backend.package)
    names = sorted(
        info.name
        for info in pkgutil.iter_modules(package.__path__)
        if not info.name.startswith("_") and info.name not in {"pdist", "rdd_sampler"}
    )
    return [importlib.import_module(f"{backend.package}.{name}") for name in names]


def classes_in(module: Any, root: type) -> list[type]:
    """Return classes defined in ``module`` that subclass ``root``."""
    return [
        cls
        for _, cls in inspect.getmembers(module, inspect.isclass)
        if cls.__module__ == module.__name__ and issubclass(cls, root)
    ]


def accumulator_protocol(root: type) -> set[str]:
    """Return the public methods the accumulator root classes declare."""
    methods: set[str] = set()
    for base in root.__mro__:
        if base.__module__ == root.__module__:
            methods |= public_methods(base)
    return methods


def first_line(obj: Any) -> str:
    """Return the first docstring line of ``obj``, or an empty string."""
    doc = inspect.getdoc(obj) or ""
    return doc.splitlines()[0].strip() if doc else ""


def read_text_files(folders: list[Path], suffixes: tuple[str, ...]) -> list[str]:
    """Return the text of every file under ``folders`` with a given suffix."""
    texts: list[str] = []
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if path.suffix in suffixes and path.is_file():
                texts.append(path.read_text(encoding="utf-8", errors="ignore"))
    return texts


def mentions(name: str, texts: list[str]) -> bool:
    """Return True if any text contains ``name`` as a whole word."""
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    return any(pattern.search(text) for text in texts)


def documented_targets() -> set[str]:
    """Return dotted paths of classes and modules with an autodoc docs entry."""
    found: set[str] = set()
    for path in sorted((ROOT / "docs").rglob("*.rst")):
        found |= set(AUTODOC_RE.findall(path.read_text(encoding="utf-8")))
    return found


def build_family(
    backend: Backend,
    module: Any,
    roots: tuple[type, type, type],
    context: dict[str, Any],
) -> dict[str, Any] | None:
    """Return the matrix row of one family module, or None if it has no class."""
    dist_root, est_root, acc_root = roots
    dists = classes_in(module, dist_root)
    ests = classes_in(module, est_root)
    accs = classes_in(module, acc_root)
    if len(dists) != 1:
        if not dists:
            return None
        raise SystemExit(f"{module.__name__}: expected one distribution {dists}")
    dist = dists[0]
    estimator = ests[0] if len(ests) == 1 else None
    row: dict[str, Any] = {
        "family": dist.__name__,
        "backend": backend.name,
        "module": module.__name__,
        "estimator": estimator.__name__ if estimator else None,
        "summary": first_line(dist),
    }
    for key, (backends, method) in DIST_METHODS.items():
        row[key] = (
            implements(dist, method, backend.pdist) if backend.name in backends else NA
        )
    row["keys"] = bool(estimator and "keys" in inspect.signature(estimator).parameters)
    needed = context["protocol"][backend.name]
    missing = sorted(
        {m for acc in accs for m in needed if not implements(acc, m, backend.pdist)}
    )
    if estimator is None:  # prior-only family: nothing to estimate or accumulate
        row["keys"] = NA
        row["accumulator"] = NA
    else:
        row["accumulator"] = bool(accs) and not missing
    row["accumulator_missing"] = missing
    documented = context["documented"]
    row["docs"] = (
        f"{module.__name__}.{dist.__name__}" in documented
        or module.__name__ in documented
    )
    row["examples"] = mentions(dist.__name__, context["example_texts"])
    row["tests"] = mentions(dist.__name__, context["test_texts"][backend.name])
    for other in BACKENDS:
        if other.name != backend.name:
            row[other.name] = dist.__name__ in context["names"][other.name]
    return row


def build() -> dict[str, Any]:
    """Introspect every backend and return the full matrix as a dict."""
    try:
        importlib.import_module("torch")
    except ImportError as exc:  # pragma: no cover - environment guard
        raise SystemExit(
            "torch is required to introspect dmx.torch_stats; run with "
            "`poetry run` in an environment installed with the 'ci' extra"
        ) from exc

    modules: dict[str, list[Any]] = {}
    roots: dict[str, tuple[type, type, type]] = {}
    protocol: dict[str, set[str]] = {}
    names: dict[str, set[str]] = {}
    for backend in BACKENDS:
        pdist = importlib.import_module(backend.pdist)
        roots[backend.name] = (
            getattr(pdist, backend.dist_root),
            getattr(pdist, backend.estimator_root),
            getattr(pdist, backend.accumulator_root),
        )
        protocol[backend.name] = accumulator_protocol(roots[backend.name][2])
        modules[backend.name] = family_modules(backend)
        names[backend.name] = {
            cls.__name__
            for module in modules[backend.name]
            for cls in classes_in(module, roots[backend.name][0])
        }
    context: dict[str, Any] = {
        "protocol": protocol,
        "names": names,
        "documented": documented_targets(),
        "example_texts": read_text_files(
            [ROOT / "examples", ROOT / "notebooks"], (".py", ".ipynb")
        ),
        "test_texts": {
            b.name: read_text_files([ROOT / b.test_dir], (".py",)) for b in BACKENDS
        },
    }

    rows: dict[str, list[dict[str, Any]]] = {}
    for backend in BACKENDS:
        found = (
            build_family(backend, module, roots[backend.name], context)
            for module in modules[backend.name]
        )
        rows[backend.name] = [row for row in found if row]
    return {
        "schema_version": SCHEMA_VERSION,
        "accumulator_protocol": {k: sorted(v) for k, v in protocol.items()},
        "families": rows,
    }


def cell(value: Any) -> str:
    """Render one table cell."""
    if value == NA:
        return NA
    return "yes" if value else "-"


def count(rows: list[dict[str, Any]], key: str) -> str:
    """Return ``yes/total`` for a capability, or ``n/a``."""
    if rows and rows[0][key] == NA:
        return NA
    return f"{sum(bool(r[key]) for r in rows)}/{len(rows)}"


def table(rows: list[dict[str, Any]], twins: list[str]) -> list[str]:
    """Render the per-family table of one backend."""
    head = ["Family", "Module", *CAPABILITIES, *twins, "docs", "examples", "tests"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in rows:
        short = row["module"].split(".", maxsplit=2)[-1]
        cells = [f"`{row['family']}`", f"`{short}`"]
        cells += [cell(row[key]) for key in [*CAPABILITIES, *twins]]
        cells += [cell(row[key]) for key in ("docs", "examples", "tests")]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_markdown(data: dict[str, Any]) -> str:
    """Render the matrix as Markdown."""
    families = data["families"]
    out = [
        "<!-- Generated by harness/gen_capability_matrix.py. Do not edit by hand. -->",
        "<!-- Regenerate: poetry run python harness/gen_capability_matrix.py -->",
        "",
        "# Capability matrix",
        "",
        "One row per distribution family, derived from the code by introspection.",
        "A CI test regenerates this file and fails when it differs. The same data,",
        "with docstring summaries, is in `capability-matrix.json`.",
        "",
        "- `sampler`, `num_params`, `seq_posterior`, `fisher`, `to_spec`: the family",
        "  defines the method (`fisher` is `seq_fisher_score`; `to_spec` is the",
        "  planned JSON spec, #243).",
        "- `keys`: the estimator accepts `keys`.",
        "- `n/a` for `keys` and `accumulator` marks a prior-only `bstats` family",
        "  that has no estimator.",
        "- `accumulator`: the accumulator implements the full protocol, a",
        "  prerequisite for MPI and Spark fits.",
        "- `stats` / `bstats` / `torch_stats`: a class with the same name exists there.",
        "- `docs`: the user docs document the class (`autoclass`) or its module",
        "  (`automodule`).",
        "- `examples` / `tests`: a file under `examples/` and `notebooks/` (or the",
        "  backend's test directory) mentions the class.",
        "- `n/a`: the backend's protocol has no such concept.",
        "",
        "## Summary",
        "",
        "| Backend | Families | " + " | ".join(CAPABILITIES) + " | docs | tests |",
        "|---|---|" + "---|" * (len(CAPABILITIES) + 2),
    ]
    for backend in BACKENDS:
        rows = families[backend.name]
        counts = [count(rows, key) for key in [*CAPABILITIES, "docs", "tests"]]
        out.append(
            f"| `{backend.package}` | {len(rows)} | " + " | ".join(counts) + " |"
        )
    for backend in BACKENDS:
        twins = [b.name for b in BACKENDS if b.name != backend.name]
        out += ["", f"## `{backend.package}`", ""]
        out += table(families[backend.name], twins)
    out.append("")
    return "\n".join(out)


def render_json(data: dict[str, Any]) -> str:
    """Render the matrix as stable JSON."""
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def outputs() -> dict[Path, Callable[[dict[str, Any]], str]]:
    """Return the generated files and their renderers."""
    return {MARKDOWN: render_markdown, JSON_FILE: render_json}


def main() -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--check", action="store_true", help="fail if files are stale")
    args = parser.parse_args()

    data = build()
    stale = []
    for path, render in outputs().items():
        text = render(data)
        if args.check:
            current = path.read_text(encoding="utf-8") if path.exists() else ""
            if current != text:
                stale.append(path.relative_to(ROOT).as_posix())
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    if stale:
        print(
            f"{', '.join(stale)} out of date; run "
            "`poetry run python harness/gen_capability_matrix.py`.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
