#!/usr/bin/env python3
"""Check that ``src/dmx`` imports point down the layers.

The layers are described in ``ARCHITECTURE.md`` and the rule is GP-06 in
``harness/GOLDEN_PRINCIPLES.md``: a module may import only from its own layer
or one below it. From lowest to highest:

    primitives < models < drivers < tabular < search < explore < agent

Layers 1 to 4 (``tabular``, ``search``, ``explore``, ``agent``) don't exist yet;
they are listed so the rule applies the day their packages appear.

The checker reads source with ``ast`` and imports nothing, so it needs no
dependencies. It counts every import, including ones inside functions and
``TYPE_CHECKING`` blocks, because a deferred import is still a dependency.

It reports:

* an import that points up a layer;
* an import between two model backends (``stats``, ``bstats``,
  ``torch_stats``), except the listed ``EXCEPTIONS``;
* a module that no layer claims (add it to ``LAYERS``);
* an exception that is no longer needed (remove it from ``EXCEPTIONS``).

Usage (from the repository root, standard library only)::

    python harness/check_imports.py
"""

from __future__ import annotations

import argparse
import ast
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Lowest layer first. An entry ending in ".*" claims the module and everything
# below it; any other entry claims exactly that module.
LAYERS: dict[str, tuple[str, ...]] = {
    "primitives": (
        "dmx",
        "dmx.arithmetic",
        "dmx.utils",
        "dmx.utils.vector",
        "dmx.utils.special",
        "dmx.utils.optsutil",
        "dmx.utils.seeding",
        "dmx.utils.progress",
        "dmx.utils.optional",
        "dmx.utils.spark",
        "dmx.utils.fisher",
        "dmx.utils._fisher_kernels",
        "dmx.utils._fisher_mixture",
        "dmx.utils._fisher_passes",
        "dmx.torch_utils",
        "dmx.torch_utils.vector",
        "dmx.torch_utils.optsutil",
    ),
    "models": ("dmx.stats.*", "dmx.bstats.*", "dmx.torch_stats.*"),
    "drivers": (
        "dmx.utils.automatic",
        "dmx.utils.builder",
        "dmx.utils.estimation",
        "dmx.utils.htsne",
        "dmx.utils.humap",
        "dmx.utils.metrics",
        "dmx.utils.pvalues",
        "dmx.utils.scores",
        "dmx.mpi4py.*",
        "dmx.torch_utils.estimation",
    ),
    "tabular": ("dmx.tabular.*",),
    "search": ("dmx.search.*",),
    "explore": ("dmx.explore.*",),
    "agent": ("dmx.agent.*",),
}
FUTURE_LAYERS = {"tabular", "search", "explore", "agent"}
BACKENDS = ("dmx.stats", "dmx.bstats", "dmx.torch_stats")

# Known cross-backend imports: (importer, imported) -> debt row.
EXCEPTIONS: dict[tuple[str, str], str] = {
    ("dmx.torch_stats.hmm", "dmx.stats.markovchain"): "TD-24",
}

DOWN = (
    "Imports point down the layers (ARCHITECTURE.md, GP-06). Move the shared "
    "code into a primitive module, or pass it in as an argument."
)


@dataclass(frozen=True)
class Edge:
    """One import of a ``dmx`` module by another."""

    source: str
    target: str
    line: int


def module_name(path: Path, src: Path) -> tuple[str, bool]:
    """Return the dotted module name of a file and whether it is a package."""
    parts = list(path.relative_to(src).with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    return ".".join(parts), is_package


def known_modules(src: Path) -> dict[str, tuple[Path, bool]]:
    """Return every module under ``src`` with its file and package flag."""
    found: dict[str, tuple[Path, bool]] = {}
    for path in sorted(src.rglob("*.py")):
        name, is_package = module_name(path, src)
        found[name] = (path, is_package)
    return found


def resolve(name: str, modules: dict[str, tuple[Path, bool]]) -> str | None:
    """Return the longest known module that is ``name`` or one of its parents."""
    parts = name.split(".")
    while parts:
        candidate = ".".join(parts)
        if candidate in modules:
            return candidate
        parts.pop()
    return None


def imports_of(
    module: str, path: Path, is_package: bool, modules: dict[str, tuple[Path, bool]]
) -> list[Edge]:
    """Return the ``dmx`` modules imported by one file."""
    package = module if is_package else module.rpartition(".")[0]
    edges: list[Edge] = []

    def add(target: str, line: int) -> None:
        resolved = resolve(target, modules)
        if resolved and resolved != module:
            edges.append(Edge(module, resolved, line))

    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                add(alias.name, node.lineno)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                prefix = ".".join(base) + (f".{node.module}" if node.module else "")
            else:
                prefix = node.module or ""
            if not prefix.startswith("dmx"):
                continue
            for alias in node.names:
                full = f"{prefix}.{alias.name}"
                add(full if full in modules else prefix, node.lineno)
    return edges


def layer_of(module: str, layers: dict[str, tuple[str, ...]]) -> str | None:
    """Return the layer that claims ``module``, or None."""
    for name, entries in layers.items():
        for entry in entries:
            if entry.endswith(".*"):
                stem = entry[:-2]
                if module == stem or module.startswith(stem + "."):
                    return name
            elif module == entry:
                return name
    return None


def backend_of(module: str) -> str | None:
    """Return the model backend that contains ``module``, or None."""
    for backend in BACKENDS:
        if module == backend or module.startswith(backend + "."):
            return backend
    return None


def check(
    root: Path,
    layers: dict[str, tuple[str, ...]] | None = None,
    exceptions: dict[tuple[str, str], str] | None = None,
) -> list[str]:
    """Return one message per layering problem under ``root/src``."""
    layers = LAYERS if layers is None else layers
    exceptions = EXCEPTIONS if exceptions is None else exceptions
    rank = {name: index for index, name in enumerate(layers)}
    src = root / "src"
    modules = known_modules(src)
    errors: list[str] = []
    used: set[tuple[str, str]] = set()

    for module, (path, is_package) in modules.items():
        if layer_of(module, layers) is None:
            rel = path.relative_to(root).as_posix()
            errors.append(
                f"{rel}: module {module} is in no layer. Add it to LAYERS in "
                "harness/check_imports.py as a primitive (imported by models) "
                "or a driver (imports models)."
            )
    for module, (path, is_package) in modules.items():
        source_layer = layer_of(module, layers)
        if source_layer is None:
            continue
        rel = path.relative_to(root).as_posix()
        for edge in imports_of(module, path, is_package, modules):
            target_layer = layer_of(edge.target, layers)
            if target_layer is None:
                continue
            where = f"{rel}:{edge.line}: {edge.source} ({source_layer}) imports "
            if rank[source_layer] < rank[target_layer]:
                errors.append(f"{where}{edge.target} ({target_layer}). {DOWN}")
            backends = backend_of(edge.source), backend_of(edge.target)
            if backends[0] and backends[1] and backends[0] != backends[1]:
                pair = (edge.source, edge.target)
                if pair in exceptions:
                    used.add(pair)
                else:
                    errors.append(
                        f"{where}{edge.target}: model backends must not import "
                        f"each other ({backends[0]} -> {backends[1]}). Share the "
                        "code through a primitive in dmx.utils."
                    )
    for pair, debt in sorted(exceptions.items()):
        if pair not in used:
            errors.append(
                f"harness/check_imports.py: exception {pair[0]} -> {pair[1]} "
                f"({debt}) is no longer needed; remove it from EXCEPTIONS."
            )
    for name in layers:
        if name in FUTURE_LAYERS:
            continue
        for entry in layers[name]:
            stem = entry[:-2] if entry.endswith(".*") else entry
            if not any(m == stem or m.startswith(stem + ".") for m in modules):
                errors.append(f"harness/check_imports.py: {entry!r} matches no module")
    return errors


def main() -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    args = parser.parse_args()
    errors = check(args.root.resolve())
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print(f"{len(errors)} import layering error(s)", file=sys.stderr)
        return 1
    print("import layering: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
