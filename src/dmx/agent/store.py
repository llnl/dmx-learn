"""On-disk session and model registry (``.dmx/``).

A :class:`SessionStore` owns one session directory::

    .dmx/
      session.json            privacy level, ids, creation time
      datasets/ds_001.pkl     DataFrame (pickle) + ds_001.json metadata
      schemas/sch_<hash>.json Schema JSON, named by content hash
      models/m_0001/          model.pkl + entry.json
      plots/                  PNG files written by plot tools
      reports/rep_001.json    structure search reports (JSON and Markdown)
      exports/                scripts written by export_code
      experiment_log.jsonl    append-only record of every tool call

Reopening the same directory restores everything, so a session survives a
server restart. Models and datasets are stored with :mod:`pickle`. Only open
session directories you trust, as with any pickle.

The store never prints. It records the session's privacy level on every model
entry and log line (decision D8); enforcing the level in tool output is the
job of :class:`dmx.agent.privacy_filter.PrivacyFilter`.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Union

import numpy as np
import pandas as pd

from dmx.agent.privacy import DEFAULT_PRIVACY, check_privacy
from dmx.agent.registry import ToolResult
from dmx.agent.version import dmx_version

if TYPE_CHECKING:  # dmx.tabular imports dmx.stats, which is slow to import
    from dmx.tabular import Schema, Table

FORMAT_VERSION = 1
LOG_NAME = "experiment_log.jsonl"
_SUMMARY_STR_LEN = 80


class StoreError(Exception):
    """Raised for a missing id or an invalid reference in the session store."""


@dataclass(frozen=True)
class DatasetEntry:
    """Metadata of a stored dataset.

    Attributes:
        id: Dataset id, for example ``"ds_001"``.
        name: Display name.
        source: File the data was read from, if any.
        n_rows: Number of rows.
        columns: Column names.
        created_at: UTC creation time (ISO 8601).
    """

    id: str
    name: str
    source: Optional[str]
    n_rows: int
    columns: List[str]
    created_at: str


@dataclass(frozen=True)
class ModelEntry:
    """Metadata of a registered model.

    Attributes:
        id: Model id, for example ``"m_0001"``.
        repr: ``str(model)`` at registration time.
        seed: Seed that produced the fit, if any.
        scores: Named scores such as held-out log-likelihood, BIC, or K.
        schema_id: Id of the schema the model was fit under.
        dataset_id: Id of the dataset the model was fit on.
        parent_id: Id of the model this one was derived from (lineage).
        privacy: Session privacy level when the model was registered.
        structure: Free-form structure label, for example ``"mixture"``.
        notes: Free-form notes.
        created_at: UTC creation time (ISO 8601).
        dmx_version: dmx-learn version that wrote the entry.
        fit_config: The settings the fit tools used (structure, ``k``, restarts,
            seeds, split), enough for ``export_code`` to rebuild the fit.
            ``None`` for models registered by hand.
    """

    id: str
    repr: str
    seed: Optional[int]
    scores: Dict[str, Any]
    schema_id: Optional[str]
    dataset_id: Optional[str]
    parent_id: Optional[str]
    privacy: str
    structure: Optional[str] = None
    notes: Optional[str] = None
    created_at: str = ""
    dmx_version: str = field(default="")
    fit_config: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-ready dict."""
        return asdict(self)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable(obj: Any) -> Any:
    """Convert numpy scalars and arrays (and containers of them) for JSON."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` so readers see the old file or the whole new one."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _write_json(path: Path, obj: Any) -> None:
    text = json.dumps(_jsonable(obj), indent=2, sort_keys=True, default=str)
    _write_atomic(path, text.encode("utf-8"))


def summarize_result(result: ToolResult) -> Dict[str, Any]:
    """Summarize a tool result for the experiment log.

    Scalars and short strings are kept; larger values are replaced by their
    type and length, so the log stays small.

    Args:
        result: The (already filtered) tool result.

    Returns:
        A JSON-ready summary.
    """
    fields: Dict[str, Any] = {}
    for key, value in result.data.items():
        value = _jsonable(value)
        if value is None or isinstance(value, (bool, int, float)):
            fields[key] = value
        elif isinstance(value, str) and len(value) <= _SUMMARY_STR_LEN:
            fields[key] = value
        elif hasattr(value, "__len__"):
            fields[key] = f"<{type(value).__name__} len {len(value)}>"
        else:
            fields[key] = f"<{type(value).__name__}>"
    return {"fields": fields, "n_images": len(result.images)}


class SessionStore:  # pylint: disable=too-many-public-methods
    """A session directory with a dataset, schema, and model registry.

    Args:
        root: Session directory. Created if missing; reopened if it exists.
        privacy: Privacy level to set. ``None`` keeps the stored level, or uses
            the default (``"summaries"``) for a new session.

    Raises:
        ValueError: If ``privacy`` is not a known level.
        StoreError: If ``root`` holds a session from a newer format.
    """

    def __init__(
        self,
        root: Union[str, "os.PathLike[str]"] = ".dmx",
        privacy: Optional[str] = None,
    ) -> None:
        """Open or create a session directory."""
        self.root = Path(root)
        for sub in ("datasets", "schemas", "models", "plots", "reports"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        meta_path = self.root / "session.json"
        if meta_path.exists():
            self._meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if self._meta.get("format", 0) > FORMAT_VERSION:
                raise StoreError(
                    f"{meta_path} has format {self._meta['format']}; this dmx "
                    f"reads format {FORMAT_VERSION}."
                )
            if privacy is not None:
                self.set_privacy(privacy)
        else:
            self._meta = {
                "format": FORMAT_VERSION,
                "session_id": hashlib.sha1(os.urandom(16)).hexdigest()[:12],
                "privacy": check_privacy(privacy or DEFAULT_PRIVACY),
                "created_at": _now(),
                "dmx_version": dmx_version(),
            }
            _write_json(meta_path, self._meta)

    # ----------------------------------------------------------- session
    @property
    def session_id(self) -> str:
        """The session's random id."""
        return str(self._meta["session_id"])

    @property
    def privacy(self) -> str:
        """The current privacy level."""
        return str(self._meta["privacy"])

    def set_privacy(self, level: str) -> None:
        """Change and persist the privacy level.

        Args:
            level: One of ``summaries``, ``aliased``, ``full``.

        Raises:
            ValueError: If the level is unknown.
        """
        self._meta["privacy"] = check_privacy(level)
        _write_json(self.root / "session.json", self._meta)

    @property
    def plots_dir(self) -> Path:
        """Directory for plot PNGs."""
        return self.root / "plots"

    def plot_path(self, filename: str) -> Path:
        """Return a path for a plot file inside :attr:`plots_dir`.

        Args:
            filename: A bare file name (no directories).

        Returns:
            The path.

        Raises:
            StoreError: If ``filename`` contains a directory component.
        """
        if not filename or Path(filename).name != filename or filename in (".", ".."):
            raise StoreError(f"Plot file name must be a bare name, got {filename!r}.")
        return self.plots_dir / filename

    @property
    def exports_dir(self) -> Path:
        """Directory for exported scripts."""
        return self.root / "exports"

    def export_path(self, filename: str) -> Path:
        """Return a path for an exported file inside :attr:`exports_dir`.

        Args:
            filename: A bare file name (no directories).

        Returns:
            The path. The directory is created if needed.

        Raises:
            StoreError: If ``filename`` contains a directory component.
        """
        if not filename or Path(filename).name != filename or filename in (".", ".."):
            raise StoreError(f"Export file name must be a bare name, got {filename!r}.")
        self.exports_dir.mkdir(exist_ok=True)
        return self.exports_dir / filename

    def _next_id(self, directory: Path, prefix: str, width: int, pattern: str) -> str:
        used = [
            int(m.group(1))
            for p in directory.glob(pattern)
            if (m := re.fullmatch(rf"{prefix}_(\d+)", p.stem))
        ]
        return f"{prefix}_{max(used, default=0) + 1:0{width}d}"

    # ---------------------------------------------------------- datasets
    def add_dataset(self, table: "Table", name: Optional[str] = None) -> DatasetEntry:
        """Store a table.

        Args:
            table: The table to store (its DataFrame is pickled).
            name: Display name. Defaults to the source file name or the id.

        Returns:
            The new entry.
        """
        ds_id = self._next_id(self.root / "datasets", "ds", 3, "*.json")
        base = self.root / "datasets" / ds_id
        _write_atomic(
            base.with_suffix(".pkl"),
            pickle.dumps(table.df, protocol=pickle.HIGHEST_PROTOCOL),
        )
        label = name or (Path(table.source).name if table.source else ds_id)
        entry = DatasetEntry(
            id=ds_id,
            name=label,
            source=table.source,
            n_rows=len(table),
            columns=[str(c) for c in table.columns],
            created_at=_now(),
        )
        _write_json(base.with_suffix(".json"), asdict(entry))
        return entry

    def dataset_entry(self, dataset_id: str) -> DatasetEntry:
        """Return a dataset's metadata.

        Raises:
            StoreError: If the id is unknown.
        """
        path = self.root / "datasets" / f"{dataset_id}.json"
        if not path.exists():
            raise StoreError(f"Unknown dataset {dataset_id!r}.")
        return DatasetEntry(**json.loads(path.read_text(encoding="utf-8")))

    def load_dataset(self, dataset_id: str) -> "Table":
        """Load a stored dataset as a :class:`~dmx.tabular.Table`.

        Raises:
            StoreError: If the id is unknown.
        """
        entry = self.dataset_entry(dataset_id)
        with open(self.root / "datasets" / f"{dataset_id}.pkl", "rb") as handle:
            df = pickle.load(handle)  # nosec: trusted local session directory
        if not isinstance(df, pd.DataFrame):
            raise StoreError(f"Dataset {dataset_id!r} is not a DataFrame.")
        # pylint: disable-next=import-outside-toplevel
        from dmx.tabular import Table

        return Table(df, source=entry.source)

    def list_datasets(self) -> List[DatasetEntry]:
        """Return all datasets, oldest first."""
        paths = sorted((self.root / "datasets").glob("ds_*.json"))
        return [self.dataset_entry(p.stem) for p in paths]

    # ----------------------------------------------------------- schemas
    def add_schema(self, schema: "Schema") -> str:
        """Store a schema and return its id.

        The id is a hash of the schema's content, so storing an equal schema
        twice returns the same id.

        Args:
            schema: The schema.

        Returns:
            Id such as ``"sch_1a2b3c4d5e6f"``.
        """
        canonical = json.dumps(schema.to_dict(), sort_keys=True)
        schema_id = "sch_" + hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:12]
        path = self.root / "schemas" / f"{schema_id}.json"
        if not path.exists():
            _write_atomic(path, schema.to_json().encode("utf-8"))
        return schema_id

    def load_schema(self, schema_id: str) -> "Schema":
        """Load a stored schema.

        Raises:
            StoreError: If the id is unknown.
        """
        path = self.root / "schemas" / f"{schema_id}.json"
        if not path.exists():
            raise StoreError(f"Unknown schema {schema_id!r}.")
        # pylint: disable-next=import-outside-toplevel
        from dmx.tabular import Schema

        return Schema.from_json(path.read_text(encoding="utf-8"))

    def list_schemas(self) -> List[str]:
        """Return all schema ids, sorted."""
        return sorted(p.stem for p in (self.root / "schemas").glob("sch_*.json"))

    # ------------------------------------------------------------ models
    def add_model(
        self,
        model: Any,
        *,
        seed: Optional[int] = None,
        scores: Optional[Mapping[str, Any]] = None,
        schema_id: Optional[str] = None,
        dataset_id: Optional[str] = None,
        parent_id: Optional[str] = None,
        structure: Optional[str] = None,
        notes: Optional[str] = None,
        fit_config: Optional[Mapping[str, Any]] = None,
    ) -> ModelEntry:
        """Register a fitted model.

        Args:
            model: The fitted distribution (must be picklable).
            seed: Seed that produced the fit.
            scores: Named scores (numbers) such as ``{"bic": ..., "k": 3}``.
            schema_id: Id from :meth:`add_schema`.
            dataset_id: Id from :meth:`add_dataset`.
            parent_id: Id of the model this one was derived from.
            structure: Free-form structure label.
            notes: Free-form notes.
            fit_config: JSON-compatible settings that reproduce the fit.

        Returns:
            The new entry, stamped with the current privacy level.

        Raises:
            StoreError: If ``schema_id``, ``dataset_id``, or ``parent_id``
                does not exist.
        """
        if schema_id is not None and schema_id not in self.list_schemas():
            raise StoreError(f"Unknown schema {schema_id!r}.")
        if dataset_id is not None:
            self.dataset_entry(dataset_id)
        if parent_id is not None:
            self.model_entry(parent_id)
        model_id = self._next_id(self.root / "models", "m", 4, "m_*")
        directory = self.root / "models" / model_id
        directory.mkdir()
        _write_atomic(
            directory / "model.pkl",
            pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL),
        )
        entry = ModelEntry(
            id=model_id,
            repr=str(model),
            seed=None if seed is None else int(seed),
            scores=_jsonable(dict(scores or {})),
            schema_id=schema_id,
            dataset_id=dataset_id,
            parent_id=parent_id,
            privacy=self.privacy,
            structure=structure,
            notes=notes,
            created_at=_now(),
            dmx_version=dmx_version(),
            fit_config=None if fit_config is None else _jsonable(dict(fit_config)),
        )
        # entry.json is written last: a model counts as registered once it exists.
        _write_json(directory / "entry.json", entry.to_dict())
        return entry

    def model_entry(self, model_id: str) -> ModelEntry:
        """Return a model's metadata.

        Raises:
            StoreError: If the id is unknown.
        """
        path = self.root / "models" / model_id / "entry.json"
        if not path.exists():
            raise StoreError(f"Unknown model {model_id!r}.")
        return ModelEntry(**json.loads(path.read_text(encoding="utf-8")))

    def load_model(self, model_id: str) -> Any:
        """Load a registered model.

        Raises:
            StoreError: If the id is unknown.
        """
        self.model_entry(model_id)
        with open(self.root / "models" / model_id / "model.pkl", "rb") as handle:
            return pickle.load(handle)  # nosec: trusted local session directory

    def list_models(self) -> List[ModelEntry]:
        """Return all registered models, oldest first."""
        paths = sorted((self.root / "models").glob("m_*/entry.json"))
        return [self.model_entry(p.parent.name) for p in paths]

    def lineage(self, model_id: str) -> List[ModelEntry]:
        """Return a model's ancestry, root first and the model last.

        Args:
            model_id: Id of the model.

        Returns:
            Entries following ``parent_id`` links.

        Raises:
            StoreError: If an id is unknown or the parent links form a cycle.
        """
        chain: List[ModelEntry] = []
        seen = set()
        current: Optional[str] = model_id
        while current is not None:
            if current in seen:
                raise StoreError(f"Lineage cycle at model {current!r}.")
            seen.add(current)
            entry = self.model_entry(current)
            chain.append(entry)
            current = entry.parent_id
        return chain[::-1]

    # ----------------------------------------------------------- reports
    def add_report(
        self,
        report: Any,
        *,
        dataset_id: Optional[str] = None,
        schema_id: Optional[str] = None,
    ) -> str:
        """Register a structure search report (#235).

        Writes ``reports/rep_NNN.json`` and ``rep_NNN.md``. The store needs only
        ``report.to_dict()`` and ``report.to_markdown()``, so it does not import
        :mod:`dmx.search`. The report holds field names and numbers, no data
        values; filtering what a tool returns stays with the privacy filter.

        Args:
            report: A :class:`dmx.search.report.SearchReport`.
            dataset_id: Id of the dataset the search ran on.
            schema_id: Id of the schema the search started from.

        Returns:
            Id such as ``"rep_001"``.
        """
        directory = self.root / "reports"
        directory.mkdir(parents=True, exist_ok=True)
        report_id = self._next_id(directory, "rep", 3, "rep_*.json")
        data = dict(report.to_dict())
        data.update({"id": report_id, "dataset_id": dataset_id, "schema_id": schema_id})
        data["registered_at"] = _now()
        _write_atomic(
            directory / f"{report_id}.md", report.to_markdown().encode("utf-8")
        )
        _write_json(directory / f"{report_id}.json", data)
        return report_id

    def load_report(self, report_id: str) -> Dict[str, Any]:
        """Load a registered report as a dict.

        Raises:
            StoreError: If the id is unknown.
        """
        path = self.root / "reports" / f"{report_id}.json"
        if not path.exists():
            raise StoreError(f"Unknown report {report_id!r}.")
        loaded: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return loaded

    def report_markdown(self, report_id: str) -> str:
        """Return the Markdown of a registered report.

        Raises:
            StoreError: If the id is unknown.
        """
        path = self.root / "reports" / f"{report_id}.md"
        if not path.exists():
            raise StoreError(f"Unknown report {report_id!r}.")
        return path.read_text(encoding="utf-8")

    def list_reports(self) -> List[str]:
        """Return all report ids, oldest first."""
        return sorted(p.stem for p in (self.root / "reports").glob("rep_*.json"))

    # ----------------------------------------------------- experiment log
    def log_call(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        summary: Optional[Mapping[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        """Append one tool call to the experiment log.

        The log is append-only: lines are never rewritten.

        Args:
            tool: Tool name.
            arguments: Arguments the tool was called with.
            summary: Result summary (see :func:`summarize_result`).
            error: Error text if the call failed.
        """
        record = {
            "ts": _now(),
            "tool": tool,
            "arguments": _jsonable(dict(arguments)),
            "ok": error is None,
            "summary": _jsonable(dict(summary)) if summary is not None else None,
            "error": error,
            "privacy": self.privacy,
        }
        line = json.dumps(record, sort_keys=True, default=str) + "\n"
        with open(self.root / LOG_NAME, "a", encoding="utf-8") as handle:
            handle.write(line)

    def record_call(
        self,
        name: str,
        arguments: Mapping[str, Any],
        result: Optional[ToolResult],
        error: Optional[str],
    ) -> None:
        """Observer for :class:`~dmx.agent.registry.ToolRegistry`.

        Args:
            name: Tool name.
            arguments: Call arguments.
            result: The (filtered) result, or ``None`` if the call failed.
            error: Error text, or ``None`` on success.
        """
        summary = summarize_result(result) if result is not None else None
        self.log_call(name, arguments, summary, error)

    def read_log(self) -> List[Dict[str, Any]]:
        """Return the experiment log, oldest first.

        A final line cut off by a crash is skipped.
        """
        path = self.root / LOG_NAME
        if not path.exists():
            return []
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return records
