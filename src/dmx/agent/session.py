"""``Session``: call the dmx agent tools directly from Python or Jupyter (#227).

A :class:`Session` is the same tool layer that ``dmx-mcp`` serves, with no MCP
client in between. It opens a session directory, applies the same privacy
filter, and logs every call, so a notebook run and an agent run leave the same
record. It needs no optional extra, except matplotlib for the plot tools.

Example:
    >>> from dmx.agent import Session
    >>> s = Session(".dmx")  # doctest: +SKIP
    >>> ds = s.load_table(path="data.csv")["dataset_id"]  # doctest: +SKIP
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from dmx.agent.builtin import default_registry
from dmx.agent.privacy_filter import PrivacyFilter
from dmx.agent.registry import ToolResult
from dmx.agent.store import SessionStore


class Session:
    """A session directory plus the tool registry that works on it.

    Every tool is callable by name, either as ``session.call("fit_model", ...)``
    or as a method, ``session.fit_model(...)``. Both take the tool's arguments
    as keywords and return the tool's data dictionary. A bad call raises
    :class:`~dmx.agent.registry.ToolError`, exactly as an MCP client would see
    an error result.

    Attributes:
        store: The :class:`~dmx.agent.store.SessionStore` behind the session.
        registry: The tool registry. Its output filter is the privacy filter.
        last: The full :class:`~dmx.agent.registry.ToolResult` of the latest
            call, including any images.
    """

    def __init__(
        self,
        session_dir: Union[str, "os.PathLike[str]"] = ".dmx",
        privacy: Optional[str] = None,
        data_roots: Optional[Sequence[Union[str, Path]]] = None,
    ) -> None:
        """Open or create a session.

        Args:
            session_dir: Session directory. An existing one is reopened with
                its datasets, schemas, models, and log.
            privacy: ``summaries``, ``aliased``, or ``full``. ``None`` keeps
                the level stored in the session (default ``summaries``), so a
                notebook is safe to share unless you opt in to ``full``.
            data_roots: Directories ``load_table`` may read from. Default: the
                working directory.
        """
        self.store = SessionStore(session_dir, privacy=privacy)
        self.registry = default_registry(
            observer=self.store.record_call,
            privacy=PrivacyFilter(self.store),
            store=self.store,
            data_roots=data_roots,
        )
        self.last: Optional[ToolResult] = None

    @property
    def privacy(self) -> str:
        """The current privacy level."""
        return self.store.privacy

    @privacy.setter
    def privacy(self, level: str) -> None:
        self.store.set_privacy(level)

    def tools(self) -> List[str]:
        """Return the names of the available tools."""
        return [tool.name for tool in self.registry.tools()]

    def call(self, name: str, **arguments: Any) -> Dict[str, Any]:
        """Run a tool.

        Args:
            name: Tool name, for example ``"fit_model"``.
            **arguments: The tool's arguments.

        Returns:
            The tool's (privacy-filtered) data dictionary.

        Raises:
            ToolError: If the tool is unknown or the arguments are invalid.
        """
        self.last = self.registry.call(name, arguments)
        return self.last.data

    def __getattr__(self, name: str) -> Callable[..., Dict[str, Any]]:
        """Expose each tool as a method, so ``session.ping()`` works."""
        if not name.startswith("_") and "registry" in self.__dict__:
            if name in self.tools():
                return lambda **arguments: self.call(name, **arguments)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def __dir__(self) -> List[str]:
        """List the tools next to the ordinary attributes."""
        return sorted(set(super().__dir__()) | set(self.tools()))

    def show(self, result: Optional[ToolResult] = None) -> None:
        """Draw the images of a result in Jupyter.

        Each image is passed to ``IPython.display.display``, so call this
        anywhere in a cell; it does not need to be the last expression. The
        same PNG is also saved under ``plots/`` in the session directory.

        Args:
            result: A tool result. Default: the latest call.

        Raises:
            ImportError: If IPython is not installed.
        """
        try:
            display_module = importlib.import_module("IPython.display")
        except ImportError as exc:
            raise ImportError(
                "Session.show needs IPython. Install it with `pip install ipython`, "
                "or open the PNG whose path the tool result reports."
            ) from exc
        source = result if result is not None else self.last
        for image in source.images if source is not None else []:
            display_module.display(display_module.Image(data=image.data))

    def __repr__(self) -> str:
        """Show where the session lives and its privacy level."""
        return f"Session({str(self.store.root)!r}, privacy={self.privacy!r})"
