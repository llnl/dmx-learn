"""Tool registry for the dmx expert agent.

A :class:`Tool` has a name, a JSON input schema, and a deterministic handler
that returns JSON-compatible data (and optionally images). The registry knows
nothing about MCP: :mod:`dmx.agent.server` adapts it to the protocol, and
:class:`dmx.agent.registry.ToolRegistry` can also be called directly from
Python. Importing this module never imports ``mcp`` or ``matplotlib``.

Handlers must not write to stdout, which is the MCP protocol channel on the
stdio transport. :meth:`ToolRegistry.call` redirects anything a handler
prints to stderr as a guard, but handlers should report progress through
``progress_callback`` and logging instead of ``print``.
"""

from __future__ import annotations

import contextlib
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional


class ToolError(Exception):
    """Raised for an unknown tool or invalid tool arguments."""


@dataclass(frozen=True)
class ImageContent:
    """A PNG image returned by a tool.

    Attributes:
        data: Raw PNG bytes.
        mime_type: MIME type of ``data``.
        path: Optional path where the image was also saved.
    """

    data: bytes
    mime_type: str = "image/png"
    path: Optional[str] = None


@dataclass(frozen=True)
class ToolResult:
    """The result of a tool call.

    Attributes:
        data: JSON-compatible dictionary of results.
        images: Images to return alongside ``data``.
    """

    data: Dict[str, Any] = field(default_factory=dict)
    images: List[ImageContent] = field(default_factory=list)


ToolHandler = Callable[[Mapping[str, Any]], ToolResult]
OutputFilter = Callable[["Tool", ToolResult], ToolResult]
CallObserver = Callable[
    [str, Mapping[str, Any], Optional[ToolResult], Optional[str]], None
]


@dataclass(frozen=True)
class Tool:
    """A deterministic agent tool.

    Attributes:
        name: Unique tool name, for example ``"ping"``.
        description: What the tool does, shown to the LLM.
        input_schema: JSON Schema (an ``object`` schema) for the arguments.
        handler: Function from validated arguments to a :class:`ToolResult`.
        returns_data: ``False`` only for tools that return no dataset-derived
            values (for example ``ping``). Every other tool's output passes
            through the registry's output filter (GP-09, decision D8).
    """

    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: ToolHandler
    returns_data: bool = True


def _identity_filter(_tool: Tool, result: ToolResult) -> ToolResult:
    """Pass a result through unchanged (no privacy filter configured)."""
    return result


class ToolRegistry:
    """A named collection of tools with one output filter.

    Args:
        output_filter: Applied to the result of every tool that has
            ``returns_data=True``. The privacy filter plugs in here
            (:class:`dmx.agent.privacy_filter.PrivacyFilter`).
        observer: Called once per :meth:`call` with ``(name, arguments,
            result, error)``, after filtering, whether the call succeeded
            (``error`` is ``None``) or raised (``result`` is ``None``). The
            session experiment log plugs in here.
        error_filter: If given, applied to the message of every exception a
            call raises. The exception is re-raised as a :class:`ToolError`
            with the filtered message, so errors cannot leak raw values.
        argument_resolver: If given, maps the (schema-checked) arguments of a
            call to the arguments the handler sees. At the ``aliased`` privacy
            level it turns the tokens the LLM read back into real names. The
            observer still receives the arguments as the client sent them.
    """

    def __init__(
        self,
        output_filter: OutputFilter = _identity_filter,
        observer: Optional[CallObserver] = None,
        error_filter: Optional[Callable[[str], str]] = None,
        argument_resolver: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        """Create an empty registry."""
        self._tools: Dict[str, Tool] = {}
        self._output_filter = output_filter
        self._observer = observer
        self._error_filter = error_filter
        self._argument_resolver = argument_resolver

    def register(self, tool: Tool) -> Tool:
        """Add a tool.

        Args:
            tool: The tool to register.

        Returns:
            The registered tool.

        Raises:
            ValueError: If the name is already registered or the input schema
                is not an ``object`` schema.
        """
        if tool.name in self._tools:
            raise ValueError(f"Tool {tool.name!r} is already registered.")
        if tool.input_schema.get("type") != "object":
            raise ValueError(
                f"Tool {tool.name!r} input_schema must have type 'object'."
            )
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool:
        """Return a tool by name.

        Args:
            name: Registered tool name.

        Returns:
            The tool.

        Raises:
            ToolError: If no tool has that name.
        """
        try:
            return self._tools[name]
        except KeyError:
            raise ToolError(f"Unknown tool {name!r}.") from None

    def tools(self) -> List[Tool]:
        """Return the registered tools sorted by name."""
        return [self._tools[name] for name in sorted(self._tools)]

    def call(
        self, name: str, arguments: Optional[Mapping[str, Any]] = None
    ) -> ToolResult:
        """Run a tool.

        Stdout writes made by the handler are redirected to stderr.

        Args:
            name: Registered tool name.
            arguments: Tool arguments. ``None`` means no arguments.

        Returns:
            The (filtered) tool result.

        Raises:
            ToolError: If the tool is unknown or the arguments are invalid.
        """
        args = dict(arguments or {})
        try:
            tool = self.get(name)
            _check_arguments(tool, args)
            handler_args = args
            if self._argument_resolver is not None:
                handler_args = self._argument_resolver(args)
            with contextlib.redirect_stdout(sys.stderr):
                result = tool.handler(handler_args)
            if tool.returns_data:
                result = self._output_filter(tool, result)
        except Exception as exc:
            if self._error_filter is not None:
                kind = "" if isinstance(exc, ToolError) else f"{type(exc).__name__}: "
                safe = ToolError(self._error_filter(f"{kind}{exc}"))
                if self._observer is not None:
                    self._observer(name, args, None, f"ToolError: {safe}")
                raise safe from None
            if self._observer is not None:
                self._observer(name, args, None, f"{type(exc).__name__}: {exc}")
            raise
        if self._observer is not None:
            self._observer(name, args, result, None)
        return result


def _check_arguments(tool: Tool, args: Mapping[str, Any]) -> None:
    """Check required and unexpected argument names against the schema.

    Types and ranges are validated by the MCP SDK on the server path; this
    keeps direct Python calls from silently ignoring typos.
    """
    schema = tool.input_schema
    missing = [k for k in schema.get("required", []) if k not in args]
    if missing:
        raise ToolError(f"Tool {tool.name!r} is missing arguments: {missing}.")
    if schema.get("additionalProperties") is False:
        allowed = set(schema.get("properties", {}))
        extra = sorted(set(args) - allowed)
        if extra:
            raise ToolError(f"Tool {tool.name!r} got unexpected arguments: {extra}.")
