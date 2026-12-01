"""Built-in tools that every dmx-mcp server registers."""

from __future__ import annotations

import importlib.metadata
from typing import Any, Mapping

from dmx.agent.registry import Tool, ToolRegistry, ToolResult

_NO_ARGS: dict = {"type": "object", "properties": {}, "additionalProperties": False}


def dmx_version() -> str:
    """Return the installed dmx-learn version, or ``"unknown"`` from a checkout."""
    try:
        return importlib.metadata.version("dmx-learn")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _ping(_arguments: Mapping[str, Any]) -> ToolResult:
    return ToolResult(data={"ok": True})


def _version(_arguments: Mapping[str, Any]) -> ToolResult:
    return ToolResult(data={"name": "dmx-learn", "version": dmx_version()})


def register_builtin_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register ``ping`` and ``version`` on a registry.

    Args:
        registry: Registry to add the tools to.

    Returns:
        The same registry.
    """
    registry.register(
        Tool(
            name="ping",
            description="Check that the dmx server is alive. Returns {'ok': true}.",
            input_schema=_NO_ARGS,
            handler=_ping,
            returns_data=False,
        )
    )
    registry.register(
        Tool(
            name="version",
            description="Return the installed dmx-learn version.",
            input_schema=_NO_ARGS,
            handler=_version,
            returns_data=False,
        )
    )
    return registry


def default_registry() -> ToolRegistry:
    """Build a registry holding every tool shipped so far."""
    return register_builtin_tools(ToolRegistry())
