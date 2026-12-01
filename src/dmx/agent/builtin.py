"""Built-in tools that every dmx-mcp server registers."""

from __future__ import annotations

import importlib.metadata
from typing import TYPE_CHECKING, Any, Mapping, Optional

from dmx.agent.registry import CallObserver, Tool, ToolRegistry, ToolResult

if TYPE_CHECKING:
    from dmx.agent.privacy_filter import PrivacyFilter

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


def default_registry(
    observer: Optional[CallObserver] = None,
    privacy: Optional["PrivacyFilter"] = None,
) -> ToolRegistry:
    """Build a registry holding every tool shipped so far.

    Args:
        observer: Optional per-call observer, for example
            :meth:`dmx.agent.store.SessionStore.record_call`.
        privacy: Optional privacy filter. It becomes the registry's output
            filter and error filter. ``dmx-mcp`` always passes one.

    Returns:
        The registry.
    """
    if privacy is None:
        return register_builtin_tools(ToolRegistry(observer=observer))
    return register_builtin_tools(
        ToolRegistry(
            output_filter=privacy, observer=observer, error_filter=privacy.text
        )
    )
