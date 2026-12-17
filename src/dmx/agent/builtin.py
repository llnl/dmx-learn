"""Built-in tools that every dmx-mcp server registers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Union

from dmx.agent.registry import CallObserver, Tool, ToolRegistry, ToolResult
from dmx.agent.version import dmx_version

if TYPE_CHECKING:
    from dmx.agent.privacy_filter import PrivacyFilter
    from dmx.agent.store import SessionStore

_NO_ARGS: dict = {"type": "object", "properties": {}, "additionalProperties": False}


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
    store: Optional["SessionStore"] = None,
    data_roots: Optional[Sequence[Union[str, Path]]] = None,
) -> ToolRegistry:
    """Build a registry holding every tool shipped so far.

    Args:
        observer: Optional per-call observer, for example
            :meth:`dmx.agent.store.SessionStore.record_call`.
        privacy: Optional privacy filter. It becomes the registry's output
            filter, error filter, and argument resolver. ``dmx-mcp`` always
            passes one.
        store: Optional session. With a store the data tools (``load_table``,
            ``profile_table``, ``propose_schema``, ``update_schema``) and the
            fit tools (``fit_model``, ``auto_model``, ``compare_models``) and the
            exploration tools (``embed``, ``cluster_summary``,
            ``search_depth``) and ``export_code`` and the search tools
            (``run_structure_search``, ``diagnose_model``, ``propose_moves``,
            ``residual_dependence``) are registered too.
        data_roots: Directories ``load_table`` may read from (default: the
            working directory). Used only with ``store``.

    Returns:
        The registry.
    """
    if privacy is None:
        registry = ToolRegistry(observer=observer)
    else:
        registry = ToolRegistry(
            output_filter=privacy,
            observer=observer,
            error_filter=privacy.text,
            argument_resolver=privacy.resolve_arguments,
        )
    register_builtin_tools(registry)
    if store is not None:
        # pylint: disable-next=import-outside-toplevel
        from dmx.agent.data_tools import register_data_tools  # slow import

        register_data_tools(registry, store, data_roots)
        # pylint: disable-next=import-outside-toplevel
        from dmx.agent.fit_tools import register_fit_tools  # slow import

        register_fit_tools(registry, store)
        # pylint: disable-next=import-outside-toplevel
        from dmx.agent.explore_tools import register_explore_tools  # slow import

        register_explore_tools(
            registry, store, None if privacy is None else privacy.label
        )
        # pylint: disable-next=import-outside-toplevel
        from dmx.agent.export_tools import register_export_tools  # slow import

        register_export_tools(registry, store)
        # pylint: disable-next=import-outside-toplevel
        from dmx.agent.search_tools import register_search_tools  # slow import

        register_search_tools(
            registry, store, None if privacy is None else privacy.label
        )
    return registry
