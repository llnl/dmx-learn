"""The ``dmx-mcp`` stdio server.

Adapts a :class:`~dmx.agent.registry.ToolRegistry` to the official ``mcp`` SDK.
The SDK is imported inside the functions that need it (GP-07), so
``import dmx.agent`` works without the ``agent`` extra and a missing SDK fails
with an error that names the extra.

Stdout is the protocol channel: nothing here or in a tool handler may print.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
from typing import TYPE_CHECKING, Any, Optional, Sequence

from dmx.agent.builtin import default_registry, dmx_version
from dmx.agent.privacy import PRIVACY_LEVELS
from dmx.agent.privacy_filter import PrivacyFilter
from dmx.agent.registry import ToolError, ToolRegistry
from dmx.agent.store import SessionStore
from dmx.utils.optional import require_mcp

if TYPE_CHECKING:
    from mcp.server import Server

SERVER_NAME = "dmx-mcp"


def build_server(registry: Optional[ToolRegistry] = None) -> "Server[Any]":
    """Build an MCP low-level server that serves a tool registry.

    Args:
        registry: Tools to serve. Defaults to :func:`default_registry`.

    Returns:
        A server ready for ``run`` on any transport.

    Raises:
        ImportError: If the ``agent`` extra is not installed.
    """
    require_mcp("The dmx-mcp server")
    # pylint: disable=import-outside-toplevel
    import mcp_types as types
    from mcp.server import Server

    # pylint: enable=import-outside-toplevel

    reg = registry if registry is not None else default_registry()

    async def on_list_tools(_ctx: Any, _params: Any) -> Any:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=t.name,
                    description=t.description,
                    input_schema=t.input_schema,
                )
                for t in reg.tools()
            ]
        )

    async def on_call_tool(_ctx: Any, params: Any) -> Any:
        try:
            result = reg.call(params.name, params.arguments)
        except ToolError as exc:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=str(exc))],
                is_error=True,
            )
        content: list = [types.TextContent(type="text", text=json.dumps(result.data))]
        for image in result.images:
            content.append(
                types.ImageContent(
                    type="image",
                    data=base64.b64encode(image.data).decode("ascii"),
                    mime_type=image.mime_type,
                )
            )
        return types.CallToolResult(
            content=content, structured_content=result.data, is_error=False
        )

    return Server(
        SERVER_NAME,
        version=dmx_version(),
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


async def serve_stdio(registry: Optional[ToolRegistry] = None) -> None:
    """Serve tools over stdio until the client disconnects.

    Args:
        registry: Tools to serve. Defaults to :func:`default_registry`.
    """
    # pylint: disable-next=import-outside-toplevel
    from mcp.server.stdio import stdio_server

    server = build_server(registry)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream, write_stream, server.create_initialization_options()
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Console entry point for ``dmx-mcp``.

    Args:
        argv: Command-line arguments. Defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(
        prog="dmx-mcp", description="Serve dmx-learn tools over MCP on stdio."
    )
    parser.add_argument(
        "--session-dir",
        default=".dmx",
        help="session directory for datasets, models, and the log (default: .dmx)",
    )
    parser.add_argument(
        "--privacy",
        choices=PRIVACY_LEVELS,
        default=None,
        help="set the session privacy level (default: keep the stored level)",
    )
    parser.add_argument(
        "--data-root",
        action="append",
        default=None,
        help="directory load_table may read from; repeatable "
        "(default: the working directory)",
    )
    args = parser.parse_args(argv)
    store = SessionStore(args.session_dir, privacy=args.privacy)
    registry = default_registry(
        observer=store.record_call,
        privacy=PrivacyFilter(store),
        store=store,
        data_roots=args.data_root,
    )
    asyncio.run(serve_stdio(registry))


if __name__ == "__main__":
    main()
