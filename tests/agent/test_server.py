"""Smoke tests for the dmx-mcp server over an in-process and a stdio client."""

import asyncio
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp")
# pylint: disable=wrong-import-position

from mcp import Client, StdioServerParameters  # noqa: E402

from dmx.agent.builtin import dmx_version  # noqa: E402
from dmx.agent.server import build_server  # noqa: E402


def test_in_process_list_and_call() -> None:
    async def run() -> Any:
        async with Client(build_server()) as client:
            listed = await client.list_tools()
            names = {t.name for t in listed.tools}
            ping = await client.call_tool("ping", {})
            version = await client.call_tool("version", {})
            unknown = await client.call_tool("nope", {})
            return names, ping, version, unknown

    names, ping, version, unknown = asyncio.run(run())
    assert {"ping", "version"} <= names
    assert not ping.is_error and json.loads(ping.content[0].text) == {"ok": True}
    assert version.structured_content["version"] == dmx_version()
    assert unknown.is_error


def test_dmx_mcp_process_starts_and_lists_tools(tmp_path: Path) -> None:
    """Acceptance: the installed console script starts and lists tools."""
    exe = shutil.which(
        "dmx-mcp", path=str(__import__("pathlib").Path(sys.executable).parent)
    )
    assert exe is not None, "dmx-mcp console script is not installed"

    async def run() -> Any:
        params = StdioServerParameters(
            command=exe, args=["--session-dir", str(tmp_path)]
        )
        async with Client(params) as client:
            return [t.name for t in (await client.list_tools()).tools]

    assert {"ping", "version"} <= set(asyncio.run(run()))
