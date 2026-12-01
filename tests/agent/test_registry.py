"""Tests for the SDK-independent tool registry."""

import subprocess
import sys

import pytest

from dmx.agent import Tool, ToolError, ToolRegistry, ToolResult, default_registry

SCHEMA = {
    "type": "object",
    "properties": {"x": {"type": "integer"}},
    "required": ["x"],
    "additionalProperties": False,
}


def _tool(name="double", **kw):
    return Tool(
        name=name,
        description="Double x.",
        input_schema=SCHEMA,
        handler=lambda a: ToolResult(data={"y": 2 * a["x"]}),
        **kw,
    )


def test_register_and_call():
    reg = ToolRegistry()
    reg.register(_tool())
    assert reg.call("double", {"x": 4}).data == {"y": 8}
    assert [t.name for t in reg.tools()] == ["double"]


def test_duplicate_and_bad_schema_rejected():
    reg = ToolRegistry()
    reg.register(_tool())
    with pytest.raises(ValueError, match="already registered"):
        reg.register(_tool())
    bad = Tool("bad", "d", {"type": "array"}, lambda a: ToolResult())
    with pytest.raises(ValueError, match="object"):
        reg.register(bad)


def test_unknown_tool_missing_and_extra_arguments():
    reg = ToolRegistry()
    reg.register(_tool())
    with pytest.raises(ToolError, match="Unknown tool"):
        reg.call("nope")
    with pytest.raises(ToolError, match="missing"):
        reg.call("double", {})
    with pytest.raises(ToolError, match="unexpected"):
        reg.call("double", {"x": 1, "z": 2})


def test_handler_stdout_is_redirected(capsys):
    def noisy(args):
        print("this must not reach stdout")
        return ToolResult(data={"ok": True})

    reg = ToolRegistry()
    reg.register(Tool("noisy", "d", {"type": "object"}, noisy))
    reg.call("noisy")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "must not reach stdout" in captured.err


def test_output_filter_applies_only_to_data_tools():
    seen = []

    def flt(tool, result):
        seen.append(tool.name)
        return ToolResult(data={"filtered": True})

    reg = ToolRegistry(output_filter=flt)
    reg.register(_tool("with_data"))
    reg.register(_tool("no_data", returns_data=False))
    assert reg.call("with_data", {"x": 1}).data == {"filtered": True}
    assert reg.call("no_data", {"x": 1}).data == {"y": 2}
    assert seen == ["with_data"]


def test_every_tool_is_filtered_or_declares_no_data():
    """GP-09: tools either go through the filter or declare returns_data=False."""
    calls = []
    reg = default_registry()
    reg._output_filter = lambda tool, result: calls.append(tool.name) or result
    for tool in reg.tools():
        reg.call(tool.name)
        assert tool.returns_data == (tool.name in calls)


def test_import_agent_does_not_import_mcp_or_matplotlib():
    code = (
        "import sys, dmx.agent; "
        "assert 'mcp' not in sys.modules and 'matplotlib' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
