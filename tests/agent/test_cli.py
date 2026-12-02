"""Tests for the ``dmx chat`` launcher (#227)."""

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, List

import pytest

pytest.importorskip("mcp")
# pylint: disable=wrong-import-position

from mcp import Client, StdioServerParameters  # noqa: E402

from dmx.agent import cli  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MALWARE = ROOT / "data" / "malware" / "malware_conditional_train.csv"


@pytest.fixture(name="table")
def fixture_table(tmp_path: Path) -> Any:
    path = tmp_path / "data" / "t.csv"
    path.parent.mkdir()
    path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    return path


@pytest.fixture(name="calls")
def fixture_calls(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Record the command the launcher would run instead of running it."""
    calls: List[List[str]] = []

    def fake_call(cmd: List[str]) -> int:
        calls.append(cmd)
        return 0

    monkeypatch.setattr(subprocess, "call", fake_call)
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    return calls


def run(table: Any, tmp_path: Path, *extra: Any) -> Any:
    return cli.main(["chat", str(table), "--session-dir", str(tmp_path / "s"), *extra])


def test_claude_command_attaches_the_server_through_a_config_file(
    table: Any, tmp_path: Path, calls: Any
) -> None:
    assert run(table, tmp_path, "--client", "claude") == 0
    (cmd,) = calls
    assert cmd[0] == "claude" and cmd[2] == "--mcp-config"
    assert str(table.resolve()) in cmd[1] and "load_table" in cmd[1]
    config = json.loads(Path(cmd[3]).read_text(encoding="utf-8"))
    server = config["mcpServers"]["dmx"]
    assert server["command"] == sys.executable
    assert server["args"][:2] == ["-m", "dmx.agent.server"]
    assert server["args"][server["args"].index("--data-root") + 1] == str(
        table.resolve().parent
    )
    assert "--privacy" not in server["args"]


def test_codex_command_uses_toml_overrides(
    table: Any, tmp_path: Path, calls: Any
) -> None:
    assert run(table, tmp_path, "--client", "codex", "--privacy", "aliased") == 0
    (cmd,) = calls
    assert cmd[0] == "codex" and cmd[1] == cmd[3] == "-c"
    assert cmd[2] == f"mcp_servers.dmx.command={json.dumps(sys.executable)}"
    args = json.loads(cmd[4].split("=", 1)[1])
    assert args[:2] == ["-m", "dmx.agent.server"] and "aliased" in args
    assert str(table.resolve()) in cmd[5]


def test_mcphost_gets_a_config_and_extra_client_args(
    table: Any, tmp_path: Path, calls: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    run(table, tmp_path, "--client", "mcphost", "--", "-m", "ollama:qwen2.5")
    (cmd,) = calls
    assert cmd[:2] == ["mcphost", "--config"] and cmd[-2:] == ["-m", "ollama:qwen2.5"]
    assert "Paste this as your first message" in capsys.readouterr().err


def test_default_client_is_the_first_one_installed(
    table: Any, tmp_path: Path, calls: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        shutil, "which", lambda name: "/bin/codex" if name == "codex" else None
    )
    run(table, tmp_path)
    assert calls[0][0] == "codex"


def test_no_client_installed_explains_what_to_do(
    table: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="--print-config"):
        run(table, tmp_path)


def test_print_config_shows_the_config_and_starts_nothing(
    table: Any, tmp_path: Path, calls: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(table, tmp_path, "--client", "claude", "--print-config") == 0
    out = capsys.readouterr().out
    assert calls == [] and '"mcpServers"' in out and "command:" in out


def test_missing_table_and_table_outside_data_root_are_errors(
    table: Any, tmp_path: Path, calls: Any
) -> None:
    with pytest.raises(SystemExit, match="not found"):
        run(tmp_path / "nope.csv", tmp_path, "--client", "claude")
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(SystemExit, match="not inside"):
        run(table, tmp_path, "--client", "claude", "--data-root", str(other))
    assert calls == []


def test_client_not_on_path_is_an_error(
    table: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="not on PATH"):
        run(table, tmp_path, "--client", "claude")


def test_unknown_client_is_rejected() -> None:
    with pytest.raises(ValueError):
        cli.client_command("emacs", ["x"], Path("c.json"), "hi")


def test_the_written_config_starts_a_server_that_loads_the_table(
    tmp_path: Path, calls: Any
) -> None:
    """The configuration a client would read really attaches a working server."""
    run(MALWARE, tmp_path, "--client", "claude")
    server = json.loads(Path(calls[0][3]).read_text(encoding="utf-8"))["mcpServers"][
        "dmx"
    ]

    async def go() -> Any:
        params = StdioServerParameters(command=server["command"], args=server["args"])
        async with Client(params) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            loaded = await client.call_tool("load_table", {"path": str(MALWARE)})
            return names, loaded

    names, loaded = asyncio.run(go())
    assert "fit_model" in names and not loaded.is_error
    assert loaded.structured_content["n_rows"] == 2706


def test_dmx_console_script_is_installed() -> None:
    exe = shutil.which("dmx", path=str(Path(sys.executable).parent))
    if exe is None:
        pytest.skip("run `poetry install` to register the dmx console script")
    out = subprocess.run(
        [exe, "chat", "--help"], capture_output=True, text=True, check=True
    )
    assert "dmx-mcp" in out.stdout
