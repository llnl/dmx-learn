"""The ``dmx`` command line: ``dmx chat <table>`` (#227).

``dmx chat`` is a thin launcher (D1). It does not talk to a model. It writes the
MCP configuration that attaches ``dmx-mcp`` to a client you already use, then
starts that client with a first message that points at your table. Supported
clients: ``claude`` (Claude Code), ``codex`` (Codex CLI), and ``mcphost`` (local
models through Ollama). Any other MCP client can use the configuration that
``--print-config`` shows.

Stdout is for the printed command or configuration only; there is no ``print``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from dmx.agent.privacy import PRIVACY_LEVELS
from dmx.utils.optional import require_mcp

SERVER_KEY = "dmx"
CLIENTS = ("claude", "codex", "mcphost")
CONFIG_NAME = "mcp_config.json"


def first_message(table: Path) -> str:
    """Return the opening message that points a client at the table."""
    return (
        f"Model the table at {table}. Use the dmx tools: load it with "
        "load_table and follow the dmx-agent-workflow skill if it is available. "
        "Profile it, agree a schema with me, fit a baseline and a primary model, "
        "and explain the result. Do not ask me to paste rows."
    )


def server_command(
    session_dir: Path, privacy: Optional[str], data_roots: Sequence[Path]
) -> List[str]:
    """Return the argv that starts ``dmx-mcp`` with the current interpreter."""
    argv = [sys.executable, "-m", "dmx.agent.server", "--session-dir", str(session_dir)]
    if privacy is not None:
        argv += ["--privacy", privacy]
    for root in data_roots:
        argv += ["--data-root", str(root)]
    return argv


def mcp_config(server: Sequence[str]) -> Dict[str, Any]:
    """Return the ``mcpServers`` configuration shared by most clients."""
    return {
        "mcpServers": {SERVER_KEY: {"command": server[0], "args": list(server[1:])}}
    }


def client_command(
    client: str, server: Sequence[str], config_path: Path, prompt: str
) -> List[str]:
    """Return the argv that starts ``client`` with the server attached.

    Args:
        client: One of :data:`CLIENTS`.
        server: Argv of the ``dmx-mcp`` server.
        config_path: Path of the written ``mcpServers`` JSON file.
        prompt: The opening message.

    Returns:
        The command to run.

    Raises:
        ValueError: If the client is unknown.
    """
    if client == "claude":
        return ["claude", prompt, "--mcp-config", str(config_path)]
    if client == "codex":
        # codex reads TOML overrides; JSON strings and lists are valid TOML
        key = f"mcp_servers.{SERVER_KEY}"
        return [
            "codex",
            "-c",
            f"{key}.command={json.dumps(server[0])}",
            "-c",
            f"{key}.args={json.dumps(list(server[1:]))}",
            prompt,
        ]
    if client == "mcphost":
        # mcphost takes no first message here; the user pastes it
        return ["mcphost", "--config", str(config_path)]
    raise ValueError(f"Unknown client {client!r}. Choose from {CLIENTS}.")


def choose_client(requested: Optional[str]) -> str:
    """Return the requested client, or the first one found on ``PATH``.

    Raises:
        SystemExit: If none is given and none is installed.
    """
    if requested is not None:
        return requested
    for name in CLIENTS:
        if shutil.which(name):
            return name
    raise SystemExit(
        f"No MCP client found on PATH (looked for {', '.join(CLIENTS)}). "
        "Install one, pass --client, or use --print-config to attach dmx-mcp "
        "to another client by hand."
    )


def resolve_roots(table: Path, roots: Optional[Sequence[str]]) -> List[Path]:
    """Return the data roots, which must contain the table."""
    if not roots:
        return [table.parent]
    resolved = [Path(r).expanduser().resolve() for r in roots]
    if not any(root == table or root in table.parents for root in resolved):
        raise SystemExit(f"{table} is not inside any --data-root.")
    return resolved


def build_parser() -> argparse.ArgumentParser:
    """Build the ``dmx`` argument parser."""
    parser = argparse.ArgumentParser(prog="dmx", description="dmx-learn command line.")
    sub = parser.add_subparsers(dest="command", required=True)
    chat = sub.add_parser(
        "chat",
        help="start an MCP client with dmx-mcp attached to a table",
        description="Start an MCP-capable client with dmx-mcp attached.",
    )
    chat.add_argument("table", help="CSV, TSV, or parquet file to model")
    chat.add_argument("--client", choices=CLIENTS, help="client to start")
    chat.add_argument("--session-dir", default=".dmx", help="session directory")
    chat.add_argument("--privacy", choices=PRIVACY_LEVELS, default=None)
    chat.add_argument(
        "--data-root",
        action="append",
        default=None,
        help="directory load_table may read; repeatable (default: the table's)",
    )
    chat.add_argument(
        "--print-config",
        action="store_true",
        help="print the MCP configuration and the command, and do not start",
    )
    chat.add_argument(
        "client_args",
        nargs="*",
        help="after --, extra arguments for the client (for example -m MODEL)",
    )
    return parser


def run_chat(args: argparse.Namespace) -> int:
    """Write the configuration and start the client."""
    table = Path(args.table).expanduser().resolve()
    if not table.is_file():
        raise SystemExit(f"Table not found: {table}")
    require_mcp("dmx chat")
    session_dir = Path(args.session_dir).expanduser().resolve()
    server = server_command(
        session_dir, args.privacy, resolve_roots(table, args.data_root)
    )
    config = mcp_config(server)
    client = choose_client(args.client)
    session_dir.mkdir(parents=True, exist_ok=True)
    config_path = session_dir / CONFIG_NAME
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    prompt = first_message(table)
    command = client_command(client, server, config_path, prompt)
    command += list(args.client_args)
    if args.print_config:
        sys.stdout.write(json.dumps(config, indent=2) + "\n")
        sys.stdout.write("command: " + " ".join(json.dumps(c) for c in command) + "\n")
        if client == "mcphost":
            sys.stdout.write(f"first message: {prompt}\n")
        return 0
    if shutil.which(command[0]) is None:
        raise SystemExit(f"{command[0]!r} is not on PATH. Try --print-config.")
    if client == "mcphost":
        sys.stderr.write(f"Paste this as your first message:\n{prompt}\n")
    return subprocess.call(command)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Console entry point for ``dmx``.

    Args:
        argv: Command-line arguments. Defaults to ``sys.argv[1:]``.

    Returns:
        The exit status.
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    # Split at ``--`` ourselves: before Python 3.12, argparse fills a ``*``
    # positional too early and rejects ``dmx chat TABLE --client X -- -m M``.
    client_args: List[str] = []
    if "--" in tokens:
        cut = tokens.index("--")
        tokens, client_args = tokens[:cut], tokens[cut + 1 :]
    args = build_parser().parse_args(tokens)
    if client_args:
        args.client_args = client_args
    if args.command == "chat":
        return run_chat(args)
    return 2  # pragma: no cover
