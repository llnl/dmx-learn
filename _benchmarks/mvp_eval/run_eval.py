#!/usr/bin/env python3
"""Run the scripted MVP conversations against a model through ``dmx-mcp`` (#228).

Each conversation in ``conversations.json`` is a fixed list of user turns. The
runner starts a fresh ``dmx-mcp`` session directory, then plays the turns to
the model one by one through the ``claude`` CLI (``claude -p``, resuming the
same session between turns), and stores:

* ``raw_turn_N.jsonl``: the ``stream-json`` events of each turn;
* ``transcript.json``: the normalized events;
* ``score.json``: the mechanical checks of :mod:`evalkit`;
* ``artifacts/``: the exported scripts and the experiment log.

The model works in a scratch directory that holds only the repository's
``.claude/skills`` and no ``CLAUDE.md``, so it sees the skills and the dmx tools
and nothing else. Only the ``Skill`` built-in tool and ``mcp__dmx__*`` are
allowed.

Usage (from the repository root, with the ``agent`` extra installed)::

    python _benchmarks/mvp_eval/run_eval.py --model haiku
    python _benchmarks/mvp_eval/run_eval.py --conversation malware --budget 1
    python _benchmarks/mvp_eval/run_eval.py --score-only results/<run>/<id>

A local open-weight model is not supported yet (see TD-42 in the tech-debt
tracker): the ``claude`` CLI is the only runner.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))

import evalkit  # noqa: E402  # pylint: disable=wrong-import-position

TURN_TIMEOUT_S = 1800


def load_conversations() -> Dict[str, Any]:
    """Read ``conversations.json``."""
    return json.loads((HERE / "conversations.json").read_text(encoding="utf-8"))


def workspace(run: Path) -> Path:
    """Create the scratch directory the model runs in."""
    work = run / "work"
    work.mkdir(parents=True, exist_ok=True)
    skills = REPO / ".claude" / "skills"
    if skills.is_dir() and not (work / ".claude" / "skills").exists():
        shutil.copytree(skills, work / ".claude" / "skills")
    return work


def write_mcp_config(run: Path, privacy: str) -> Path:
    """Write the ``mcpServers`` file that attaches a fresh ``dmx-mcp``."""
    args = [
        "-m",
        "dmx.agent.server",
        "--session-dir",
        str(run / "session"),
        "--privacy",
        privacy,
        "--data-root",
        str(REPO / "data"),
    ]
    path = run / "mcp.json"
    path.write_text(
        json.dumps({"mcpServers": {"dmx": {"command": sys.executable, "args": args}}}),
        encoding="utf-8",
    )
    return path


def claude_command(
    model: str,
    mcp: Path,
    budget: float,
    resume: Optional[str],
    setting_sources: str = "user,project",
    extra: Optional[List[str]] = None,
) -> List[str]:
    """Return the ``claude`` argv for one turn. The prompt goes on stdin."""
    cmd = [
        "claude",
        "-p",
        "--model",
        model,
        "--mcp-config",
        str(mcp),
        "--strict-mcp-config",
        "--setting-sources",
        setting_sources,
        "--tools",
        "Skill",
        "--allowedTools",
        "Skill,mcp__dmx__*",
        "--permission-mode",
        "dontAsk",
        "--output-format",
        "stream-json",
        "--verbose",
        "--max-budget-usd",
        str(budget),
    ]
    if resume:
        cmd += ["--resume", resume]
    return cmd + list(extra or [])


class RunFailed(RuntimeError):
    """The model could not run (authentication, model access, or the CLI)."""


def wrong_model(parsed: Dict[str, Any], requested: str) -> Optional[str]:
    """Return a message if a Haiku run was served by another model.

    The user's environment may set ``ANTHROPIC_MODEL`` to a larger model; the
    ``--model`` flag should win, and this stops the run if it did not, because
    the evaluation is meant to run on the cheapest model.
    """
    if "haiku" not in requested.lower():
        return None
    served = [m for m in parsed.get("models", []) if m]
    bad = [m for m in served if "haiku" not in m.lower()]
    return f"asked for {requested} but the session ran {bad}" if bad else None


def api_failure(parsed: Dict[str, Any], lines: List[str]) -> Optional[str]:
    """Return a message if the API rejected the turn, else ``None``.

    A turn that never reached the model has no tool calls and no cost; scoring
    it would only report ``completed=False`` and hide the cause.
    """
    for line in lines:
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if item.get("type") == "system" and item.get("subtype") == "api_retry":
            reason = item.get("error", "unknown error")
            status = item.get("error_status")
            result = parsed["results"][-1].get("result") if parsed["results"] else ""
            return f"API error {status} ({reason}). {str(result)[:300]}"
    return None


def run_conversation(
    conv: Dict[str, Any],
    model: str,
    out: Path,
    budget: float,
    setting_sources: str = "user,project",
    extra: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Play one conversation and return its score."""
    run = out / conv["id"]
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    work = workspace(run)
    mcp = write_mcp_config(run, conv["privacy"])
    path = str(REPO / conv["dataset"])
    session_id: Optional[str] = None
    lines: List[str] = []
    for number, turn in enumerate(conv["turns"], start=1):
        prompt = turn.replace("{path}", path)
        done = subprocess.run(
            claude_command(model, mcp, budget, session_id, setting_sources, extra),
            input=prompt,
            capture_output=True,
            text=True,
            cwd=work,
            env={**os.environ, "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"},
            timeout=TURN_TIMEOUT_S,
            check=False,
        )
        (run / f"raw_turn_{number}.jsonl").write_text(done.stdout, encoding="utf-8")
        if done.stderr.strip():
            (run / f"stderr_turn_{number}.txt").write_text(
                done.stderr, encoding="utf-8"
            )
        lines += done.stdout.splitlines()
        parsed = evalkit.parse_stream(done.stdout.splitlines())
        failure = api_failure(parsed, done.stdout.splitlines()) or wrong_model(
            parsed, model
        )
        if failure:
            raise RunFailed(failure)
        if parsed["results"]:
            session_id = parsed["results"][-1]["session_id"] or session_id
        if done.returncode != 0 or not parsed["results"]:
            break
    return finish(conv, run, lines)


def redact(text: str, repo: Path = REPO, home: Path = Path.home()) -> str:
    """Replace local paths with placeholders so results can be committed.

    The repository root becomes ``<repo>``, Claude Code's per-project folder
    name (the path with ``-`` for ``/``) becomes ``<claude-project>``, and any
    other path under the home directory becomes ``<home>``.
    """
    encoded = str(repo).replace("/", "-").replace("_", "-")
    text = text.replace(str(repo), "<repo>").replace(str(repo.resolve()), "<repo>")
    text = text.replace(encoded, "<claude-project>")
    return text.replace(str(home), "<home>").replace(home.name, "<user>")


def redact_run(run: Path) -> None:
    """Redact the stored text files of one conversation in place."""
    names = ["transcript.json", "score.json"]
    files = [run / n for n in names]
    files += list(run.glob("raw_turn_*.jsonl")) + list(run.glob("stderr_turn_*.txt"))
    files += list((run / "artifacts").glob("*"))
    for path in files:
        if path.is_file():
            path.write_text(redact(path.read_text(encoding="utf-8")), encoding="utf-8")


def finish(conv: Dict[str, Any], run: Path, lines: List[str]) -> Dict[str, Any]:
    """Normalize the transcript, score it, and keep the artifacts."""
    transcript = evalkit.parse_stream(lines)
    (run / "transcript.json").write_text(
        json.dumps(transcript, indent=1) + "\n", encoding="utf-8"
    )
    score = evalkit.score_run(conv, transcript, run / "session", REPO)
    previous = run / "score.json"
    if previous.exists():  # keep a person's manual scores when re-scoring
        score["manual"] = json.loads(previous.read_text(encoding="utf-8"))["manual"]
    (run / "score.json").write_text(
        json.dumps(score, indent=1) + "\n", encoding="utf-8"
    )
    artifacts = run / "artifacts"
    artifacts.mkdir(exist_ok=True)
    session = run / "session"
    for script in (session / "exports").glob("*.py"):
        shutil.copy(script, artifacts / script.name)
    log = session / "experiment_log.jsonl"
    if log.exists():
        shutil.copy(log, artifacts / log.name)
    redact_run(run)  # after scoring: the export check needs the real paths
    return json.loads((run / "score.json").read_text(encoding="utf-8"))


def main(argv: Optional[List[str]] = None) -> int:
    """Run or re-score conversations."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument(
        "--model",
        default="haiku",
        help="model alias or id; the default alias resolves to your provider's Haiku",
    )
    parser.add_argument("--conversation", default="all")
    parser.add_argument("--budget", type=float, default=None, help="USD cap per turn")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--setting-sources",
        default="user,project",
        help="Claude Code settings to load. 'user' carries a Bedrock or Vertex "
        "provider configured in your user settings; use 'project' to drop it",
    )
    parser.add_argument(
        "--claude-arg",
        action="append",
        default=None,
        help="extra argument passed to claude; repeatable",
    )
    parser.add_argument("--score-only", type=Path, default=None, help="re-score a run")
    args = parser.parse_args(argv)
    config = load_conversations()
    by_id = {c["id"]: c for c in config["conversations"]}
    if args.score_only is not None:
        run = args.score_only
        lines = [
            line
            for raw in sorted(run.glob("raw_turn_*.jsonl"))
            for line in raw.read_text(encoding="utf-8").splitlines()
        ]
        score = finish(by_id[run.name], run, lines)
        sys.stdout.write(json.dumps(score, indent=1) + "\n")
        return 0
    if shutil.which("claude") is None:
        sys.stderr.write("The claude CLI is not on PATH.\n")
        return 2
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or HERE / "results" / f"{stamp}_{args.model}"
    chosen = list(by_id) if args.conversation == "all" else [args.conversation]
    budget = args.budget if args.budget is not None else config["turn_budget_usd"]
    scores = []
    for name in chosen:
        try:
            score = run_conversation(
                by_id[name],
                args.model,
                out,
                budget,
                args.setting_sources,
                args.claude_arg,
            )
        except RunFailed as exc:
            sys.stderr.write(f"{name}: the model could not run: {exc}\n")
            return 2
        scores.append(score)
        sys.stdout.write(
            f"{name}: completed={score['completed']} cost=${score['cost_usd']:.2f}\n"
        )
    (out / "summary.json").write_text(
        json.dumps({"model": args.model, "scores": scores}, indent=1) + "\n",
        encoding="utf-8",
    )
    return 0 if all(s["completed"] for s in scores) else 1


if __name__ == "__main__":
    sys.exit(main())
