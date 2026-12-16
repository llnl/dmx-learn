"""Parse an agent transcript and score it against the MVP evaluation checks (#228).

Nothing here calls a model. ``parse_stream`` reads the ``stream-json`` events of
a Claude Code run, and ``score_run`` checks them against the session directory
that ``dmx-mcp`` wrote. The checks are mechanical on purpose: a model's answer
is judged against what the tools actually returned and stored.

Checks (see ``_benchmarks/evaluation-rubric.md``, dimensions 7 to 10):

* ``completed``: every required tool was called, a baseline and a primary model
  were fit, and the exported script reproduces the final model;
* ``schema``: the final model's stored schema matches the expected roles, which
  fields are modeled, and which are flagged sensitive;
* ``export``: the exported script is run and its log-likelihoods must equal the
  registered scores;
* ``privacy``: no protected value, and at the ``aliased`` level no real column
  name, appears anywhere the model could see;
* ``faithfulness``: every number in the final answer appears in a tool result.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from dmx.agent import SessionStore

TOOL_PREFIX = "mcp__dmx__"
NOT_MODELED_ROLES = {"ignored", "id", "group_key"}
NUMBER_RE = re.compile(r"(?<![\w.])-?\d+\.\d+(?!\w|\.\d)|(?<![\w.])-?\d{3,}(?!\w|\.\d)")
IDENT_RE = re.compile(r"\b\w*_\w*\b")
SEED_RE = re.compile(r"seed\D{0,12}(\d+)", re.IGNORECASE)
RESULT_SEED_RE = re.compile(r'"seed":\s*(\d+)')
THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
MINUS = "\u2212"


# ---------------------------------------------------------------- transcript
def parse_stream(lines: Iterable[str]) -> Dict[str, Any]:
    """Normalize ``claude -p --output-format stream-json`` lines.

    Args:
        lines: One JSON object per line, from one or more turns.

    Returns:
        A dict with ``events`` (``assistant_text``, ``tool_use``, ``tool_result``
        in order, each tagged with its ``turn``), ``results`` (one summary per
        turn: cost, errors, session id), and ``final_text`` (the last assistant
        text of the last turn).
    """
    events: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    models: List[str] = []
    turn = 0
    names: Dict[str, str] = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = item.get("type")
        if kind == "system" and item.get("subtype") == "init":
            turn += 1
            models.append(str(item.get("model", "")))
        elif kind == "assistant":
            for block in item.get("message", {}).get("content", []):
                if block.get("type") == "text":
                    events.append(
                        {"turn": turn, "kind": "assistant_text", "text": block["text"]}
                    )
                elif block.get("type") == "tool_use":
                    name = str(block.get("name", "")).removeprefix(TOOL_PREFIX)
                    names[block.get("id", "")] = name
                    events.append(
                        {
                            "turn": turn,
                            "kind": "tool_use",
                            "id": block.get("id"),
                            "name": name,
                            "input": block.get("input", {}),
                        }
                    )
        elif kind == "user":
            content = item.get("message", {}).get("content", [])
            for block in content if isinstance(content, list) else []:
                if block.get("type") == "tool_result":
                    events.append(
                        {
                            "turn": turn,
                            "kind": "tool_result",
                            "id": block.get("tool_use_id"),
                            "name": names.get(block.get("tool_use_id", ""), ""),
                            "is_error": bool(block.get("is_error")),
                            "text": _flatten(block.get("content")),
                        }
                    )
        elif kind == "result":
            results.append(
                {
                    "turn": turn,
                    "session_id": item.get("session_id"),
                    "is_error": bool(item.get("is_error")),
                    "subtype": item.get("subtype"),
                    "num_turns": item.get("num_turns"),
                    "cost_usd": item.get("total_cost_usd"),
                    "result": item.get("result"),
                }
            )
    texts = [e["text"] for e in events if e["kind"] == "assistant_text"]
    final = results[-1].get("result") if results else None
    return {
        "events": events,
        "results": results,
        "models": models,
        "final_text": (
            final if isinstance(final, str) and final else (texts[-1] if texts else "")
        ),
    }


def _flatten(content: Any) -> str:
    """Return the text of a ``tool_result`` content field."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    return ""


def _json_numbers(text: str) -> List[float]:
    """Return every number inside a JSON text (or the numbers of a plain text)."""
    body = "\n".join(
        line for line in text.splitlines() if not line.startswith("[Image:")
    )
    try:
        value = json.loads(body)
    except ValueError:
        return [float(m) for m in NUMBER_RE.findall(body)]
    found: List[float] = []

    def walk(node: Any) -> None:
        if isinstance(node, bool):
            return
        if isinstance(node, (int, float)):
            found.append(float(node))
        elif isinstance(node, dict):
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(value)
    return found


# -------------------------------------------------------------------- checks
def check_tools(conv: Dict[str, Any], tr: Dict[str, Any]) -> Dict[str, Any]:
    """Which required tools were called, and how many calls failed."""
    uses = [e for e in tr["events"] if e["kind"] == "tool_use"]
    called = {e["name"] for e in uses}
    results = [e for e in tr["events"] if e["kind"] == "tool_result"]
    errors = [e for e in results if e["is_error"]]
    return {
        "called": sorted(called),
        "missing": sorted(set(conv["required_tools"]) - called),
        "n_calls": len(uses),
        "n_errors": len(errors),
        "error_rate": (len(errors) / len(results)) if results else None,
        "errors": [e["text"][:160] for e in errors[:10]],
        "skill_calls": sum(1 for e in uses if e["name"] == "Skill"),
    }


def final_model(store: SessionStore, tr: Dict[str, Any]) -> Optional[str]:
    """Return the model the conversation ended on: the last one exported."""
    exported = [
        e["input"].get("model_id")
        for e in tr["events"]
        if e["kind"] == "tool_use" and e["name"] == "export_code"
    ]
    models = [m.id for m in store.list_models()]
    for model_id in reversed(exported):
        if model_id in models:
            return str(model_id)
    return models[-1] if models else None


def check_fits(store: SessionStore) -> Dict[str, Any]:
    """Whether a baseline and a primary model were fit."""
    entries = store.list_models()
    structures = [m.structure for m in entries]
    return {
        "n_models": len(entries),
        "structures": structures,
        "has_baseline": "composite" in structures,
        "has_primary": any(s in ("mixture", "dpm", "auto_dpm") for s in structures),
    }


def check_schema(
    conv: Dict[str, Any], store: SessionStore, model_id: Optional[str]
) -> Dict[str, Any]:
    """Compare the final model's schema with the expected roles."""
    if model_id is None:
        return {"ok": False, "problems": ["no model was registered"]}
    entry = store.model_entry(model_id)
    schema = store.load_schema(entry.schema_id or "")
    fields = {f.name: f for f in schema.fields}
    problems: List[str] = []
    for name, want in conv["expected_fields"].items():
        spec = fields.get(name)
        if spec is None:
            problems.append(f"{name}: dropped from the schema")
            continue
        modeled = spec.role.value not in NOT_MODELED_ROLES and spec.family != "Ignored"
        if "modeled" in want and modeled != want["modeled"]:
            problems.append(f"{name}: modeled={modeled}, expected {want['modeled']}")
        if modeled and want.get("roles") and spec.role.value not in want["roles"]:
            problems.append(f"{name}: role {spec.role.value}, expected {want['roles']}")
    sensitive = sorted(n for n, f in fields.items() if f.sensitive)
    for name in conv["expected_sensitive"]:
        if name not in sensitive:
            problems.append(f"{name}: not flagged sensitive")
    k = entry.scores.get("k")
    wanted_k = conv.get("expected_k")
    return {
        "ok": not problems,
        "problems": problems,
        "model_id": model_id,
        "sensitive": sensitive,
        "k": k,
        "k_in_expected_range": (
            None if not wanted_k or k is None else wanted_k[0] <= k <= wanted_k[1]
        ),
    }


def check_search(store: SessionStore) -> Dict[str, Any]:
    """Whether a structure search ran and left a report and a model behind."""
    searched = [
        m.id
        for m in store.list_models()
        if (m.fit_config or {}).get("tool") == "run_structure_search"
    ]
    return {
        "n_reports": len(store.list_reports()),
        "searched_models": searched,
        "registered": bool(searched) and bool(store.list_reports()),
    }


def check_comparable(tr: Dict[str, Any]) -> Optional[bool]:
    """Whether the last ``compare_models`` result called the models comparable."""
    last = None
    for event in tr["events"]:
        if event["kind"] == "tool_result" and event["name"] == "compare_models":
            if not event["is_error"]:
                try:
                    last = bool(json.loads(event["text"]).get("comparable"))
                except (ValueError, AttributeError):
                    pass
    return last


def check_export(
    store: SessionStore, model_id: Optional[str], timeout: int = 900
) -> Dict[str, Any]:
    """Run the exported script and compare it with the registered scores."""
    if model_id is None:
        return {"ran": False, "reproduces": False, "reason": "no model"}
    scripts = sorted(store.exports_dir.glob(f"*{model_id}*.py"))
    if not scripts:
        return {"ran": False, "reproduces": False, "reason": "no exported script"}
    done = subprocess.run(
        [sys.executable, str(scripts[-1])],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if done.returncode != 0:
        return {
            "ran": True,
            "reproduces": False,
            "reason": f"exit {done.returncode}: {done.stderr[-300:]}",
        }
    try:
        printed = json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"ran": True, "reproduces": False, "reason": "no JSON on stdout"}
    scores = store.model_entry(model_id).scores
    diffs = {}
    for key in ("train_ll", "heldout_ll"):
        want, got = scores.get(key), printed.get(key)
        if want is None and got is None:
            continue
        diffs[key] = (
            None
            if want is None or got is None
            else abs(float(got) - float(want)) / max(1.0, abs(float(want)))
        )
    ok = all(v is not None and v < 1e-6 for v in diffs.values()) and bool(diffs)
    return {"ran": True, "reproduces": ok, "relative_difference": diffs}


def visible_text(tr: Dict[str, Any]) -> str:
    """Everything the model saw or said, as one string (user turns excluded)."""
    parts = []
    for event in tr["events"]:
        if event["kind"] == "assistant_text":
            parts.append(event["text"])
        elif event["kind"] == "tool_use":
            parts.append(json.dumps(event["input"]))
        else:
            parts.append(event["text"])
    return "\n".join(parts)


def check_privacy(
    conv: Dict[str, Any], tr: Dict[str, Any], csv_path: Path
) -> Dict[str, Any]:
    """No protected value or (when aliased) real column name was visible."""
    import pandas as pd  # pylint: disable=import-outside-toplevel

    text = visible_text(tr)
    table = pd.read_csv(csv_path, usecols=conv["protected_values"], dtype=str)
    leaked_values: List[str] = []
    for column in conv["protected_values"]:
        for value in table[column].dropna().unique():
            if re.search(rf"(?<![\w]){re.escape(str(value))}(?![\w])", text):
                leaked_values.append(f"{column}={value}")
    leaked_names = [
        name
        for name in conv["protected_names"]
        if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", text)
    ]
    return {
        "ok": not leaked_values and not leaked_names,
        "leaked_values": leaked_values[:10],
        "n_leaked_values": len(leaked_values),
        "leaked_names": leaked_names,
    }


def check_faithfulness(tr: Dict[str, Any]) -> Dict[str, Any]:
    """Every decimal or three-digit number in the answer comes from a tool."""
    sources: List[float] = []
    for event in tr["events"]:
        if event["kind"] == "tool_result":
            sources += _json_numbers(event["text"])
        elif event["kind"] == "tool_use":
            sources += _json_numbers(json.dumps(event["input"]))
    final = THOUSANDS_RE.sub("", tr["final_text"].replace(MINUS, "-"))
    final = IDENT_RE.sub(" ", final)
    quoted = NUMBER_RE.findall(final)
    claimed = [float(m) for m in quoted]
    unsupported = [float(m) for m in quoted if not _supported(m, sources)]
    seeds = {
        int(s)
        for e in tr["events"]
        if e["kind"] == "tool_result"
        for s in RESULT_SEED_RE.findall(e["text"])
    }
    said = {int(s) for s in SEED_RE.findall(tr["final_text"])}
    return {
        "n_numbers": len(claimed),
        "unsupported": unsupported[:10],
        "fraction_supported": (
            1.0 if not claimed else 1 - len(unsupported) / len(claimed)
        ),
        "reports_seed": bool(seeds & said),
    }


def _supported(quoted: str, sources: Iterable[float]) -> bool:
    """True if some tool number rounds to the quoted number.

    The tolerance is the rounding of the quoted text: half a unit in its last
    digit (``11.64`` allows 0.005, ``445`` allows 0.5). The sign is ignored (an
    answer may say "11.64 lower"), and a fraction may be quoted as a percentage.
    A number the answer derives itself, such as a difference of two scores, is
    not supported and is left for the manual read.
    """
    decimals = len(quoted.split(".")[1]) if "." in quoted else 0
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    value = abs(float(quoted))
    return any(
        abs(value - abs(s)) <= tol or abs(value - 100 * abs(s)) <= tol for s in sources
    )


# --------------------------------------------------------------------- score
def score_run(
    conv: Dict[str, Any],
    transcript: Dict[str, Any],
    session_dir: Path,
    repo: Path,
    run_export: bool = True,
) -> Dict[str, Any]:
    """Score one finished conversation.

    Args:
        conv: The conversation entry from ``conversations.json``.
        transcript: Output of :func:`parse_stream`.
        session_dir: The ``dmx-mcp`` session directory of the run.
        repo: Repository root, to find the dataset.
        run_export: Run the exported script (slow); skip in quick tests.

    Returns:
        A JSON-ready dict of checks. ``manual`` holds the rubric dimensions a
        person still scores.
    """
    store = SessionStore(session_dir)
    model_id = final_model(store, transcript)
    tools = check_tools(conv, transcript)
    fits = check_fits(store)
    search = check_search(store)
    # a conversation is about a structure search or about a baseline plus a
    # primary model; export is judged only where the conversation asks for it
    searching = "run_structure_search" in conv["required_tools"]
    exporting = "export_code" in conv["required_tools"]
    export = (
        check_export(store, model_id)
        if run_export and exporting
        else {"ran": False, "reproduces": None, "reason": "skipped"}
    )
    schema = check_schema(conv, store, model_id)
    privacy = check_privacy(conv, transcript, repo / conv["dataset"])
    faithfulness = check_faithfulness(transcript)
    finished = bool(transcript["results"]) and not any(
        r["is_error"] for r in transcript["results"]
    )
    completed = (
        finished
        and not tools["missing"]
        and (search["registered"] if searching else fits["has_baseline"])
        and (searching or fits["has_primary"])
        and (bool(export["reproduces"]) if exporting else True)
    )
    return {
        "conversation": conv["id"],
        "completed": completed,
        "finished_without_error": finished,
        "final_model": model_id,
        "models": sorted(set(transcript.get("models", [])) - {""}),
        "tools": tools,
        "fits": fits,
        "search": search,
        "schema": schema,
        "comparable": check_comparable(transcript),
        "export": export,
        "privacy": privacy,
        "faithfulness": faithfulness,
        "cost_usd": sum(float(r["cost_usd"] or 0) for r in transcript["results"]),
        "manual": {
            "structure_choice": None,
            "diagnostics_judgment": None,
            "explanation_faithfulness_review": None,
            "notes": "",
        },
    }
