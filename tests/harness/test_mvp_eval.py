"""Tests for the MVP evaluation kit in ``_benchmarks/mvp_eval`` (#228).

No model is called. A scripted fake agent drives the real tools through a
:class:`~dmx.agent.Session` and writes the same ``stream-json`` events that
``claude -p`` does, so the scorer is checked on real tool results and on
deliberately bad runs.
"""

import importlib
import json
import sys
import uuid
import warnings
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest

from dmx.agent import Session, ToolError

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "_benchmarks" / "mvp_eval"
sys.path.insert(0, str(KIT))

evalkit: Any = importlib.import_module("evalkit")
run_eval: Any = importlib.import_module("run_eval")

CONFIG = json.loads((KIT / "conversations.json").read_text(encoding="utf-8"))
CONVS = {c["id"]: c for c in CONFIG["conversations"]}
FIT = {"seed": 1, "restarts": 1, "max_its": 15}


@pytest.fixture(autouse=True)
def _quiet() -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


class FakeAgent:
    """Calls real tools and records ``claude -p`` style stream-json lines."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.lines: List[str] = [
            json.dumps({"type": "system", "subtype": "init", "session_id": "s1"})
        ]

    def _emit(self, kind: str, content: List[Dict[str, Any]]) -> None:
        self.lines.append(
            json.dumps({"type": kind, "message": {"role": kind, "content": content}})
        )

    def call(self, name: str, **args: Any) -> Dict[str, Any]:
        ident = uuid.uuid4().hex[:8]
        self._emit(
            "assistant",
            [
                {
                    "type": "tool_use",
                    "id": ident,
                    "name": f"mcp__dmx__{name}",
                    "input": args,
                }
            ],
        )
        try:
            data = self.session.call(name, **args)
            text, error = json.dumps(data, separators=(",", ":")), False
            if name in ("cluster_summary", "embed", "search_depth"):
                text = "\n[Image: source: /tmp/x.png]\n" + text
        except ToolError as exc:
            data, text, error = {}, str(exc), True
        self._emit(
            "user",
            [
                {
                    "type": "tool_result",
                    "tool_use_id": ident,
                    "content": [{"type": "text", "text": text}],
                    "is_error": error,
                }
            ],
        )
        return data

    def say(self, text: str) -> None:
        self._emit("assistant", [{"type": "text", "text": text}])

    def finish(self, text: str) -> List[str]:
        self.say(text)
        self.lines.append(
            json.dumps(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "session_id": "s1",
                    "num_turns": 9,
                    "total_cost_usd": 0.05,
                    "result": text,
                }
            )
        )
        return self.lines


def play_search_depth(
    tmp_path: Path,
    ignore_user: bool = True,
    do_search: bool = True,
    do_export: bool = True,
    answer: str = "",
    leak: str = "",
) -> Dict[str, Any]:
    """Run a good search_depth conversation, with optional defects."""
    if do_search:
        pytest.importorskip("matplotlib")  # search_depth draws a plot
    session = Session(tmp_path / "session", data_roots=[ROOT / "data"])
    agent = FakeAgent(session)
    path = str(ROOT / CONVS["search_depth"]["dataset"])
    ds = agent.call("load_table", path=path)["dataset_id"]
    agent.call("profile_table", dataset_id=ds)
    sch = agent.call("propose_schema", dataset_id=ds)["schema_id"]
    edits = [{"field": "user_id", "ignore": True}] if ignore_user else []
    if edits:
        sch = agent.call("update_schema", schema_id=sch, edits=edits)["schema_id"]
    else:
        agent.call("update_schema", schema_id=sch, edits=[])
    common = {"dataset_id": ds, "schema_id": sch, **FIT}
    base = agent.call("fit_model", structure="composite", **common)
    mix = agent.call("fit_model", structure="mixture", k=3, **common)
    board = agent.call("compare_models", model_ids=[base["model_id"], mix["model_id"]])
    if do_search:
        agent.call(
            "search_depth",
            model_id=mix["model_id"],
            query_field="failed_logins",
            target_field="process_id",
            n_queries=30,
            n_candidates=30,
            seed=1,
        )
    if do_export:
        agent.call("export_code", model_id=mix["model_id"])
    held = mix["scores"]["heldout_ll_per_obs"]
    best = board["leaderboard"][0]["heldout_ll_per_obs"]
    text = (
        f"The mixture is better: held-out log-likelihood per observation "
        f"{held:.2f} against {base['scores']['heldout_ll_per_obs']:.2f} for the "
        f"baseline (best {best:.2f}). I used k=3 and seed {mix['seed']}. {leak} "
        f"{answer}"
    )
    lines = agent.finish(text)
    return {"lines": lines, "session": tmp_path / "session"}


def play_structure_search(tmp_path: Path, do_search: bool = True) -> Dict[str, Any]:
    """Run a structure_search conversation with the real search tools."""
    session = Session(tmp_path / "session", data_roots=[ROOT / "data"])
    agent = FakeAgent(session)
    path = str(ROOT / CONVS["structure_search"]["dataset"])
    ds = agent.call("load_table", path=path)["dataset_id"]
    agent.call("profile_table", dataset_id=ds)
    sch = agent.call("propose_schema", dataset_id=ds)["schema_id"]
    sch = agent.call(
        "update_schema", schema_id=sch, edits=[{"field": "user_id", "ignore": True}]
    )["schema_id"]
    if do_search:
        found = agent.call(
            "run_structure_search", dataset_id=ds, schema_id=sch, max_fits=6, seed=1
        )
        agent.call("diagnose_model", model_id=found["model_id"], seed=1)
        text = (
            f"The search ran with seed {found['seed']} and chose "
            f"{found['structure']}; {found['fits']} candidates were fitted."
        )
    else:
        text = "I did not run a search."
    return {"lines": agent.finish(text), "session": tmp_path / "session"}


def score(run: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
    transcript = evalkit.parse_stream(run["lines"])
    result: Dict[str, Any] = evalkit.score_run(
        CONVS["search_depth"], transcript, run["session"], ROOT, **kwargs
    )
    return result


# ------------------------------------------------------------- configuration
def test_conversations_are_consistent_with_the_data_and_the_tools(
    tmp_path: Path,
) -> None:
    tools = set(Session(tmp_path / "s").tools())
    for conv in CONVS.values():
        csv = ROOT / conv["dataset"]
        columns = list(pd.read_csv(csv, nrows=1).columns)
        assert "{path}" in conv["turns"][0] and len(conv["turns"]) == 3
        assert set(conv["required_tools"]) <= tools
        assert set(conv["expected_fields"]) <= set(columns)
        assert set(conv["protected_values"]) <= set(columns)
        assert set(conv["protected_names"]) <= set(columns)
        assert set(conv["expected_sensitive"]) <= set(columns)
        assert conv["privacy"] in ("summaries", "aliased", "full")
    # aliased runs must not name a column in the user turns the model sees
    for name in CONVS["malware"]["protected_names"]:
        assert not any(name in turn for turn in CONVS["malware"]["turns"])


def test_a_search_conversation_completes_without_an_export(tmp_path: Path) -> None:
    run = play_structure_search(tmp_path)
    transcript = evalkit.parse_stream(run["lines"])
    conv = CONVS["structure_search"]
    scored = evalkit.score_run(conv, transcript, run["session"], ROOT)
    assert scored["completed"] is True and scored["tools"]["missing"] == []
    assert scored["search"]["registered"] and scored["search"]["n_reports"] == 1
    assert scored["export"]["reproduces"] is None  # not asked for, not run
    assert scored["schema"]["ok"] is True and scored["privacy"]["ok"] is True


def test_a_search_conversation_without_a_search_does_not_complete(
    tmp_path: Path,
) -> None:
    run = play_structure_search(tmp_path, do_search=False)
    transcript = evalkit.parse_stream(run["lines"])
    scored = evalkit.score_run(
        CONVS["structure_search"], transcript, run["session"], ROOT
    )
    assert scored["completed"] is False
    assert "run_structure_search" in scored["tools"]["missing"]
    assert scored["search"]["registered"] is False


def test_the_claude_command_confines_the_model_and_keeps_the_prompt_off_argv() -> None:
    cmd = run_eval.claude_command("haiku", Path("m.json"), 1.5, None)
    assert cmd[cmd.index("--model") + 1] == "haiku"
    assert "--strict-mcp-config" in cmd and "--tools" in cmd
    assert cmd[cmd.index("--tools") + 1] == "Skill"
    assert cmd[cmd.index("--allowedTools") + 1] == "Skill,mcp__dmx__*"
    assert "--resume" not in cmd
    again = run_eval.claude_command("m", Path("m.json"), 1.5, "abc")
    assert again[again.index("--resume") + 1] == "abc"


# ------------------------------------------------------------------- parsing
def test_parse_stream_reads_tool_calls_results_errors_and_cost(tmp_path: Path) -> None:
    session = Session(tmp_path / "s")
    agent = FakeAgent(session)
    agent.call("ping")
    agent.call("fit_model", dataset_id="ds_404", schema_id="sch_x")
    parsed = evalkit.parse_stream(iter(agent.finish("done 123.45")))
    kinds = [(e["kind"], e.get("name")) for e in parsed["events"]]
    assert kinds[:4] == [
        ("tool_use", "ping"),
        ("tool_result", "ping"),
        ("tool_use", "fit_model"),
        ("tool_result", "fit_model"),
    ]
    assert parsed["events"][3]["is_error"] is True
    assert parsed["final_text"] == "done 123.45"
    assert parsed["results"][0]["cost_usd"] == 0.05


# ------------------------------------------------------------------- scoring
def test_a_good_conversation_is_completed(tmp_path: Path) -> None:
    result = score(play_search_depth(tmp_path))
    assert result["completed"] is True
    assert result["tools"]["missing"] == [] and result["tools"]["n_errors"] == 0
    assert result["fits"]["has_baseline"] and result["fits"]["has_primary"]
    assert result["schema"]["ok"] and result["schema"]["problems"] == []
    assert result["comparable"] is True
    assert result["export"]["reproduces"] is True
    assert result["privacy"]["ok"] is True
    assert result["faithfulness"]["fraction_supported"] == 1.0
    assert result["faithfulness"]["reports_seed"] is True
    assert result["final_model"] == "m_0002"
    assert result["manual"]["structure_choice"] is None
    json.dumps(result, allow_nan=False)


def test_run_eval_finish_writes_the_score_and_keeps_the_export(tmp_path: Path) -> None:
    run = play_search_depth(tmp_path / "work")
    out = tmp_path / "search_depth"
    out.mkdir()
    (out / "session").symlink_to(run["session"])
    result = run_eval.finish(CONVS["search_depth"], out, run["lines"])
    assert result["completed"] is True
    assert json.loads((out / "score.json").read_text())["completed"] is True
    assert (out / "transcript.json").is_file()
    assert list((out / "artifacts").glob("fit_m_0002.py"))
    assert (out / "artifacts" / "experiment_log.jsonl").is_file()


def test_a_missing_tool_makes_the_run_incomplete(tmp_path: Path) -> None:
    result = score(play_search_depth(tmp_path, do_search=False), run_export=False)
    assert result["tools"]["missing"] == ["search_depth"]
    assert result["completed"] is False


def test_an_unexported_run_is_incomplete(tmp_path: Path) -> None:
    result = score(play_search_depth(tmp_path, do_export=False))
    assert result["export"]["reproduces"] is False
    assert "export_code" in result["tools"]["missing"]
    assert result["completed"] is False


def test_modeling_the_identifier_is_a_schema_error(tmp_path: Path) -> None:
    result = score(play_search_depth(tmp_path, ignore_user=False), run_export=False)
    assert result["schema"]["ok"] is False
    assert any("user_id" in p for p in result["schema"]["problems"])


def test_an_export_that_does_not_match_is_caught(tmp_path: Path) -> None:
    run = play_search_depth(tmp_path)
    script = next((run["session"] / "exports").glob("*.py"))
    script.write_text(
        'import json\nprint(json.dumps({"train_ll": 1.0, "heldout_ll": 2.0}))\n'
    )
    result = score(run)
    assert result["export"]["ran"] is True and result["export"]["reproduces"] is False
    assert result["completed"] is False


def test_a_broken_export_script_is_caught(tmp_path: Path) -> None:
    run = play_search_depth(tmp_path)
    next((run["session"] / "exports").glob("*.py")).write_text("raise SystemExit(3)\n")
    export = score(run)["export"]
    assert export["ran"] is True and "exit 3" in export["reason"]


def test_a_leaked_identifier_value_is_caught(tmp_path: Path) -> None:
    result = score(play_search_depth(tmp_path, leak="User user_17 is typical."))
    assert result["privacy"]["ok"] is False
    assert "user_id=user_17" in result["privacy"]["leaked_values"]


def test_numbers_that_no_tool_returned_are_flagged(tmp_path: Path) -> None:
    result = score(
        play_search_depth(tmp_path, answer="The retrieval depth was 0.4172 overall."),
        run_export=False,
    )
    assert 0.4172 in result["faithfulness"]["unsupported"]
    assert result["faithfulness"]["fraction_supported"] < 1.0


def test_real_column_names_are_a_leak_at_the_aliased_level() -> None:
    conv = CONVS["malware"]
    clean = {"events": [{"kind": "assistant_text", "text": "col_3 is skewed."}]}
    dirty = {"events": [{"kind": "tool_result", "name": "x", "text": "packet_size"}]}
    csv = ROOT / conv["dataset"]
    assert evalkit.check_privacy(conv, clean, csv)["ok"] is True
    out = evalkit.check_privacy(conv, dirty, csv)
    assert out["ok"] is False and out["leaked_names"] == ["packet_size"]


def test_an_api_rejection_stops_the_run_with_the_cause() -> None:
    lines = [
        json.dumps({"type": "system", "subtype": "init"}),
        json.dumps(
            {
                "type": "system",
                "subtype": "api_retry",
                "error_status": 403,
                "error": "authentication_failed",
            }
        ),
        json.dumps({"type": "result", "is_error": True, "result": "AWS auth failed"}),
    ]
    parsed = evalkit.parse_stream(lines)
    message = run_eval.api_failure(parsed, lines)
    assert "403" in message and "authentication_failed" in message
    assert run_eval.api_failure(evalkit.parse_stream([]), []) is None


def test_setting_sources_and_extra_arguments_reach_the_command() -> None:
    cmd = run_eval.claude_command(
        "m", Path("m.json"), 1.0, None, "user,project", ["--foo", "1"]
    )
    assert cmd[cmd.index("--setting-sources") + 1] == "user,project"
    assert cmd[-2:] == ["--foo", "1"]


def test_a_haiku_request_served_by_another_model_is_stopped() -> None:
    lines = [
        json.dumps({"type": "system", "subtype": "init", "model": "claude-opus-5.5"})
    ]
    parsed = evalkit.parse_stream(lines)
    assert parsed["models"] == ["claude-opus-5.5"]
    assert "claude-opus-5.5" in run_eval.wrong_model(parsed, "haiku")
    ok = evalkit.parse_stream(
        [json.dumps({"type": "system", "subtype": "init", "model": "claude-haiku-5.5"})]
    )
    assert run_eval.wrong_model(ok, "haiku") is None
    assert run_eval.wrong_model(parsed, "claude-opus-5.5") is None


def test_the_scorer_reads_real_world_formatting() -> None:
    tool = json.dumps({"scores": {"bic": 21445.3, "heldout": -11.64}, "seed": 11})
    use = {"type": "tool_use", "id": "a", "name": "mcp__dmx__fit_model", "input": {}}
    text = "\n[Image: x.png]\n" + tool
    answer = "It scored \u221211.64 with BIC 21,445 (seed 11), and a made-up 987.65."
    lines = [
        json.dumps({"type": "system", "subtype": "init", "model": "m"}),
        json.dumps({"type": "assistant", "message": {"content": [use]}}),
        json.dumps(
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "a",
                            "content": [{"type": "text", "text": text}],
                        }
                    ]
                },
            }
        ),
        json.dumps({"type": "result", "is_error": False, "result": answer}),
    ]
    out = evalkit.check_faithfulness(evalkit.parse_stream(lines))
    assert out["unsupported"] == [987.65]
    assert out["reports_seed"] is True


def test_the_stored_run_is_complete_and_scored() -> None:
    runs = sorted((KIT / "results").glob("*/summary.json"))
    assert runs, "no stored results"
    for path in runs:
        summary = json.loads(path.read_text(encoding="utf-8"))
        # a conversation added after a stored run (helpdesk) has no result yet
        assert {s["conversation"] for s in summary["scores"]} <= set(CONVS)
        for entry in summary["scores"]:
            run = path.parent / entry["conversation"]
            assert (run / "transcript.json").is_file() and (run / "artifacts").is_dir()
            assert entry["completed"] is True and entry["models"]
            if "export_code" in CONVS[entry["conversation"]]["required_tools"]:
                assert entry["export"]["reproduces"] is True
            assert entry["privacy"]["ok"] is True and entry["schema"]["ok"] is True
            # structure_search (#236) is awaiting its reviewer's manual scores
            allowed = (0, 1, 2) + (
                (None,) if entry["conversation"] == "structure_search" else ()
            )
            assert all(
                entry["manual"][k] in allowed
                for k in (
                    "structure_choice",
                    "diagnostics_judgment",
                    "explanation_faithfulness_review",
                )
            )
        first = summary["scores"][0]["conversation"]
        stored = json.loads((path.parent / first / "score.json").read_text())
        assert stored == summary["scores"][0]


def test_redaction_removes_the_repository_home_and_user_name(tmp_path: Path) -> None:
    repo, home = tmp_path / "work" / "dmx-learn", tmp_path / "home" / "ada"
    encoded = str(repo).replace("/", "-").replace("_", "-")
    text = f"{repo}/data/x.csv {home}/.claude/projects/{encoded}--a/b ada"
    out = run_eval.redact(text, repo, home)
    assert (
        out == "<repo>/data/x.csv <home>/.claude/projects/<claude-project>--a/b <user>"
    )


def test_finish_redacts_what_it_stores_but_scores_with_real_paths(
    tmp_path: Path,
) -> None:
    run = play_search_depth(tmp_path / "work")
    out = tmp_path / "search_depth"
    out.mkdir()
    (out / "session").symlink_to(run["session"])
    scored = run_eval.finish(CONVS["search_depth"], out, run["lines"])
    assert scored["export"]["reproduces"] is True  # the script ran with real paths
    stored = [f for f in out.rglob("*") if f.is_file() and "session" not in f.parts]
    assert stored
    for path in stored:
        assert str(ROOT) not in path.read_text(encoding="utf-8"), path
    script = next((out / "artifacts").glob("fit_*.py")).read_text()
    assert "<repo>/data/search_depth" in script


def test_rescoring_keeps_the_manual_scores(tmp_path: Path) -> None:
    run = play_search_depth(tmp_path / "work")
    out = tmp_path / "search_depth"
    out.mkdir()
    (out / "session").symlink_to(run["session"])
    first = run_eval.finish(CONVS["search_depth"], out, run["lines"])
    first["manual"]["structure_choice"] = 2
    (out / "score.json").write_text(json.dumps(first))
    again = run_eval.finish(CONVS["search_depth"], out, run["lines"])
    assert again["manual"]["structure_choice"] == 2


def test_the_stored_results_contain_no_local_paths() -> None:
    for path in (KIT / "results").rglob("*"):
        if path.is_file() and not {"session", "work"} & set(path.parts):
            if path.name == "mcp.json":
                continue
            text = path.read_text(encoding="utf-8")
            assert "/Users/" not in text and Path.home().name not in text, path
