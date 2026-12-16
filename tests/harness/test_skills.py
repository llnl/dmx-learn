"""Tests for the skill generator and for the references inside the skills.

Two things are checked (#226):

* ``harness/gen_skills.py`` keeps ``.codex/skills``, ``.claude/skills``, and
  ``skills/dist/AGENTS.md`` in sync with ``skills/src``;
* the skills mention only tools and APIs that exist: tool names and arguments
  come from ``default_registry``, ``dmx.*`` names must import, and bare call
  names must be defined somewhere in ``src/dmx``.
"""

import ast
import importlib
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Set

import pytest

from dmx.agent import SessionStore, default_registry
from harness import gen_skills

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = "dmx-agent-workflow"
TOOL_DOCS = (
    REPO / "skills/src" / WORKFLOW / "SKILL.md",
    REPO / "skills/src" / WORKFLOW / "references/tool-reference.md",
)
CODE_RE = re.compile(r"`([^`\n]+)`")
FENCE_RE = re.compile(r"^```(\w*)\n(.*?)^```", re.DOTALL | re.MULTILINE)
DOTTED_RE = re.compile(r"^(dmx(?:\.\w+)+)(?:\(.*\))?$")
CALL_RE = re.compile(r"^([A-Za-z_]\w*)\((.*)\)$")
EDIT_RE = re.compile(r"^(\w+): (?:true|false)$")
LINK_RE = re.compile(r"\[[^\]]*\]\((?P<target>[^)\s#]+)(?:#[^)]*)?\)")
# Python builtins the skills use, and `p(x | y)`, which is math notation.
BUILTINS = {"eval", "str", "len", "print", "range", "int", "float", "dict", "list", "p"}


# ------------------------------------------------------------------ helpers
@pytest.fixture(scope="module", name="registry")
def fixture_registry(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Return the registry the server builds, with a session store."""
    store = SessionStore(tmp_path_factory.mktemp("session"))
    return default_registry(store=store)


@pytest.fixture(scope="module", name="tools")
def fixture_tools(registry: Any) -> Dict[str, Any]:
    """Map tool names to tools."""
    return {tool.name: tool for tool in registry.tools()}


@pytest.fixture(scope="module", name="defined_names")
def fixture_defined_names() -> Set[str]:
    """Names of every function and class defined in ``src/dmx``."""
    names: Set[str] = set()
    for path in (REPO / "src" / "dmx").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
    return names


def skill_texts(root: Path) -> Dict[Path, str]:
    """Return the text of every Markdown file under a skills folder."""
    return {p: p.read_text(encoding="utf-8") for p in sorted(root.rglob("*.md"))}


def module_names(path: Path) -> Set[str]:
    """Return the names a module defines, imports, or lists in ``__all__``."""
    names: Set[str] = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names


def resolve_static(token: str) -> bool:
    """Check a dotted ``dmx.`` name in the source, without importing it.

    Used when importing fails because an optional third-party package, such as
    ``mpi4py``, is not installed: the skills may still name that API.
    """
    parts = token.split(".")
    for cut in range(len(parts), 0, -1):
        base = REPO.joinpath("src", *parts[:cut])
        module = next(
            (p for p in (base.with_suffix(".py"), base / "__init__.py") if p.is_file()),
            None,
        )
        if module is None:
            continue
        rest = parts[cut:]
        return not rest or rest[0] in module_names(module)
    return False


def resolve_dotted(token: str) -> bool:
    """Return True if a dotted ``dmx.`` name imports or resolves."""
    parts = token.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj: Any = importlib.import_module(".".join(parts[:cut]))
        except ImportError as exc:
            if exc.name and not exc.name.startswith("dmx"):
                return resolve_static(token)  # an optional package is missing
            continue
        for attr in parts[cut:]:
            if not hasattr(obj, attr):
                return False
            obj = getattr(obj, attr)
        return True
    return False


def clean_call(text: str) -> str:
    """Drop the ``*`` required-marker after argument names."""
    return re.sub(r"(\w)\*", r"\1", text)


def reference_problems(
    text: str, tools: Dict[str, Any], defined: Set[str]
) -> List[str]:
    """Return the references in one Markdown text that do not exist."""
    problems: List[str] = []
    prose = FENCE_RE.sub("", text)
    edit_keys = set(
        tools["update_schema"].input_schema["properties"]["edits"]["items"][
            "properties"
        ]
    )
    for token in CODE_RE.findall(prose):
        token = token.strip()
        dotted = DOTTED_RE.match(token)
        call = CALL_RE.match(clean_call(token))
        edit = EDIT_RE.match(token)
        if dotted:
            if not resolve_dotted(dotted.group(1)):
                problems.append(f"unknown API: {token}")
        elif edit:
            if edit.group(1) not in edit_keys:
                problems.append(f"unknown schema edit key: {token}")
        elif call:
            problems += call_problems(clean_call(token), call.group(1), tools, defined)
    for lang, code in FENCE_RE.findall(text):
        if lang == "python":
            problems += import_problems(code)
    return problems


def call_problems(
    token: str, name: str, tools: Dict[str, Any], defined: Set[str]
) -> List[str]:
    """Check one backticked call such as ``fit_model(k=3)``."""
    try:
        node = ast.parse(token, mode="eval").body
    except SyntaxError:
        if name in tools:
            return [f"tool call does not parse: {token}"]
        # prose such as ``f(a=..., ...)``: check only that the name exists
        return (
            [] if name in defined or name in BUILTINS else [f"unknown function: {name}"]
        )
    if name in tools:
        allowed = set(tools[name].input_schema.get("properties", {}))
        used = {kw.arg for kw in getattr(node, "keywords", []) if kw.arg}
        used |= {a.id for a in getattr(node, "args", []) if isinstance(a, ast.Name)}
        unknown = sorted(used - allowed)
        return [f"{name}: unknown argument(s) {unknown}"] if unknown else []
    if name in defined or name in BUILTINS:
        return []
    return [f"unknown tool or function: {name}"]


def import_problems(code: str) -> List[str]:
    """Check ``import`` statements of a fenced Python block."""
    problems: List[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ["python block does not parse"]
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("dmx"):
            for alias in node.names:
                if not resolve_dotted(f"{node.module}.{alias.name}"):
                    problems.append(f"bad import: {node.module}.{alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("dmx") and not resolve_dotted(alias.name):
                    problems.append(f"bad import: {alias.name}")
    return problems


# ----------------------------------------------------------------- generator
def test_generated_copies_are_in_sync() -> None:
    assert gen_skills.check(REPO) == []


def test_every_source_skill_is_generated_for_both_agents() -> None:
    manifest = gen_skills.load_manifest(REPO)
    for name in manifest:
        for target in gen_skills.TARGETS.values():
            assert (REPO / target / name / "SKILL.md").is_file()


def test_generated_files_name_their_source() -> None:
    skill = (REPO / ".claude/skills" / WORKFLOW / "SKILL.md").read_text("utf-8")
    assert f"skills/src/{WORKFLOW}/SKILL.md" in skill
    agents = (REPO / "skills/dist/AGENTS.md").read_text("utf-8")
    assert "Do not edit" in agents


def test_root_agents_md_is_not_a_generated_file() -> None:
    assert gen_skills.DIST_AGENTS != Path("AGENTS.md")
    assert "Generated by" not in (REPO / "AGENTS.md").read_text("utf-8")
    assert not any(str(p) == "AGENTS.md" for p in gen_skills.build(REPO))


def test_dist_agents_md_lists_only_modeler_skills() -> None:
    text = (REPO / "skills/dist/AGENTS.md").read_text("utf-8")
    assert f"`{WORKFLOW}`" in text
    assert "`dmx-python-implementation`" not in text
    assert "`dmx-test-and-quality`" not in text


@pytest.fixture(name="sandbox")
def fixture_sandbox(tmp_path: Path) -> Path:
    """Copy the sources and the generated files to a scratch repository."""
    shutil.copytree(REPO / "skills", tmp_path / "skills")
    for folder in (".codex", ".claude"):
        shutil.copytree(REPO / folder / "skills", tmp_path / folder / "skills")
    return tmp_path


def test_check_passes_on_a_fresh_copy(sandbox: Path) -> None:
    assert gen_skills.check(sandbox) == []


def test_check_fails_when_a_copy_is_edited(sandbox: Path) -> None:
    path = sandbox / ".claude/skills" / WORKFLOW / "SKILL.md"
    path.write_text(path.read_text("utf-8") + "\nextra\n", "utf-8")
    assert gen_skills.check(sandbox) == [
        f"out of date: .claude/skills/{WORKFLOW}/SKILL.md"
    ]


def test_check_fails_when_the_source_changes(sandbox: Path) -> None:
    path = sandbox / "skills/src" / WORKFLOW / "SKILL.md"
    path.write_text(path.read_text("utf-8") + "\nnew line\n", "utf-8")
    problems = gen_skills.check(sandbox)
    assert f"out of date: .codex/skills/{WORKFLOW}/SKILL.md" in problems
    assert f"out of date: .claude/skills/{WORKFLOW}/SKILL.md" in problems


def test_check_fails_on_missing_and_stray_files(sandbox: Path) -> None:
    (sandbox / ".codex/skills" / WORKFLOW / "SKILL.md").unlink()
    (sandbox / ".claude/skills/stray.md").write_text("x", "utf-8")
    problems = gen_skills.check(sandbox)
    assert f"missing: .codex/skills/{WORKFLOW}/SKILL.md" in problems
    assert "stray: .claude/skills/stray.md" in problems


def test_write_repairs_everything(sandbox: Path) -> None:
    (sandbox / ".claude/skills/stray.md").write_text("x", "utf-8")
    (sandbox / "skills/dist/AGENTS.md").write_text("old", "utf-8")
    changed = gen_skills.write(sandbox)
    assert Path(".claude/skills/stray.md") in changed
    assert gen_skills.check(sandbox) == []


def test_manifest_and_sources_must_agree(sandbox: Path) -> None:
    shutil.rmtree(sandbox / "skills/src/dmx-test-and-quality")
    with pytest.raises(gen_skills.SkillError, match="disagree"):
        gen_skills.build(sandbox)


def test_skill_name_must_match_its_folder(sandbox: Path) -> None:
    path = sandbox / "skills/src" / WORKFLOW / "SKILL.md"
    path.write_text(path.read_text("utf-8").replace(f"name: {WORKFLOW}", "name: x"))
    with pytest.raises(gen_skills.SkillError, match="name must be"):
        gen_skills.build(sandbox)


def test_relative_links_in_generated_skills_resolve() -> None:
    broken = []
    for folder in gen_skills.TARGETS.values():
        for path, text in skill_texts(REPO / folder).items():
            for match in LINK_RE.finditer(FENCE_RE.sub("", text)):
                target = match.group("target")
                if "://" in target or target.startswith("mailto:"):
                    continue
                if not (path.parent / target).resolve().exists():
                    broken.append(f"{path.relative_to(REPO)}: {target}")
    assert not broken


# ------------------------------------------------------ references that exist
def test_static_resolution_checks_names_without_importing() -> None:
    assert resolve_static("dmx.mpi4py.bstats")  # a package
    assert resolve_static("dmx.utils.automatic.get_dpm_mixture")  # a function
    assert resolve_static("dmx.stats.GaussianEstimator")  # re-exported name
    assert not resolve_static("dmx.stats.NoSuchEstimator")
    assert not resolve_static("dmx.mpi4py.no_such_module")


def test_a_missing_optional_package_does_not_hide_a_real_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = importlib.import_module

    def without_mpi4py(name: str, *args: Any) -> Any:
        if name.startswith("dmx.mpi4py"):
            raise ModuleNotFoundError("No module named 'mpi4py'", name="mpi4py")
        return real(name, *args)

    monkeypatch.setattr(importlib, "import_module", without_mpi4py)
    assert resolve_dotted("dmx.mpi4py.bstats")
    assert not resolve_dotted("dmx.mpi4py.not_a_module")


def test_the_registry_has_the_seventeen_documented_tools(tools: Dict[str, Any]) -> None:
    assert len(tools) == 17


def test_every_tool_is_in_the_workflow_skill_and_reference(
    tools: Dict[str, Any],
) -> None:
    for path in TOOL_DOCS:
        text = path.read_text("utf-8")
        missing = [n for n in tools if f"`{n}" not in text]
        assert missing == [], f"{path.name} does not mention {missing}"


def test_tool_reference_marks_exactly_the_required_arguments(
    tools: Dict[str, Any],
) -> None:
    text = (TOOL_DOCS[1]).read_text("utf-8")
    seen = set()
    for token in CODE_RE.findall(text):
        call = CALL_RE.match(token)
        if not call or call.group(1) not in tools:
            continue
        name = call.group(1)
        marked = set(re.findall(r"(\w+)\*", token))
        required = set(tools[name].input_schema.get("required", []))
        assert marked == required, f"{name}: marked {marked}, required {required}"
        allowed = set(tools[name].input_schema.get("properties", {}))
        listed = set(re.findall(r"\w+", call.group(2))) - {"None"}
        assert listed == allowed, f"{name}: lists {listed}, accepts {allowed}"
        seen.add(name)
    assert seen == set(tools)


@pytest.mark.parametrize("folder", sorted(gen_skills.TARGETS))
def test_skills_reference_only_things_that_exist(
    folder: str, tools: Dict[str, Any], defined_names: Set[str]
) -> None:
    problems = []
    for path, text in skill_texts(REPO / gen_skills.TARGETS[folder]).items():
        for problem in reference_problems(text, tools, defined_names):
            problems.append(f"{path.relative_to(REPO)}: {problem}")
    assert not problems


# -------------------------------------- the checker itself must be able to fail
def test_checker_rejects_an_invented_tool(
    tools: Dict[str, Any], defined_names: Set[str]
) -> None:
    out = reference_problems("Use `fit_everything(x)` now.", tools, defined_names)
    assert out == ["unknown tool or function: fit_everything"]


def test_checker_rejects_an_invented_argument(
    tools: Dict[str, Any], defined_names: Set[str]
) -> None:
    out = reference_problems("Call `fit_model(keys=3)`.", tools, defined_names)
    assert out == ["fit_model: unknown argument(s) ['keys']"]


def test_checker_rejects_an_unknown_api_and_bad_import(
    tools: Dict[str, Any], defined_names: Set[str]
) -> None:
    text = (
        "Use `dmx.stats.NoSuchEstimator`.\n```python\nfrom dmx.stats import Nope\n```\n"
    )
    out = reference_problems(text, tools, defined_names)
    assert out == [
        "unknown API: dmx.stats.NoSuchEstimator",
        "bad import: dmx.stats.Nope",
    ]


def test_checker_accepts_real_references(
    tools: Dict[str, Any], defined_names: Set[str]
) -> None:
    text = (
        'Call `fit_model(structure="mixture", k=3)` then `compare_models(model_ids)`; '
        "see `dmx.utils.estimation.best_of` and `best_of(data)`.\n"
        "```python\nfrom dmx.utils.estimation import best_of\n```\n"
    )
    assert reference_problems(text, tools, defined_names) == []
