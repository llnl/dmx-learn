"""The Python demo in the README must run and print what it says."""

import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def readme_demo() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    section = text.split("### The agent in two minutes", maxsplit=1)[1]
    section = section.split("\n### ", maxsplit=1)[0]
    blocks = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    assert len(blocks) == 1
    return str(blocks[0])


def test_the_readme_demo_runs_and_its_printed_result_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("matplotlib")
    code = readme_demo()
    assert 'Session(".dmx"' in code
    code = code.replace('Session(".dmx"', f'Session({str(tmp_path / "dmx")!r}')
    monkeypatch.chdir(ROOT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(code, "README.md", "exec"), {})  # pylint: disable=exec-used
    lines = capsys.readouterr().out.splitlines()
    assert [ln.split()[:3] for ln in lines] == [
        ["1", "mixture", "8"],
        ["2", "composite", "1"],
    ]
    shown = dict(re.findall(r"# (\d) \w+ \d+ (-[\d.]+)", code))
    assert abs(float(lines[0].split()[3]) - float(shown["1"])) < 0.5
    assert abs(float(lines[1].split()[3]) - float(shown["2"])) < 0.5
    assert list((tmp_path / "dmx" / "exports").glob("fit_m_0002.py"))
