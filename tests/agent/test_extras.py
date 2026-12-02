"""The ``agent`` extra must be enough to run the agent (1.2 release check).

The development environment has every optional package, so a missing
dependency in the extra would never show up in the other tests. These tests
hide the optional packages that the ``agent`` extra does not provide and check
that the server's tools still load.
"""

import re
import subprocess
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]
# optional packages that the agent extra does NOT provide
HIDDEN = ("torch", "mpi4py", "pyspark")


def agent_extra() -> List[str]:
    """Return the requirements of the ``agent`` extra, read from pyproject.toml."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r"^agent = \[(.*?)\]", text, re.MULTILINE)
    assert match is not None
    return re.findall(r'"([^"]+)"', match.group(1))


def test_agent_extra_lists_everything_the_tools_import() -> None:
    names = {req.split()[0].split("(")[0].strip() for req in agent_extra()}
    # mcp: the server; matplotlib: the plot tools; umap-learn: embed (humap)
    assert {"mcp", "matplotlib", "umap-learn"} <= names


def test_the_agent_tools_load_without_the_other_optional_packages(
    tmp_path: Path,
) -> None:
    code = (
        "import sys\n"
        "class Hide:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        f"        if name.split('.')[0] in {HIDDEN!r}:\n"
        "            raise ImportError(f'{name} is hidden for this test')\n"
        "sys.meta_path.insert(0, Hide())\n"
        "from dmx.agent import Session\n"
        f"s = Session({str(tmp_path / 'session')!r})\n"
        "assert len(s.tools()) == 13, s.tools()\n"
        "assert 'embed' in s.tools() and 'export_code' in s.tools()\n"
        "import dmx.agent.server\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr[-600:]
