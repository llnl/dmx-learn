"""Tests for the layering checker in ``harness/check_imports.py``."""

from pathlib import Path

from harness import check_imports

REPO = Path(__file__).resolve().parents[2]

LAYERS = {
    "primitives": ("dmx", "dmx.utils", "dmx.utils.vec"),
    "models": ("dmx.stats.*", "dmx.bstats.*"),
    "drivers": ("dmx.utils.fit",),
    "explore": ("dmx.explore.*",),
}

CLEAN = {
    "dmx/__init__.py": "",
    "dmx/utils/__init__.py": "",
    "dmx/utils/vec.py": "",
    "dmx/utils/fit.py": "from dmx.stats.gauss import Gauss\n",
    "dmx/stats/__init__.py": "",
    "dmx/stats/gauss.py": "from dmx.utils.vec import norm\nfrom . import other\n",
    "dmx/stats/other.py": "",
    "dmx/bstats/__init__.py": "",
}


def make_tree(root: Path, files: dict[str, str]) -> None:
    """Write ``files`` under ``root / "src"``."""
    for rel, text in files.items():
        path = root / "src" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def run(root: Path, extra: dict[str, str], **kwargs: dict[tuple[str, str], str]) -> str:
    """Build the clean tree plus ``extra`` files and return the joined errors."""
    make_tree(root, {**CLEAN, **extra})
    return "\n".join(check_imports.check(root, LAYERS, **kwargs))


def test_clean_tree_passes_and_missing_future_layer_is_allowed(tmp_path: Path) -> None:
    assert run(tmp_path, {}, exceptions={}) == ""


def test_primitive_importing_a_model_is_flagged(tmp_path: Path) -> None:
    text = run(
        tmp_path, {"dmx/utils/vec.py": "import dmx.stats.gauss\n"}, exceptions={}
    )
    assert "dmx.utils.vec (primitives) imports dmx.stats.gauss (models)" in text
    assert "Imports point down the layers" in text
    assert "src/dmx/utils/vec.py:1" in text


def test_model_importing_a_driver_is_flagged(tmp_path: Path) -> None:
    extra = {"dmx/stats/other.py": "from dmx.utils.fit import run\n"}
    text = run(tmp_path, extra, exceptions={})
    assert "dmx.stats.other (models) imports dmx.utils.fit (drivers)" in text


def test_deferred_and_type_checking_imports_count(tmp_path: Path) -> None:
    extra = {
        "dmx/utils/vec.py": (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from dmx.stats.gauss import Gauss\n"
            "def late():\n"
            "    import dmx.stats.other\n"
        )
    }
    text = run(tmp_path, extra, exceptions={})
    assert "vec.py:3" in text
    assert "vec.py:5" in text


def test_relative_imports_are_resolved(tmp_path: Path) -> None:
    extra = {"dmx/stats/other.py": "from ..utils import fit\n"}
    assert "imports dmx.utils.fit (drivers)" in run(tmp_path, extra, exceptions={})


def test_backends_must_not_import_each_other(tmp_path: Path) -> None:
    extra = {
        "dmx/bstats/prior.py": "from dmx.stats.other import Thing\n",
    }
    text = run(tmp_path, extra, exceptions={})
    assert "model backends must not import each other" in text
    assert "dmx.bstats -> dmx.stats" in text


def test_listed_exception_is_allowed_and_stale_one_is_flagged(tmp_path: Path) -> None:
    extra = {"dmx/bstats/prior.py": "from dmx.stats.other import Thing\n"}
    used = {("dmx.bstats.prior", "dmx.stats.other"): "TD-99"}
    assert run(tmp_path, extra, exceptions=used) == ""
    stale = {**used, ("dmx.bstats.prior", "dmx.stats.gauss"): "TD-98"}
    text = "\n".join(check_imports.check(tmp_path, LAYERS, exceptions=stale))
    assert "TD-98) is no longer needed" in text
    assert "TD-99" not in text


def test_module_in_no_layer_is_flagged(tmp_path: Path) -> None:
    text = run(tmp_path, {"dmx/newpkg/__init__.py": ""}, exceptions={})
    assert "module dmx.newpkg is in no layer" in text


def test_layer_entry_that_matches_nothing_is_flagged(tmp_path: Path) -> None:
    make_tree(tmp_path, CLEAN)
    layers = {**LAYERS, "primitives": (*LAYERS["primitives"], "dmx.utils.typo")}
    errors = check_imports.check(tmp_path, layers, exceptions={})
    assert any("'dmx.utils.typo' matches no module" in e for e in errors)


def test_real_repo_layering_is_clean() -> None:
    assert not check_imports.check(REPO)
