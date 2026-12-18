"""The package and test trees are grouped by area.

Each area lives in its own folder under `src/totbb/`, the tests mirror those
folders, and no module is allowed to drift into a different area or back to the
top level. Every module is also imported on its own in a fresh interpreter, so a
module-level import cycle cannot hide behind another module's import.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
assert (ROOT / "pyproject.toml").is_file(), f"project root not found at {ROOT}"
SRC = ROOT / "src"
PACKAGE = SRC / "totbb"

AREAS: dict[str, set[str]] = {
    "data": {"public", "normalise", "dataset", "audit", "purge", "clip", "extract"},
    "training": {"train", "augment", "crossval", "adapt", "layout"},
    "baselines": {"descriptors", "classical"},
    "inference": {"predict", "demo", "calibration"},
    "camera": {"capture", "background", "silhouette", "live", "probe"},
    "interface": {"tui"},
}

TEST_FILES: dict[str, set[str]] = {
    "data": {"test_audit", "test_clip", "test_dataset", "test_extract", "test_normalise", "test_purge"},
    "training": {
        "test_adapt",
        "test_augment",
        "test_crossval",
        "test_layout",
        "test_train",
        "test_prefetch",
        "test_pipeline_equivalence",
    },
    "baselines": {"test_classical", "test_descriptors"},
    "inference": {"test_demo", "test_predict", "test_calibration"},
    "camera": {"test_background", "test_exposure", "test_live", "test_silhouette"},
    "interface": {"test_tui"},
    "scripts": {
        "test_check_training_procedure",
        "test_confidence_table",
        "test_export_method_docs",
        "test_export_records",
        "test_figures",
        "test_fit_temperature",
        "test_setup_notebook_filters",
    },
}

TOP_TESTS = {"test_main", "test_split_record", "test_layout_areas"}


def _module_of(path: Path) -> str:
    return path.stem


def test_top_level_holds_only_the_entry_points_and_the_areas() -> None:
    names = {path.name for path in PACKAGE.iterdir() if path.name != "__pycache__"}
    assert names == {"__init__.py", "__main__.py", *AREAS}


def test_every_area_package_has_an_import_free_docstring() -> None:
    for area in AREAS:
        init = PACKAGE / area / "__init__.py"
        assert init.is_file(), f"missing {init}"
        tree = ast.parse(init.read_text(encoding="utf-8"))
        imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
        assert not imports, f"{init} must import nothing"
        assert ast.get_docstring(tree), f"{init} needs a docstring"


def test_each_module_lives_in_exactly_its_area() -> None:
    found: dict[str, list[Path]] = {}
    for path in PACKAGE.rglob("*.py"):
        if path.name in {"__init__.py", "__main__.py"}:
            continue
        found.setdefault(_module_of(path), []).append(path)

    expected = {name for names in AREAS.values() for name in names}
    assert set(found) == expected, f"module set differs: {set(found) ^ expected}"
    for area, names in AREAS.items():
        for name in names:
            paths = found[name]
            assert len(paths) == 1, f"{name} appears in {paths}"
            assert paths[0].parent.name == area, f"{name} is in {paths[0].parent.name}, not {area}"


@pytest.mark.parametrize(("area", "name"), [(area, name) for area, names in AREAS.items() for name in sorted(names)])
def test_each_module_imports_on_its_own(area: str, name: str) -> None:
    script = f"import sys; sys.path.insert(0, {str(SRC)!r}); import totbb.{area}.{name}"
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, f"totbb.{area}.{name} failed to import: {result.stderr}"


def test_test_folders_mirror_the_areas() -> None:
    tests = ROOT / "tests"
    folders = {path.name for path in tests.iterdir() if path.is_dir() and path.name != "__pycache__"}
    assert folders == {*AREAS, "scripts"}

    placed = set()
    for folder, names in TEST_FILES.items():
        for name in names:
            path = tests / folder / f"{name}.py"
            assert path.is_file(), f"missing {path}"
            placed.add(name)
    for path in tests.rglob("test_*.py"):
        if path.parent == tests:
            assert path.stem in TOP_TESTS, f"{path} belongs to no listed area"
        else:
            assert path.stem in placed, f"{path} is not in the area table"


def test_no_test_basename_is_collected_twice() -> None:
    stems = [path.stem for path in (ROOT / "tests").rglob("test_*.py")]
    assert len(stems) == len(set(stems)), "pytest has no conftest/__init__, so basenames must be unique"
