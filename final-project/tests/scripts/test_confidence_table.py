"""Tests for the confidence cut-off table, on made-up scores.

No model and no camera: the arithmetic is a pure function over `(confidence,
correct)` pairs, so exact counts are the test.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
assert (ROOT / "pyproject.toml").is_file(), f"project root not found at {ROOT}"


def _load(name: str) -> ModuleType:
    """Load a script from scripts/ by path; scripts/ is not a package."""
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


table = _load("confidence_table")

# Six frames, four right and two wrong. The two wrong labels are confident, so a
# cutoff can hide one of them; the right labels sit at the top and in the middle.
PAIRS = [(0.95, True), (0.90, False), (0.80, True), (0.80, True), (0.60, False), (0.50, True)]


def test_counts_at_a_middle_cutoff() -> None:
    [row] = table.confidence_table(PAIRS, [0.80])
    assert row.kept == 4
    assert row.share == pytest.approx(4 / 6)
    assert row.mistakes_removed == 1
    assert row.accuracy == pytest.approx(3 / 4)


def test_a_cutoff_of_zero_keeps_every_frame() -> None:
    [row] = table.confidence_table(PAIRS, [0.0])
    assert row.kept == 6
    assert row.share == 1.0
    assert row.mistakes_removed == 0
    assert row.accuracy == pytest.approx(4 / 6)


def test_a_cutoff_above_every_confidence_keeps_nothing_and_does_not_divide_by_zero() -> None:
    [row] = table.confidence_table(PAIRS, [1.0])
    assert row.kept == 0
    assert row.share == 0.0
    assert row.mistakes_removed == 2
    assert row.accuracy is None


def test_a_confidence_equal_to_the_cutoff_is_kept() -> None:
    pairs = [(0.80, True), (0.80, False), (0.79, False)]
    [row] = table.confidence_table(pairs, [0.80])
    assert row.kept == 2
    assert row.mistakes_removed == 1
    assert row.accuracy == pytest.approx(1 / 2)


def test_rows_follow_the_cutoff_list() -> None:
    rows = table.confidence_table(PAIRS, [0.9, 0.0, 0.8])
    assert [row.cutoff for row in rows] == [0.9, 0.0, 0.8]
    assert [row.kept for row in rows] == [2, 6, 4]


def test_no_frames_is_refused() -> None:
    with pytest.raises(ValueError):
        table.confidence_table([], [0.8])


@pytest.mark.parametrize("text", ["0", "0.8", "1", "0.5,0.95,1"])
def test_cutoffs_inside_zero_to_one_are_accepted(text: str) -> None:
    assert table._cutoffs(text) == tuple(float(part) for part in text.split(","))


@pytest.mark.parametrize("text", ["1.01", "-0.1", "0.5,1.5", "", "abc"])
def test_cutoffs_outside_zero_to_one_or_malformed_are_refused(text: str) -> None:
    with pytest.raises(table.argparse.ArgumentTypeError):
        table._cutoffs(text)


def test_an_empty_item_between_commas_is_skipped() -> None:
    assert table._cutoffs("0.5,,0.8") == (0.5, 0.8)
