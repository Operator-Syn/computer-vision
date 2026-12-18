"""Tests for the confidence cut-off table, on made-up scores.

No model and no camera: the arithmetic is a pure function over `(confidence,
correct)` pairs, so exact counts are the test.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from totbb.data.dataset import POSES, Record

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


@dataclass(frozen=True)
class _FakePrediction:
    pose: str
    probability: float


VALIDATION_FRAMES = tuple(
    Record(path=Path(f"/frames/{index}.png"), participant="p", session="g000000", pose=pose, frame_index=index)
    for index, pose in enumerate(POSES)
)

PREDICTIONS = (
    _FakePrediction("standing", 0.95),
    _FakePrediction("standing", 0.90),  # wrong: the frame is sitting
    _FakePrediction("bending", 0.80),
    _FakePrediction("lying", 0.60),
)


class OnlyValidationSplit:
    """A split stand-in whose test half raises if anything touches it."""

    def __init__(self, validation: tuple[Record, ...]) -> None:
        self.validation = validation

    @property
    def test(self) -> tuple[Record, ...]:
        raise AssertionError("the script scored the test half")


def _fake_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(table, "_read_mask", lambda path: np.zeros((2, 2), dtype=np.uint8))


def _install_predictor(monkeypatch: pytest.MonkeyPatch, model: object) -> list[np.ndarray]:
    import totbb.inference.predict as predictor

    seen_masks: list[np.ndarray] = []
    results = iter(PREDICTIONS)

    def fake_predict(loaded_model: object, mask: np.ndarray) -> _FakePrediction:
        assert loaded_model is model
        seen_masks.append(mask)
        return next(results)

    monkeypatch.setattr(predictor, "predict", fake_predict)
    return seen_masks


def test_parser_defaults_to_test() -> None:
    args = table._parser().parse_args(["--run-dir", "runs/run", "--manifest", "manifest.csv"])
    assert args.on == "test"


def test_parser_accepts_validation() -> None:
    args = table._parser().parse_args(["--run-dir", "runs/run", "--manifest", "manifest.csv", "--on", "validation"])
    assert args.on == "validation"


def test_parser_refuses_any_other_on_value(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        table._parser().parse_args(["--run-dir", "runs/run", "--manifest", "manifest.csv", "--on", "train"])
    assert error.value.code == 2
    err = capsys.readouterr().err
    assert "invalid choice: 'train'" in err
    assert "validation" in err
    assert "test" in err


def test_validation_mode_scores_validation_frames_and_never_touches_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import totbb.data.dataset as dataset
    import totbb.inference.demo as demo
    import totbb.inference.predict as predictor

    manifest = tmp_path / "manifest.csv"
    manifest_records = list(VALIDATION_FRAMES)
    model = object()
    loaded: list[str] = []

    def fake_read_manifest(path: str | Path) -> list[Record]:
        assert Path(path) == manifest
        return manifest_records

    def fake_split_groups(records: list[Record]) -> OnlyValidationSplit:
        assert records is manifest_records
        return OnlyValidationSplit(VALIDATION_FRAMES)

    def no_verify(run_dir: str | Path, manifest_path: str | Path) -> object:
        raise AssertionError("validation mode called verify_held_out")

    def fake_load_model(run_dir: str | Path) -> object:
        loaded.append(str(run_dir))
        return model

    monkeypatch.setattr(dataset, "read_manifest", fake_read_manifest)
    monkeypatch.setattr(dataset, "split_groups", fake_split_groups)
    monkeypatch.setattr(demo, "verify_held_out", no_verify)
    monkeypatch.setattr(predictor, "load_model", fake_load_model)
    seen_masks = _install_predictor(monkeypatch, model)
    _fake_masks(monkeypatch)

    code = table.main(["--run-dir", "runs/run", "--manifest", str(manifest), "--on", "validation", "--cutoffs", "0.8"])

    assert code == 0
    assert loaded == ["runs/run"]
    assert len(seen_masks) == len(VALIDATION_FRAMES)
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "4 validation frames, overall accuracy 0.7500"
    assert "| 0.80 | 3 | 75.0% | 0 | 0.6667 |" in out


def test_default_test_mode_still_calls_verify_held_out_and_prints_held_out_header(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import totbb.inference.demo as demo
    import totbb.inference.predict as predictor

    model = object()
    verified: list[tuple[str, str]] = []

    def fake_verify(run_dir: str | Path, manifest_path: str | Path) -> tuple[object, tuple[Record, ...]]:
        verified.append((str(run_dir), str(manifest_path)))
        return model, VALIDATION_FRAMES

    def no_load_model(run_dir: str | Path) -> object:
        raise AssertionError("test mode called load_model directly")

    monkeypatch.setattr(demo, "verify_held_out", fake_verify)
    monkeypatch.setattr(predictor, "load_model", no_load_model)
    seen_masks = _install_predictor(monkeypatch, model)
    _fake_masks(monkeypatch)

    code = table.main(["--run-dir", "runs/run", "--manifest", "manifest.csv", "--cutoffs", "0.8"])

    assert code == 0
    assert verified == [("runs/run", "manifest.csv")]
    assert len(seen_masks) == len(VALIDATION_FRAMES)
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "4 held-out frames, overall accuracy 0.7500"
    assert "| 0.80 | 3 | 75.0% | 0 | 0.6667 |" in out
