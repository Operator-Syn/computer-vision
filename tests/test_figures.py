"""Tests for the figure script, driven by a synthetic record tree with the real keys.

Every record is written to `tmp_path`, so no test reads `runs/`. The expected
values are the values the builder put in the records: a figure that computes
anything of its own cannot pass.
"""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path
from types import ModuleType

import cv2
import pytest


def _load(name: str) -> ModuleType:
    """Load a script from scripts/ by path; scripts/ is not a package."""
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mf = _load("make_figures")

CLASSES = ["standing", "sitting", "bending", "lying"]

CONFUSION = [
    [8, 1, 1, 0],
    [2, 7, 1, 0],
    [0, 1, 8, 1],
    [0, 0, 2, 8],
]

EXPECTED_SIZE = {
    "confusion-network.png": (720, 640),
    "confusion-raw-iou.png": (720, 640),
    "confusion-turning-dtw.png": (720, 640),
    "adaptation-curves.png": (900, 600),
    "recipe-ranking.png": (900, 700),
    "training-curve.png": (800, 560),
}


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def cv_record(accuracy_mean: float) -> dict:
    return {
        "classes": CLASSES,
        "seeds": [0],
        "pooled_confusion_matrix": CONFUSION,
        "accuracy_mean": accuracy_mean,
        "frames_tested": sum(sum(row) for row in CONFUSION),
    }


def curve_values() -> dict[int, list[float]]:
    return {0: [0.80, 0.82], 5: [0.70, 0.74], 10: [0.75, 0.79]}


def curve_record(methods: list[str]) -> dict:
    values = curve_values()
    n_values = sorted(values)
    records = []
    for method in methods:
        runs = []
        for n in n_values:
            for draw, accuracy in enumerate(values[n]):
                runs.append(
                    {
                        "n": n,
                        "draw": draw,
                        "adaptation_frames": n,
                        "accuracy": accuracy,
                        "macro_f1": accuracy,
                        "confusion_matrix": CONFUSION,
                    }
                )
        records.append(
            {
                "method": method,
                "recipe": {"method": method},
                "runs": runs,
            }
        )
    return {
        "settings": {"n_values": n_values, "draws": 2},
        "base_run": None,
        "methods": records,
    }


def history_record() -> dict:
    return {
        "history": [
            {"stage": 1, "epoch": 1, "train_accuracy": 0.5, "val_accuracy": 0.4},
            {"stage": 1, "epoch": 2, "train_accuracy": 0.7, "val_accuracy": 0.6},
            {"stage": 2, "epoch": 1, "train_accuracy": 0.75, "val_accuracy": 0.65},
            {"stage": 2, "epoch": 2, "train_accuracy": 0.8, "val_accuracy": 0.7},
        ]
    }


def build_tree(root: Path) -> None:
    write_json(root / mf.CONFIRM_RECORD, cv_record(0.90))
    write_json(root / mf.RAW_IOU_RECORD, cv_record(0.85))
    write_json(root / mf.TURNING_DTW_RECORD, cv_record(0.80))
    by_path: dict[str, list[str]] = {}
    for _, relative, method in mf.CURVE_SOURCES:
        by_path.setdefault(relative, [])
        if method not in by_path[relative]:
            by_path[relative].append(method)
    for relative, methods in by_path.items():
        write_json(root / relative, curve_record(methods))
    for name, accuracy in [
        ("cv-x-e10-u4-adam-7e5-full", 0.88),
        ("cv-x-e20-u8-adam-1e4-full", 0.92),
        ("cv-x-e20-u8-adam-1e4-half", 0.90),
    ]:
        write_json(root / "runs/crossed-grid" / name / "cv.json", cv_record(accuracy))
    write_json(root / mf.HISTORY_RECORD, history_record())


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    build_tree(tmp_path)
    return tmp_path


def test_writes_every_named_figure_with_expected_pixels(tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "figures"
    assert mf.main(["--root", str(tree), "--out", str(out)]) == 0

    for name, (width, height) in EXPECTED_SIZE.items():
        path = out / name
        assert path.is_file(), name
        image = cv2.imread(str(path))
        assert image is not None, name
        assert image.shape == (height, width, 3), (name, image.shape)
        assert image.size > 0


def test_second_run_overwrites_every_figure(tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "figures"
    assert mf.main(["--root", str(tree), "--out", str(out)]) == 0
    before = {name: (out / name).read_bytes() for name in EXPECTED_SIZE}

    changed = cv_record(0.85)
    changed["pooled_confusion_matrix"] = [[cell + 1 for cell in row] for row in CONFUSION]
    write_json(tree / mf.RAW_IOU_RECORD, changed)
    assert mf.main(["--root", str(tree), "--out", str(out)]) == 0

    for name in EXPECTED_SIZE:
        assert (out / name).is_file(), name
    assert (out / "confusion-raw-iou.png").read_bytes() != before["confusion-raw-iou.png"]


def test_confusion_returns_record_values(tree: Path) -> None:
    data = mf.load_confusion(str(tree), mf.CONFIRM_RECORD)
    assert data is not None
    assert data.counts == CONFUSION
    assert data.classes == CLASSES
    assert data.frames == sum(sum(row) for row in CONFUSION)
    assert getattr(data, "seeds", None) == 1


def test_adaptation_returns_record_means_and_standard_deviation(tree: Path) -> None:
    curves = mf.load_adaptation(str(tree))
    assert curves is not None
    labels = {curve.label: curve for curve in curves}
    assert len(labels) == len(mf.CURVE_SOURCES)

    expected_n = sorted(curve_values())
    expected_mean = [statistics.fmean(curve_values()[n]) for n in expected_n]
    expected_std = [statistics.stdev(curve_values()[n]) for n in expected_n]
    for curve in labels.values():
        assert curve.n == expected_n
        assert curve.mean == pytest.approx(expected_mean)
        assert curve.std == pytest.approx(expected_std)


def test_ranking_is_sorted_and_marks_the_inherited_recipe(tree: Path) -> None:
    rows = mf.load_ranking(str(tree))
    assert rows is not None
    assert [row.name for row in rows] == [
        "cv-x-e20-u8-adam-1e4-full",
        "cv-x-e20-u8-adam-1e4-half",
        "cv-x-e10-u4-adam-7e5-full",
    ]
    assert [row.accuracy_mean for row in rows] == pytest.approx([0.92, 0.90, 0.88])
    marked = [row.name for row in rows if row.inherited]
    assert marked == [mf.INHERITED_RECIPE]


def test_history_returns_the_recorded_series(tree: Path) -> None:
    data = mf.load_history(str(tree))
    assert data is not None
    assert data.stage == [1, 1, 2, 2]
    assert data.epoch == [1, 2, 1, 2]
    assert data.train_accuracy == [0.5, 0.7, 0.75, 0.8]
    assert data.val_accuracy == [0.4, 0.6, 0.65, 0.7]


def test_missing_record_exits_2_and_names_it_without_writing(
    tree: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tree / mf.RAW_IOU_RECORD).unlink()
    out = tmp_path / "figures"

    assert mf.main(["--root", str(tree), "--out", str(out)]) == 2

    captured = capsys.readouterr()
    assert mf.RAW_IOU_RECORD in (captured.out + captured.err)
    assert not out.exists() or not any(out.glob("*.png"))
