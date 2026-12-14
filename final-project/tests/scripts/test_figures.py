"""Tests for the figure script, driven by a synthetic record tree with the real keys.

Every record is written to `tmp_path`, so no test reads `runs/`. The expected
values are the values the builder put in the records: a figure that computes
anything of its own cannot pass. Every record holds different values, so a
figure wired to the wrong record cannot pass either.
"""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import cv2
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


mf = _load("make_figures")

CLASSES = ["standing", "sitting", "bending", "lying"]

NETWORK_MATRIX = [
    [8, 1, 1, 0],
    [2, 7, 1, 0],
    [0, 1, 8, 1],
    [0, 0, 2, 8],
]
RAW_IOU_MATRIX = [
    [9, 2, 1, 0],
    [1, 9, 1, 0],
    [0, 2, 9, 1],
    [0, 0, 1, 10],
]
TURNING_DTW_MATRIX = [
    [10, 3, 1, 0],
    [2, 10, 1, 0],
    [0, 3, 10, 1],
    [0, 0, 2, 11],
]

NETWORK_RECIPE = {"stage2_epochs": 20, "unfreeze_blocks": 8, "stage2_lr": 0.0001, "device": "cuda"}
NETWORK_EFFECTIVE = {
    "stage2_epochs": 20,
    "unfreeze_blocks": 8,
    "stage2_lr": 0.0001,
    "stage1_epochs": 5,
    "optimizer": "adam",
    "augment": True,
    "device": "cuda",
}
RAW_IOU_RECIPE = {"descriptor": "raw_iou", "points": 32, "band": 1, "scale": 40.0}
TURNING_DTW_RECIPE = {"descriptor": "turning_dtw", "points": 32, "band": 1, "scale": 40.0}

# Name, mean cross-validated accuracy and frame count of each synthetic recipe.
RANKING = (
    ("cv-x-e10-u4-adam-7e5-full", 0.88, 55),
    ("cv-x-e20-u8-adam-1e4-full", 0.92, 66),
    ("cv-x-e20-u8-adam-1e4-half", 0.90, 77),
)
RANKING_RECORD = "runs/crossed-grid/cv-x-e20-u8-adam-1e4-full/cv.json"

# The record paths are written out here, not read from the module under test, so a
# figure wired to the wrong record cannot keep the test in step with the mistake.
CONFIRM_PATH = "runs/confirm-crossed/cv-conf-e20-u8-adam-1e4/cv.json"
RAW_IOU_PATH = "runs/descriptors/cv-raw_iou/cv.json"
TURNING_DTW_PATH = "runs/descriptors/cv-turning_dtw/cv.json"
CNN_A_PATH = "runs/adaptation/cnn-a-lr1e-5-u1-test/curve.json"
CNN_B_PATH = "runs/adaptation/cnn-b-lr1e-4-u8-test/curve.json"
DESCRIPTOR_PATH = "runs/adaptation/descriptors-test/curve.json"
HISTORY_PATH = "runs/single-split/final/run.json"

# Label, record and method of every curve: the identity of each line in the chart.
EXPECTED_CURVES = (
    ("network, lr 1e-5, 1 block", CNN_A_PATH, "cnn"),
    ("network, lr 1e-4, 8 blocks", CNN_B_PATH, "cnn"),
    ("raw IoU", DESCRIPTOR_PATH, "raw_iou"),
    ("aligned IoU", DESCRIPTOR_PATH, "aligned_iou"),
    ("Hu moments", DESCRIPTOR_PATH, "hu"),
    ("turning DTW", DESCRIPTOR_PATH, "turning_dtw"),
)

CURVE_RECORDS = (
    (CNN_A_PATH, ["cnn"]),
    (CNN_B_PATH, ["cnn"]),
    (DESCRIPTOR_PATH, ["raw_iou", "aligned_iou", "hu", "turning_dtw"]),
)

# One set of draws per (record, method). No two curves share a mean, and the two
# network curves sit above every descriptor, so the zoomed panel has real work.
CURVE_VALUES: dict[tuple[str, str], dict[int, list[float]]] = {
    (CNN_A_PATH, "cnn"): {0: [0.80, 0.82], 5: [0.74, 0.76], 10: [0.78, 0.80]},
    (CNN_B_PATH, "cnn"): {0: [0.86, 0.88], 5: [0.82, 0.84], 10: [0.84, 0.86]},
    (DESCRIPTOR_PATH, "raw_iou"): {0: [0.40, 0.42], 5: [0.38, 0.40], 10: [0.39, 0.41]},
    (DESCRIPTOR_PATH, "aligned_iou"): {0: [0.52, 0.54], 5: [0.50, 0.52], 10: [0.51, 0.53]},
    (DESCRIPTOR_PATH, "hu"): {0: [0.33, 0.35], 5: [0.32, 0.34], 10: [0.33, 0.35]},
    (DESCRIPTOR_PATH, "turning_dtw"): {0: [0.61, 0.63], 5: [0.59, 0.60], 10: [0.60, 0.62]},
}

EXPECTED_SIZE = {
    "confusion-network.png": (720, 640),
    "confusion-raw-iou.png": (720, 640),
    "confusion-turning-dtw.png": (720, 640),
    "adaptation-curves.png": (1400, 600),
    "recipe-ranking.png": (900, 700),
    "training-curve.png": (800, 560),
}


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def shift(matrix: list[list[int]], delta: int) -> list[list[int]]:
    return [[cell + delta for cell in row] for row in matrix]


def cv_record(
    *,
    accuracy_mean: float,
    matrix: list[list[int]],
    frames_tested: int,
    recipe: dict,
    seeds: tuple[int, ...] = (0,),
    effective_recipe: dict | None = None,
) -> dict:
    record: dict = {
        "classes": CLASSES,
        "seeds": list(seeds),
        "pooled_confusion_matrix": matrix,
        "accuracy_mean": accuracy_mean,
        "frames_tested": frames_tested,
        "recipe": recipe,
    }
    if effective_recipe is not None:
        record["effective_recipe"] = effective_recipe
    return record


def curve_record(relative: str, methods: list[str]) -> dict:
    records = []
    for method in methods:
        values = CURVE_VALUES[(relative, method)]
        n_values = sorted(values)
        runs = [
            {
                "n": n,
                "draw": draw,
                "adaptation_frames": n,
                "accuracy": accuracy,
                "macro_f1": accuracy,
                "confusion_matrix": NETWORK_MATRIX,
            }
            for n in n_values
            for draw, accuracy in enumerate(values[n])
        ]
        records.append(
            {
                "method": method,
                "recipe": {"method": method},
                "runs": runs,
            }
        )
    return {
        "settings": {"n_values": sorted(curve_values_n(relative, methods)), "draws": 2},
        "base_run": None,
        "methods": records,
    }


def curve_values_n(relative: str, methods: list[str]) -> set[int]:
    return {n for method in methods for n in CURVE_VALUES[(relative, method)]}


def history_record() -> dict:
    return {
        "history": [
            {"stage": 1, "epoch": 1, "train_accuracy": 0.45, "val_accuracy": 0.41},
            {"stage": 1, "epoch": 2, "train_accuracy": 0.70, "val_accuracy": 0.62},
            {"stage": 2, "epoch": 1, "train_accuracy": 0.76, "val_accuracy": 0.67},
            {"stage": 2, "epoch": 2, "train_accuracy": 0.81, "val_accuracy": 0.73},
        ]
    }


def build_tree(root: Path) -> None:
    write_json(
        root / CONFIRM_PATH,
        cv_record(
            accuracy_mean=0.90,
            matrix=NETWORK_MATRIX,
            frames_tested=40,
            seeds=(3, 4),
            recipe=NETWORK_RECIPE,
            effective_recipe=NETWORK_EFFECTIVE,
        ),
    )
    write_json(
        root / RAW_IOU_PATH,
        cv_record(accuracy_mean=0.85, matrix=RAW_IOU_MATRIX, frames_tested=52, recipe=RAW_IOU_RECIPE),
    )
    write_json(
        root / TURNING_DTW_PATH,
        cv_record(accuracy_mean=0.80, matrix=TURNING_DTW_MATRIX, frames_tested=64, recipe=TURNING_DTW_RECIPE),
    )

    for relative, methods in CURVE_RECORDS:
        write_json(root / relative, curve_record(relative, methods))

    for index, (name, accuracy, frames) in enumerate(RANKING):
        write_json(
            root / "runs/crossed-grid" / name / "cv.json",
            cv_record(
                accuracy_mean=accuracy,
                matrix=shift(NETWORK_MATRIX, 1 + index),
                frames_tested=frames,
                recipe={"stage2_epochs": 20, "unfreeze_blocks": 8, "stage2_lr": 0.0001},
            ),
        )
    write_json(root / HISTORY_PATH, history_record())


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    build_tree(tmp_path)
    return tmp_path


def bump_confusion(root: Path, relative: str) -> None:
    path = root / relative
    data = json.loads(path.read_text())
    data["pooled_confusion_matrix"][0][0] += 1
    write_json(path, data)


def bump_curve(root: Path, relative: str) -> None:
    path = root / relative
    data = json.loads(path.read_text())
    for method in data["methods"]:
        for run in method["runs"]:
            run["accuracy"] = round(run["accuracy"] + 0.02, 3)
    write_json(path, data)


def bump_ranking(root: Path, relative: str) -> None:
    path = root / relative
    data = json.loads(path.read_text())
    data["accuracy_mean"] = data["accuracy_mean"] + 0.01
    write_json(path, data)


def bump_history(root: Path, relative: str) -> None:
    path = root / relative
    data = json.loads(path.read_text())
    for row in data["history"]:
        row["val_accuracy"] = round(row["val_accuracy"] + 0.01, 3)
    write_json(path, data)


SOURCE_CASES: list[tuple[str, str, Callable[[Path, str], None]]] = [
    (CONFIRM_PATH, "confusion-network.png", bump_confusion),
    (RAW_IOU_PATH, "confusion-raw-iou.png", bump_confusion),
    (TURNING_DTW_PATH, "confusion-turning-dtw.png", bump_confusion),
    (CNN_A_PATH, "adaptation-curves.png", bump_curve),
    (CNN_B_PATH, "adaptation-curves.png", bump_curve),
    (DESCRIPTOR_PATH, "adaptation-curves.png", bump_curve),
    (RANKING_RECORD, "recipe-ranking.png", bump_ranking),
    (HISTORY_PATH, "training-curve.png", bump_history),
]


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

    bump_confusion(tree, RAW_IOU_PATH)
    assert mf.main(["--root", str(tree), "--out", str(out)]) == 0

    for name in EXPECTED_SIZE:
        assert (out / name).is_file(), name
    assert (out / "confusion-raw-iou.png").read_bytes() != before["confusion-raw-iou.png"]


@pytest.mark.parametrize(("source", "figure", "bump"), SOURCE_CASES, ids=[case[0] for case in SOURCE_CASES])
def test_bumping_one_source_record_changes_exactly_its_figure(
    tree: Path, tmp_path: Path, source: str, figure: str, bump: Callable[[Path, str], None]
) -> None:
    out = tmp_path / "figures"
    assert mf.main(["--root", str(tree), "--out", str(out)]) == 0
    before = {name: (out / name).read_bytes() for name in EXPECTED_SIZE}

    bump(tree, source)
    assert mf.main(["--root", str(tree), "--out", str(out)]) == 0

    changed = {name for name in EXPECTED_SIZE if (out / name).read_bytes() != before[name]}
    assert changed == {figure}


def test_confusion_returns_record_values(tree: Path) -> None:
    data = mf.load_confusion(str(tree), CONFIRM_PATH)
    assert data is not None
    assert data.counts == NETWORK_MATRIX
    assert data.classes == CLASSES
    assert data.frames == 40
    assert getattr(data, "seeds", None) == 2


def test_confusion_title_names_the_method_and_recipe(tree: Path) -> None:
    titles = {
        relative: mf.confusion_title(mf.load_confusion(str(tree), relative))
        for relative in (CONFIRM_PATH, RAW_IOU_PATH, TURNING_DTW_PATH)
    }

    network = titles[CONFIRM_PATH]
    assert network.startswith("network:")
    assert "20 stage-2 epochs" in network
    assert "8 open blocks" in network
    assert "Adam" in network
    assert "0.0001" in network
    assert "40 frames at 2 seeds" in network

    raw_iou = titles[RAW_IOU_PATH]
    assert raw_iou.startswith("descriptor: raw_iou")
    assert "52 frames scored" in raw_iou

    turning_dtw = titles[TURNING_DTW_PATH]
    assert turning_dtw.startswith("descriptor: turning_dtw")
    assert "64 frames scored" in turning_dtw

    assert len(set(titles.values())) == 3


def test_adaptation_returns_record_means_and_standard_deviation(tree: Path) -> None:
    curves = mf.load_adaptation(str(tree))
    assert curves is not None
    assert len(curves) == len(EXPECTED_CURVES)

    for curve, (label, relative, method) in zip(curves, EXPECTED_CURVES, strict=True):
        values = CURVE_VALUES[(relative, method)]
        expected_n = sorted(values)
        assert curve.label == label
        assert curve.n == expected_n
        assert curve.mean == pytest.approx([statistics.fmean(values[n]) for n in expected_n])
        assert curve.std == pytest.approx([statistics.stdev(values[n]) for n in expected_n])


def test_network_curves_are_the_two_network_records(tree: Path) -> None:
    curves = mf.load_adaptation(str(tree))
    labels = [curve.label for curve in mf.network_curves(curves)]
    assert labels == ["network, lr 1e-5, 1 block", "network, lr 1e-4, 8 blocks"]


def test_adaptation_zoom_panel_covers_only_the_network_curves(tree: Path) -> None:
    curves = mf.load_adaptation(str(tree))
    low, high = mf.adaptation_zoom(curves)
    networks = mf.network_curves(curves)
    descriptors = [curve for curve in curves if curve not in networks]

    assert low < min(min(curve.mean) for curve in networks)
    assert high > max(max(curve.mean) for curve in networks)
    assert low > max(max(curve.mean) for curve in descriptors)
    assert (low, high) != (0.0, 1.0)


def test_ranking_axis_label_states_the_start_value_used(tree: Path) -> None:
    rows = mf.load_ranking(str(tree))
    start, label = mf.ranking_axis(rows)
    lowest = min(row.accuracy_mean for row in rows)

    assert start < lowest
    assert lowest - start <= 0.01
    assert f"{start:.3f}" in label
    assert label.startswith("mean accuracy")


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
    assert data.train_accuracy == [0.45, 0.70, 0.76, 0.81]
    assert data.val_accuracy == [0.41, 0.62, 0.67, 0.73]


def test_missing_record_exits_2_and_names_it_without_writing(
    tree: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tree / RAW_IOU_PATH).unlink()
    out = tmp_path / "figures"

    assert mf.main(["--root", str(tree), "--out", str(out)]) == 2

    captured = capsys.readouterr()
    assert RAW_IOU_PATH in (captured.out + captured.err)
    assert not out.exists() or not any(out.glob("*.png"))
