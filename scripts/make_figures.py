"""Draw the report figures from the saved run records, and compute nothing new.

Every plotted value is read from a record under `--root`: the pooled confusion
matrices, the adaptation curve means and spreads, the cross-validated recipe
means and the training history. This module never re-scores anything.

Data reading lives in the `load_*` functions, which return plain values and can
be tested without drawing. Drawing lives in the `draw_*` functions, one per
figure. `main` checks that every record exists before it writes a file.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

CONFIRM_RECORD = "runs/confirm-crossed/cv-conf-e20-u8-adam-1e4/cv.json"
RAW_IOU_RECORD = "runs/descriptors/cv-raw_iou/cv.json"
TURNING_DTW_RECORD = "runs/descriptors/cv-turning_dtw/cv.json"
HISTORY_RECORD = "runs/single-split/final/run.json"
RANKING_GLOB = "runs/crossed-grid/cv-*/cv.json"
INHERITED_RECIPE = "cv-x-e10-u4-adam-7e5-full"

CNN_A_RECORD = "runs/adaptation/cnn-a-lr1e-5-u1-test/curve.json"
CNN_B_RECORD = "runs/adaptation/cnn-b-lr1e-4-u8-test/curve.json"
DESCRIPTOR_RECORD = "runs/adaptation/descriptors-test/curve.json"

# (legend label, record, method name inside the record)
CURVE_SOURCES = (
    ("network, lr 1e-5, 1 block", CNN_A_RECORD, "cnn"),
    ("network, lr 1e-4, 8 blocks", CNN_B_RECORD, "cnn"),
    ("raw IoU", DESCRIPTOR_RECORD, "raw_iou"),
    ("aligned IoU", DESCRIPTOR_RECORD, "aligned_iou"),
    ("Hu moments", DESCRIPTOR_RECORD, "hu"),
    ("turning DTW", DESCRIPTOR_RECORD, "turning_dtw"),
)

# Fixed output size per file, in pixels. The tests assert these dimensions, so a
# change here is a deliberate change to the report layout.
SIZES = {
    "confusion-network.png": (720, 640),
    "confusion-raw-iou.png": (720, 640),
    "confusion-turning-dtw.png": (720, 640),
    "adaptation-curves.png": (900, 600),
    "recipe-ranking.png": (900, 700),
    "training-curve.png": (800, 560),
}

DPI = 100


@dataclass(frozen=True)
class Confusion:
    counts: list[list[int]]
    classes: list[str]
    frames: int
    seeds: int


@dataclass(frozen=True)
class Curve:
    label: str
    n: list[int]
    mean: list[float]
    std: list[float]


@dataclass(frozen=True)
class RankRow:
    name: str
    accuracy_mean: float
    inherited: bool


@dataclass(frozen=True)
class History:
    stage: list[int]
    epoch: list[int]
    train_accuracy: list[float]
    val_accuracy: list[float]


class MissingRecord(Exception):
    """A record the figures need is absent."""


def _read_json(root: str, relative: str) -> dict[str, Any]:
    path = Path(root) / relative
    if not path.is_file():
        raise MissingRecord(relative)
    with path.open() as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def load_confusion(root: str, relative: str) -> Confusion:
    """Return the pooled confusion counts, the class order and the frame count."""
    data = _read_json(root, relative)
    return Confusion(
        counts=data["pooled_confusion_matrix"],
        classes=data["classes"],
        frames=data["frames_tested"],
        seeds=len(data["seeds"]),
    )


def _spread(values: Sequence[float]) -> float:
    """Sample standard deviation; a single draw has no spread, so it counts as zero."""
    return statistics.stdev(values) if len(values) > 1 else 0.0


def load_adaptation(root: str) -> list[Curve]:
    """Return one curve per method: mean accuracy and its spread over draws at each N."""
    cache: dict[str, dict[str, Any]] = {}
    curves: list[Curve] = []
    for label, relative, method_name in CURVE_SOURCES:
        if relative not in cache:
            cache[relative] = _read_json(root, relative)
        data = cache[relative]
        methods = [entry for entry in data["methods"] if entry["method"] == method_name]
        if not methods:
            raise MissingRecord(f"{relative}: method {method_name}")
        runs = methods[0]["runs"]
        n_values = sorted({int(run["n"]) for run in runs})
        by_n = {n: [float(run["accuracy"]) for run in runs if int(run["n"]) == n] for n in n_values}
        curves.append(
            Curve(
                label=label,
                n=n_values,
                mean=[statistics.fmean(by_n[n]) for n in n_values],
                std=[_spread(by_n[n]) for n in n_values],
            )
        )
    return curves


def load_ranking(root: str) -> list[RankRow]:
    """Return every recipe of the crossed grid, best mean accuracy first."""
    rows: list[RankRow] = []
    for path in glob.glob(os.path.join(root, RANKING_GLOB)):
        data = _read_json(root, os.path.relpath(path, root))
        name = Path(path).parent.name
        rows.append(
            RankRow(
                name=name,
                accuracy_mean=float(data["accuracy_mean"]),
                inherited=name == INHERITED_RECIPE,
            )
        )
    rows.sort(key=lambda row: (-row.accuracy_mean, row.name))
    return rows


def load_history(root: str) -> History:
    """Return the per-epoch training and validation accuracy of the final model."""
    data = _read_json(root, HISTORY_RECORD)
    history = data["history"]
    return History(
        stage=[int(row["stage"]) for row in history],
        epoch=[int(row["epoch"]) for row in history],
        train_accuracy=[float(row["train_accuracy"]) for row in history],
        val_accuracy=[float(row["val_accuracy"]) for row in history],
    )


def _canvas(name: str) -> tuple[Figure, Axes]:
    width, height = SIZES[name]
    figure, axes = plt.subplots(figsize=(width / DPI, height / DPI), dpi=DPI)
    return figure, axes


def _save(figure: Figure, path: str) -> None:
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def draw_confusion(data: Confusion, path: str, name: str) -> None:
    """Draw a row-normalised confusion matrix with the raw count in every cell."""
    figure, axes = _canvas(name)
    counts = np.asarray(data.counts, dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)

    image = axes.imshow(shares, cmap="Blues", vmin=0.0, vmax=1.0)
    for row in range(counts.shape[0]):
        for column in range(counts.shape[1]):
            dark_cell = shares[row, column] > 0.5
            axes.text(
                column,
                row,
                f"{int(counts[row, column])}",
                ha="center",
                va="center",
                color="white" if dark_cell else "black",
            )

    ticks = range(len(data.classes))
    axes.set_xticks(ticks, data.classes, rotation=45, ha="right")
    axes.set_yticks(ticks, data.classes)
    axes.set_xlabel("predicted pose")
    axes.set_ylabel("true pose")
    predictions = sum(sum(row) for row in data.counts)
    if data.seeds > 1:
        axes.set_title(f"{data.frames} frames at {data.seeds} seeds ({predictions} predictions)")
    else:
        axes.set_title(f"{data.frames} frames scored")
    figure.colorbar(image, ax=axes, label="share of the true pose")
    _save(figure, path)


def draw_adaptation(curves: list[Curve], path: str) -> None:
    """Draw mean accuracy against N, with a band of one sample standard deviation."""
    figure, axes = _canvas("adaptation-curves.png")
    for curve in curves:
        n = np.asarray(curve.n, dtype=float)
        mean = np.asarray(curve.mean, dtype=float)
        std = np.asarray(curve.std, dtype=float)
        axes.plot(n, mean, marker="o", label=curve.label)
        axes.fill_between(n, mean - std, mean + std, alpha=0.2)

    axes.set_xlabel("adaptation frames N")
    axes.set_ylabel("mean accuracy on the scored frames")
    axes.set_title("Adaptation cost: network recipes and descriptors")
    axes.set_ylim(0.0, 1.0)
    axes.grid(alpha=0.3)
    axes.legend(fontsize=8, ncol=2, loc="lower right")
    _save(figure, path)


def _short_recipe(name: str) -> str:
    """Turn cv-x-e20-u8-adam-1e4-full into a short readable label."""
    parts = name.removeprefix("cv-x-").split("-")
    if len(parts) != 5:
        return name
    epochs, blocks, optimiser, rate, dose = parts
    optimiser_label = {"adam": "Adam", "adafactor": "Adafactor"}.get(optimiser, optimiser)
    return f"{epochs[1:]} ep · {blocks[1:]} blocks · {optimiser_label} {rate} · {dose}"


def draw_ranking(rows: list[RankRow], path: str) -> None:
    """Draw the recipes ranked by mean accuracy, with the inherited recipe marked."""
    figure, axes = _canvas("recipe-ranking.png")
    labels = [_short_recipe(row.name) for row in rows]
    values = [row.accuracy_mean for row in rows]
    positions = list(range(len(rows)))
    colors = ["#c0392b" if row.inherited else "#4c72b0" for row in rows]

    axes.barh(positions, values, color=colors)
    axes.set_yticks(positions, labels, fontsize=7)
    axes.invert_yaxis()
    axes.set_xlabel("mean accuracy over the cross-validation runs")
    axes.set_title("Cross-validated recipes, best first")
    for row, position in zip(rows, positions, strict=True):
        if row.inherited:
            axes.annotate(
                "inherited recipe",
                xy=(row.accuracy_mean, position),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color="#c0392b",
            )
    _save(figure, path)


def draw_history(data: History, path: str) -> None:
    """Draw train and validation accuracy per epoch, with the stage boundary marked."""
    figure, axes = _canvas("training-curve.png")
    steps = list(range(1, len(data.epoch) + 1))
    axes.plot(steps, data.train_accuracy, marker=".", label="train accuracy")
    axes.plot(steps, data.val_accuracy, marker=".", label="validation accuracy")

    boundary = next((index for index, stage in enumerate(data.stage) if stage != data.stage[0]), None)
    if boundary is not None:
        axes.axvline(boundary + 0.5, color="grey", linestyle="--")
        axes.annotate("backbone unfrozen", xy=(boundary + 0.6, 0.02), fontsize=8, color="grey")

    axes.set_xlabel("epoch (stage 1, then stage 2)")
    axes.set_ylabel("accuracy")
    axes.set_title("Final model: accuracy per epoch")
    axes.set_ylim(0.0, 1.0)
    axes.grid(alpha=0.3)
    axes.legend(fontsize=8, loc="lower right")
    _save(figure, path)


def _missing(root: str) -> list[str]:
    """List every record the six figures need that is not on disk."""
    required = [
        CONFIRM_RECORD,
        RAW_IOU_RECORD,
        TURNING_DTW_RECORD,
        CNN_A_RECORD,
        CNN_B_RECORD,
        DESCRIPTOR_RECORD,
        HISTORY_RECORD,
    ]
    missing = [relative for relative in required if not (Path(root) / relative).is_file()]
    if not glob.glob(os.path.join(root, RANKING_GLOB)):
        missing.append(RANKING_GLOB)
    return missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="folder that holds runs/")
    parser.add_argument("--out", default="docs/images", help="folder that receives the PNGs")
    args = parser.parse_args(argv)

    root = args.root
    missing = _missing(root)
    if missing:
        for relative in missing:
            print(f"make_figures: missing record: {relative}", file=sys.stderr)
        return 2

    network = load_confusion(root, CONFIRM_RECORD)
    raw_iou = load_confusion(root, RAW_IOU_RECORD)
    turning_dtw = load_confusion(root, TURNING_DTW_RECORD)
    curves = load_adaptation(root)
    ranking = load_ranking(root)
    history = load_history(root)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    draw_confusion(network, str(out / "confusion-network.png"), "confusion-network.png")
    draw_confusion(raw_iou, str(out / "confusion-raw-iou.png"), "confusion-raw-iou.png")
    draw_confusion(turning_dtw, str(out / "confusion-turning-dtw.png"), "confusion-turning-dtw.png")
    draw_adaptation(curves, str(out / "adaptation-curves.png"))
    draw_ranking(ranking, str(out / "recipe-ranking.png"))
    draw_history(history, str(out / "training-curve.png"))

    print(f"6 figures written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
