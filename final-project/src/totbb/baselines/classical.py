"""One-nearest-neighbour pose classification over the four hand-made descriptors.

Single responsibility: score a test split by the pose of the closest training
frame, and wrap that in the call shape `totbb.training.crossval.cross_validate` expects.

There is nothing to fit. The training frames are the templates; a test frame
takes the pose of the template with the smallest descriptor distance. Ties go to
the first template in the order given, which is fixed by the fold, so a run is
deterministic. Nothing here uses a GPU or a random number, which is why the
command line runs with the single seed 0.

Run it with:

    python -m totbb.baselines.classical --manifest captures/manifest.csv --descriptor raw_iou
    python -m totbb.baselines.classical --manifest captures/manifest.csv --descriptor all
    python -m totbb.baselines.classical --manifest captures/manifest.csv --descriptor hu --single-split --on validation
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...training.crossval import cross_validate as run_cross_validation
from ...training.crossval import format_result, macro_f1, purge_fold
from ...data.dataset import POSES, Record, read_manifest, split_groups
from .descriptors import (
    DEFAULT_BAND,
    DEFAULT_POINTS,
    DEFAULT_SCALE,
    DESCRIPTOR_NAMES,
    pairwise,
    prepare,
    recipe,
)
from ...training.layout import LayoutError, require_experiment_folder

# The only seed a descriptor run needs: 1-nearest-neighbour draws no random
# number, so a second seed would repeat the first run exactly.
SEEDS = (0,)


def _score(predicted: NDArray[np.int64], test: Sequence[Record]) -> dict[str, Any]:
    """Build the test record from predicted class indices.

    Accuracy and macro-F1 are computed from the confusion matrix, because
    `cross_validate` checks that the reported numbers agree with it.
    """
    matrix = np.zeros((len(POSES), len(POSES)), np.int64)
    for record, guess in zip(test, predicted, strict=True):
        matrix[POSES.index(record.pose), int(guess)] += 1
    correct = int(np.trace(matrix))
    return {
        "accuracy": correct / len(test) if len(test) else 0.0,
        "macro_f1": macro_f1(matrix.tolist()),
        "confusion_matrix": matrix.tolist(),
        "classes": list(POSES),
    }


def fit(
    train: Sequence[Record],
    validation: Sequence[Record],
    test: Sequence[Record],
    out_dir: Path,
    seed: int = 0,
    descriptor: str = "raw_iou",
    points: int = DEFAULT_POINTS,
    band: int = DEFAULT_BAND,
    scale: float = DEFAULT_SCALE,
) -> dict[str, Any]:
    """Classify `test` by the pose of its nearest training frame.

    Has the call shape of `totbb.training.train.fine_tune`, so `cross_validate` can run
    it unchanged. `validation` is accepted and not used: a nearest-neighbour
    classifier has no setting to choose on it.

    Args:
        train: templates; their poses are the only labels used.
        validation: ignored; present for the common call shape.
        test: frames to classify.
        out_dir: directory for this run's `run.json`. Created if absent.
        seed: accepted and ignored, so a run repeats exactly.
        descriptor: one of `totbb.baselines.descriptors.DESCRIPTOR_NAMES`.
        points: turning-angle samples, for `turning_dtw`.
        band: Sakoe-Chiba radius, for `turning_dtw`.
        scale: square root of the normalised area, for `aligned_iou`.

    Returns:
        A run record with `test` (accuracy, macro-F1, confusion matrix,
        classes), `selection`, an empty `history`, and the `recipe` that names
        the descriptor and every parameter it used.

    Raises:
        ValueError: if `train` is empty, or a mask cannot be represented by the
            descriptor.
    """
    del validation, seed  # no setting is chosen and no random number is drawn
    if not train:
        raise ValueError("1-nearest-neighbour needs at least one training frame")

    settings = recipe(descriptor, points=points, band=band, scale=scale)
    templates = prepare(train, descriptor, points=points, scale=scale)
    queries = prepare(test, descriptor, points=points, scale=scale)
    distances = pairwise(queries, templates, descriptor, band=band)
    nearest = np.argmin(distances, axis=1) if len(test) else np.zeros(0, np.int64)
    predicted = np.array([train[int(index)].label for index in nearest], np.int64)

    record: dict[str, Any] = {
        "test": _score(predicted, test),
        "selection": {
            "descriptor": descriptor,
            "on": "none",
            "reason": "1-nearest-neighbour has nothing to fit or select",
        },
        "history": [],
        "recipe": settings,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def _format_confusion(matrix: Sequence[Sequence[int]]) -> str:
    """Render a confusion matrix with class names, true by predicted."""
    width = max(len(pose) for pose in POSES)
    header = " " * (width + 2) + "  ".join(pose[:4].rjust(4) for pose in POSES)
    lines = [header]
    for pose, row in zip(POSES, matrix, strict=True):
        lines.append(f"{pose.ljust(width)}  " + "  ".join(str(value).rjust(4) for value in row))
    return "\n".join(lines)


def _single_split(
    records: Sequence[Record],
    descriptors: Sequence[str],
    on: str,
    points: int,
    band: int,
    scale: float,
) -> None:
    """Score each descriptor once on the group split's validation or test set."""
    split = split_groups(list(records))
    train = split.train
    scored = split.validation if on == "validation" else split.test
    for name in descriptors:
        print(f"\ndescriptor {name} on {on}: {len(scored)} frames, {len(train)} templates")
        with tempfile.TemporaryDirectory(prefix="totbb-classical-") as scratch:
            record = fit(
                train,
                split.validation,
                scored,
                Path(scratch),
                descriptor=name,
                points=points,
                band=band,
                scale=scale,
            )
        result = record["test"]
        print(f"accuracy  {result['accuracy']:.4f}")
        print(f"macro-F1  {result['macro_f1']:.4f}")
        print("confusion matrix (true by predicted):")
        print(_format_confusion(result["confusion_matrix"]))


def _cross_validate(
    records: Sequence[Record],
    descriptors: Sequence[str],
    k: int,
    purge: float,
    purge_drop: str,
    out: str | None,
    points: int,
    band: int,
    scale: float,
) -> None:
    """Run group k-fold cross-validation for each descriptor, writing `cv.json`."""
    hook = purge_fold(purge, purge_drop) if purge > 0 else None
    for name in descriptors:
        directory = Path(out) / f"cv-{name}" if out else Path("runs") / "descriptors" / f"cv-{name}"
        require_experiment_folder(directory)
        print(f"\ndescriptor {name}: {directory}")
        result = run_cross_validation(
            records,
            fit,
            k=k,
            seeds=SEEDS,
            out_dir=directory,
            purge=hook,
            descriptor=name,
            points=points,
            band=band,
            scale=scale,
        )
        print(format_result(result))


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(
        description="1-nearest-neighbour pose recognition with hand-made shape descriptors.",
    )
    parser.add_argument("--manifest", default="captures/manifest.csv", help="capture manifest")
    parser.add_argument(
        "--descriptor",
        choices=(*DESCRIPTOR_NAMES, "all"),
        required=True,
        help="descriptor to score, or all four",
    )
    parser.add_argument("--k", type=int, default=5, help="number of cross-validation folds")
    parser.add_argument("--purge", type=float, default=0.85, help="drop near-twins at or above this IoU (0 = off)")
    parser.add_argument("--purge-drop", choices=("heldout", "train"), default="heldout")
    parser.add_argument(
        "--out",
        default=None,
        help="cross-validation root; each descriptor writes to <out>/cv-<descriptor>",
    )
    parser.add_argument("--single-split", action="store_true", help="score one group split instead of cross-validating")
    parser.add_argument(
        "--on",
        choices=("validation", "test"),
        default="validation",
        help="with --single-split, which held-out set to score",
    )
    parser.add_argument("--points", type=int, default=DEFAULT_POINTS, help="turning-angle samples")
    parser.add_argument("--band", type=int, default=DEFAULT_BAND, help="Sakoe-Chiba band radius for DTW")
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE, help="square root of normalised area")
    args = parser.parse_args(argv)

    if args.k < 2:
        parser.error(f"--k must be at least 2, got {args.k}")
    if not 0.0 <= args.purge <= 1.0:
        parser.error(f"--purge must be between 0 and 1 (0 = off), got {args.purge}")
    if args.points < 3:
        parser.error(f"--points must be at least 3, got {args.points}")
    if args.band < 0:
        parser.error(f"--band must not be negative, got {args.band}")
    if args.scale <= 0:
        parser.error(f"--scale must be positive, got {args.scale}")
    if args.single_split and args.out is not None:
        parser.error("--out is for cross-validation; --single-split writes no result")

    descriptors = list(DESCRIPTOR_NAMES) if args.descriptor == "all" else [args.descriptor]
    records = read_manifest(args.manifest)

    try:
        if args.single_split:
            _single_split(records, descriptors, args.on, args.points, args.band, args.scale)
        else:
            _cross_validate(
                records,
                descriptors,
                args.k,
                args.purge,
                args.purge_drop,
                args.out,
                args.points,
                args.band,
                args.scale,
            )
    except (LayoutError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
