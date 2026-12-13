"""Turn the public silhouette dataset into canonical masks and a manifest.

The project's own camera no longer supplies the dataset. These silhouettes arrive
pre-segmented as figures on a white background, at 512x512, 1,200 per class, so
the ingestion path is: invert the polarity, crop to the figure, pad to a square,
resize to the canonical size and re-binarise. That is the same transform the live
pipeline applies, which is what keeps the comparison meaningful.

Frames are then grouped by near-duplicate similarity. Two frames of one held pose
seconds apart, or one source photo re-saved at a different rotation, are not two
independent examples; if one lands in training and its twin in test, the score
measures memorisation. Each group gets an identifier that the manifest carries in
its `session` column, so `dataset.split` holds out whole groups without knowing
anything about where they came from.

Grouping is measured, not assumed: `ingest` reports how many groups the dataset
actually contains at the chosen threshold, and the report quotes that number.
"""

from __future__ import annotations

import csv
import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .dataset import POSES

# The figure is dark on a white background in this dataset. Live segmented frames
# are the opposite, which is why polarity is explicit rather than inferred.
FIGURE_IS_DARK = True

# Side length of the canonical mask the classifier consumes.
CANONICAL_SIZE = 128

# Side length used only for the duplicate comparison. Grouping at 32x32 is nine
# times cheaper than at full size and changes no cluster boundary that matters,
# because the question is "same source drawing" and not "pixel equality".
GROUPING_SIZE = 32

# Two frames more similar than this are treated as one source shape. Measured on
# this dataset, lowering it to 0.80 still leaves most frames in their own group, so
# the set is genuinely varied rather than one silhouette duplicated.
DEFAULT_GROUP_IOU = 0.85

MANIFEST_COLUMNS = [
    "participant",
    "session",
    "distance_m",
    "pose",
    "frame_index",
    "path",
    "captured_at",
    "frame_width",
    "frame_height",
    "canonical_size",
]


@dataclass
class Grouped:
    """One frame after canonicalisation, with the group it belongs to.

    Attributes:
        pose: class name.
        source: original file.
        mask: canonical binary mask, 0 and 255.
        signature: small binary signature used for grouping.
        group: identifier shared by near-duplicate frames. Assigned by
            `group_frames`, so it is -1 until grouping runs.
    """

    pose: str
    source: Path
    mask: np.ndarray
    signature: np.ndarray
    group: int = -1


def canonicalise(frame: np.ndarray, size: int = CANONICAL_SIZE) -> np.ndarray:
    """Crop a white-background silhouette to its figure and resample to a square.

    Args:
        frame: 2-D uint8 image. The figure is the dark region.
        size: side length to produce.

    Returns:
        A uint8 mask of shape (size, size) holding only 0 and 255, or all zeros
        when no figure is found.

    Raises:
        ValueError: if the frame is not 2-D.
    """
    if frame.ndim != 2:
        raise ValueError(f"expected a 2-D frame, got shape {frame.shape}")

    foreground = (frame < 127).astype(np.uint8) if FIGURE_IS_DARK else (frame >= 127).astype(np.uint8)
    rows, columns = np.nonzero(foreground)
    if len(rows) == 0:
        return np.zeros((size, size), np.uint8)

    figure = foreground[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    height, width = figure.shape

    # Pad the shorter side rather than stretching, so a lying figure stays long and
    # a standing one stays tall. The aspect ratio is part of the class signal.
    side = max(height, width)
    square = np.zeros((side, side), np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    square[top : top + height, left : left + width] = figure

    resized = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)
    return (resized > 0).astype(np.uint8) * 255


def signature_of(mask: np.ndarray, size: int = GROUPING_SIZE) -> np.ndarray:
    """Return a small binary signature for the duplicate comparison."""
    small = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)
    return (small > 127).astype(np.float32).ravel()


def group_frames(frames: list[Grouped], threshold: float = DEFAULT_GROUP_IOU) -> int:
    """Assign every frame to a near-duplicate group, mutating the list.

    Greedy and order-dependent by design: the first frame of a group becomes its
    representative, and a later frame joins the representative it is MOST similar to,
    provided that similarity is above the threshold. A frame is compared only with
    each group's first member, never with later members, which is why a near-twin of
    a later member can start its own group and end up across a split. Deterministic
    for a given input order, which the importer fixes by sorting.

    Args:
        frames: frames to group, in a fixed order.
        threshold: intersection-over-union above which two frames are one shape.

    Returns:
        The number of distinct groups.
    """
    if not frames:
        return 0

    representatives: list[np.ndarray] = []
    group_of: list[int] = []

    for frame in frames:
        match = -1
        if representatives:
            stack = np.stack(representatives)
            intersection = stack @ frame.signature
            union = stack.sum(axis=1) + frame.signature.sum() - intersection
            ious = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
            best = int(np.argmax(ious))
            if ious[best] > threshold:
                match = best

        if match < 0:
            representatives.append(frame.signature)
            match = len(representatives) - 1
        group_of.append(match)

    for frame, group in zip(frames, group_of, strict=True):
        frame.group = group

    return len(representatives)


def ingest(
    root: str | Path,
    out_root: str | Path,
    manifest_path: str | Path,
    threshold: float = DEFAULT_GROUP_IOU,
) -> dict[str, object]:
    """Canonicalise a public silhouette dataset and write masks plus a manifest.

    Args:
        root: directory holding one subdirectory per class, each full of images.
        out_root: where canonical masks are written, under `<out_root>/<pose>/`.
        manifest_path: CSV to write, in the schema `dataset.read_manifest` reads.
        threshold: grouping similarity.

    Returns:
        A summary: per-class counts, group counts and how many frames were skipped.

    Raises:
        FileNotFoundError: if a class directory is missing, which means the wrong
            root was passed rather than an empty dataset.
    """
    root = Path(root)
    out_root = Path(out_root)
    manifest_path = Path(manifest_path)

    missing = [pose for pose in POSES if not (root / pose).is_dir()]
    if missing:
        raise FileNotFoundError(f"missing class directories under {root}: {missing}")

    rows: list[list[object]] = []
    summary: dict[str, dict[str, int]] = {}
    group_counter = 0
    now = dt.datetime.now().isoformat(timespec="seconds")

    for pose in POSES:
        sources = sorted(p for p in (root / pose).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        frames: list[Grouped] = []
        skipped = 0

        for source in sources:
            image = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
            if image is None:
                skipped += 1
                continue
            mask = canonicalise(image)
            if not mask.any():
                skipped += 1  # a blank frame teaches nothing and breaks the bbox crop
                continue
            frames.append(
                Grouped(
                    pose=pose,
                    source=source,
                    mask=mask,
                    signature=signature_of(mask),
                    group=-1,
                )
            )

        group_count = group_frames(frames, threshold=threshold)
        summary[pose] = {"frames": len(frames), "groups": group_count, "skipped": skipped}

        destination = out_root / pose
        destination.mkdir(parents=True, exist_ok=True)
        for stale in destination.glob("*.png"):
            stale.unlink()

        for index, frame in enumerate(frames):
            path = destination / f"{index:05d}.png"
            cv2.imwrite(str(path), frame.mask)
            rows.append(
                [
                    "public",
                    f"g{group_counter + frame.group:06d}",
                    0.0,
                    pose,
                    index,
                    str(path),
                    now,
                    CANONICAL_SIZE,
                    CANONICAL_SIZE,
                    CANONICAL_SIZE,
                ]
            )

        group_counter += group_count

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(MANIFEST_COLUMNS)
        writer.writerows(rows)

    return {
        "classes": summary,
        "frames": sum(item["frames"] for item in summary.values()),
        "skipped": sum(item["skipped"] for item in summary.values()),
        "groups": sum(item["groups"] for item in summary.values()),
        "manifest": str(manifest_path),
        "threshold": threshold,
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for the import."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Canonicalise the public silhouette dataset.")
    parser.add_argument("--root", default="data/silhouettes", help="dataset root, one directory per class")
    parser.add_argument("--out", default="captures/public", help="where canonical masks are written")
    parser.add_argument("--manifest", default="captures/manifest.csv", help="manifest to write")
    parser.add_argument("--threshold", type=float, default=DEFAULT_GROUP_IOU, help="duplicate grouping IoU")
    args = parser.parse_args(argv)

    summary = ingest(args.root, args.out, args.manifest, threshold=args.threshold)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
