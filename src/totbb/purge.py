"""Remove near-twin frames that straddle the train / held-out boundary.

Single responsibility: given a finished `Split`, drop the frames whose near
duplicate sits on the other side, so a held-out score is not a memorisation score.

Why a separate step: `public.group_frames` compares a frame only with each
group's first member, so a twin of a later member starts its own group and can
land across the split. Merging such groups transitively (connected components)
chains one frame to the next and collapses the corpus into a few huge clusters,
which would make the split meaningless. Purging avoids both problems: nothing is
merged, and each frame is judged only by its single nearest neighbour on the
other side of the boundary.

The similarity is the 32x32 binary-signature IoU that grouping already uses, so
"twin" means the same thing in both places.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .audit import minimum_detectable_difference
from .dataset import POSES, Record, Split, read_manifest, split_groups
from .public import GROUPING_SIZE, signature_of

DROP_MODES = ("heldout", "train")

# The three sets that are compared against train. Order is the Split field order.
HELDOUT_SETS = ("validation", "adaptation_pool", "test")

# Rows of signatures multiplied against the reference matrix at once. Bounds the
# similarity block at CHUNK x reference-size floats instead of a full N x M matrix.
CHUNK = 512


@dataclass(frozen=True)
class PurgeReport:
    """What a purge removed.

    Attributes:
        threshold: signature IoU at or above which a frame was removed.
        drop: which side was purged, `"heldout"` or `"train"`.
        before: frames per set before the purge.
        after: frames per set after the purge.
        removed_per_class: for each set, the number of removed frames per pose.
    """

    threshold: float
    drop: str
    before: dict[str, int]
    after: dict[str, int]
    removed_per_class: dict[str, dict[str, int]]

    def summary(self) -> dict[str, object]:
        """Return the report as plain dicts, ready for `json.dumps`."""
        return {
            "threshold": self.threshold,
            "drop": self.drop,
            "before": dict(self.before),
            "after": dict(self.after),
            "removed_per_class": {name: dict(counts) for name, counts in self.removed_per_class.items()},
        }


def _signatures(records: tuple[Record, ...]) -> np.ndarray:
    """Stack the grouping signature of every record into one (n, size*size) matrix.

    Raises:
        FileNotFoundError: if a mask cannot be read. A missing file would
            otherwise be an all-zero signature that matches nothing, silently
            keeping a frame that was never compared.
    """
    rows = []
    for record in records:
        mask = cv2.imread(str(record.path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"cannot read mask {record.path}")
        rows.append(signature_of(mask))
    if not rows:
        return np.zeros((0, GROUPING_SIZE * GROUPING_SIZE), np.float32)
    return np.stack(rows)


def _nearest_iou(queries: np.ndarray, references: np.ndarray) -> np.ndarray:
    """Return, per query row, the highest IoU against any reference row.

    Signatures are 0/1, so the intersection of two is their dot product and the
    union follows from the pixel counts. Rows are processed in chunks so memory
    stays bounded however large the sets are.

    Args:
        queries: (n, d) binary signatures.
        references: (m, d) binary signatures.

    Returns:
        (n,) array of nearest-neighbour IoU; zeros when `references` is empty.
        Two empty signatures have an undefined IoU and count as 0, matching
        `public.group_frames`.
    """
    best = np.zeros(len(queries), np.float64)
    if len(references) == 0:
        return best
    reference_area = references.sum(axis=1, dtype=np.float64)
    for start in range(0, len(queries), CHUNK):
        block = queries[start : start + CHUNK]
        # Pixel counts are exact in float32, but the quotient is taken in float64
        # so an IoU of exactly 17/20 compares equal to a threshold of 0.85 instead
        # of landing one float32 step below it and escaping the purge.
        intersection = (block @ references.T).astype(np.float64)
        union = block.sum(axis=1, dtype=np.float64)[:, None] + reference_area[None, :] - intersection
        iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        best[start : start + CHUNK] = iou.max(axis=1)
    return best


def _check_arguments(threshold: float, drop: str) -> None:
    if drop not in DROP_MODES:
        raise ValueError(f"drop must be one of {DROP_MODES}, got {drop!r}")
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")


def _counts(records: tuple[Record, ...]) -> dict[str, int]:
    return {pose: sum(1 for r in records if r.pose == pose) for pose in POSES}


def purge_split(split: Split, threshold: float = 0.85, drop: str = "heldout") -> tuple[Split, PurgeReport]:
    """Remove frames whose nearest neighbour across the train boundary is a twin.

    Args:
        split: the split to purge. It is not modified.
        threshold: signature IoU at or above which a frame counts as a twin,
            in (0, 1].
        drop: `"heldout"` removes twins from validation, adaptation pool and
            test and leaves train unchanged. `"train"` leaves those three sets
            unchanged and removes from train every frame with a twin in any of
            them.

    Returns:
        The purged split, with survivors in their original order, and a report.

    Raises:
        ValueError: if `drop` is unknown, if `threshold` is outside (0, 1], or if
            the purge would remove every frame of a class from a set that had
            that class. The message names the class and the set. Test and
            validation are checked in both modes; train is checked too, because
            a class missing from training is as fatal as one missing from test.
        FileNotFoundError: if a mask file cannot be read.
    """
    _check_arguments(threshold, drop)

    sets = {
        "train": split.train,
        "validation": split.validation,
        "adaptation_pool": split.adaptation_pool,
        "test": split.test,
    }
    signatures = {name: _signatures(records) for name, records in sets.items()}
    heldout_names = HELDOUT_SETS

    if drop == "heldout":
        # Each held-out frame against all of train.
        removing = {name: _nearest_iou(signatures[name], signatures["train"]) >= threshold for name in heldout_names}
    else:
        # Each train frame against all held-out frames pooled together.
        pooled = np.concatenate([signatures[name] for name in heldout_names])
        removing = {"train": _nearest_iou(signatures["train"], pooled) >= threshold}

    kept: dict[str, tuple[Record, ...]] = {}
    removed_per_class: dict[str, dict[str, int]] = {}
    for name, records in sets.items():
        flags = removing.get(name)
        if flags is None:
            kept[name] = records
            continue
        kept[name] = tuple(r for r, gone in zip(records, flags) if not gone)
        removed_per_class[name] = {
            pose: sum(1 for r, gone in zip(records, flags) if gone and r.pose == pose) for pose in POSES
        }
        before_counts, after_counts = _counts(records), _counts(kept[name])
        for pose in POSES:
            if before_counts[pose] > 0 and after_counts[pose] == 0:
                raise ValueError(
                    f"purging at threshold {threshold} with drop={drop!r} would leave class "
                    f"{pose!r} with no frames in {name}"
                )

    report = PurgeReport(
        threshold=threshold,
        drop=drop,
        before={name: len(records) for name, records in sets.items()},
        after={name: len(records) for name, records in kept.items()},
        removed_per_class=removed_per_class,
    )
    return Split(kept["train"], kept["validation"], kept["adaptation_pool"], kept["test"]), report


def residual_neighbour_iou(split: Split, drop: str = "heldout") -> float:
    """Return the highest cross-boundary IoU left in a split.

    A fresh measurement from the mask files, independent of the purge that
    produced the split, so it can be asserted against the threshold.

    Args:
        split: the split to measure.
        drop: unused for the value, accepted for symmetry with `purge_split`; the
            train / held-out boundary is the same in both modes, and IoU is
            symmetric.

    Returns:
        The largest IoU between any train frame and any validation, pool or test
        frame; 0.0 when either side is empty.

    Raises:
        ValueError: if `drop` is unknown.
    """
    if drop not in DROP_MODES:
        raise ValueError(f"drop must be one of {DROP_MODES}, got {drop!r}")
    heldout = split.validation + split.adaptation_pool + split.test
    nearest = _nearest_iou(_signatures(heldout), _signatures(split.train))
    return float(nearest.max()) if len(nearest) else 0.0


def _format_table(rows: list[tuple[str, Split, PurgeReport]], original: Split) -> str:
    """Render the per-mode comparison as fixed-width text."""
    lines = [f"{'':10s} {'set':16s} {'before':>7s} {'after':>7s} {'removed':>8s}  per class removed"]
    for label, _, report in rows:
        for name, removed in report.removed_per_class.items():
            per_class = " ".join(f"{pose}={count}" for pose, count in removed.items())
            lines.append(
                f"{label:10s} {name:16s} {report.before[name]:7d} {report.after[name]:7d} "
                f"{report.before[name] - report.after[name]:8d}  {per_class}"
            )
    lines.append("")
    lines.append(f"{'unpurged':10s} test frames {len(original.test):5d}  smallest distinguishable gap "
                 f"{minimum_detectable_difference(len(original.test)):.3f}")
    for label, result, _ in rows:
        lines.append(
            f"{label:10s} test frames {len(result.test):5d}  smallest distinguishable gap "
            f"{minimum_detectable_difference(len(result.test)):.3f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run both purge modes on a manifest and print what each would remove."""
    parser = argparse.ArgumentParser(description="Show what near-twin purging removes from the split.")
    parser.add_argument("--manifest", default="captures/manifest.csv", help="manifest written by ingestion")
    parser.add_argument("--threshold", type=float, default=0.85, help="signature IoU at or above which a frame is a twin")
    args = parser.parse_args(argv)

    original = split_groups(read_manifest(Path(args.manifest)))
    rows = []
    for drop in DROP_MODES:
        result, report = purge_split(original, threshold=args.threshold, drop=drop)
        # Re-measure from the files rather than trusting the purge's own mask.
        residual = residual_neighbour_iou(result, drop)
        if residual >= args.threshold:
            raise AssertionError(f"drop={drop!r} left a neighbour at IoU {residual:.4f} >= {args.threshold}")
        rows.append((f"drop={drop}", result, report))
        print(f"drop={drop}: highest remaining cross-boundary IoU {residual:.4f} (threshold {args.threshold})")

    print()
    print(_format_table(rows, original))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
