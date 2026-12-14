"""Derive labelled masks from recorded clips, offline.

Single responsibility: read a session's clips and its saved reference, segment
each frame, and write the canonical 128x128 masks plus a manifest the dataset
loader can read.

This is the half that is allowed to be wrong the first time. Segmenting from a
file costs nothing to repeat, so the threshold, the minimum blob size and the
frames kept can all be changed and the extraction re-run — without standing in
front of the camera again. Capture stays expensive; labelling is free.

The output manifest has exactly the columns `totbb.data.public` writes, so
`totbb.data.dataset` reads either source without special cases.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any

import cv2

from ...camera.background import DEFAULT_DIFFERENCE_THRESHOLD, BackgroundModel
from .normalise import DEFAULT_SIZE, canonical_mask
from ...camera.silhouette import DEFAULT_MIN_AREA_RATIO, extract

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


def select_frames(total: int, skip: int = 0, every: int = 1, limit: int = 0) -> list[int]:
    """Choose which frame indices of a clip to extract.

    Args:
        total: number of frames in the clip.
        skip: frames to discard from the start. The first fraction of a second is
            where the operator is still settling into the pose.
        every: keep one frame in this many, after skipping. Frames within a take
            are near-duplicates, so taking every second or third cuts redundancy
            without losing variety. Must be at least 1.
        limit: maximum frames to keep, in 0 to keep everything.

    Returns:
        Ascending frame indices.

    Raises:
        ValueError: if any argument is negative, or `every` is below 1.
    """
    if total < 0:
        raise ValueError(f"total must be non-negative, got {total}")
    if skip < 0:
        raise ValueError(f"skip must be non-negative, got {skip}")
    if every < 1:
        raise ValueError(f"every must be at least 1, got {every}")
    if limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")

    indices = list(range(min(skip, total), total, every))
    return indices[:limit] if limit else indices


def load_session(session: str | Path) -> dict[str, Any]:
    """Read and validate a session description.

    Args:
        session: session directory written by `totbb.data.clip`.

    Returns:
        The parsed session dictionary.

    Raises:
        FileNotFoundError: if `session.json` or `reference.png` is missing.
        ValueError: if the description has no takes.
    """
    root = Path(session)
    description = root / "session.json"
    if not description.exists():
        raise FileNotFoundError(f"no session.json in {root}")
    if not (root / "reference.png").exists():
        raise FileNotFoundError(f"no reference.png in {root}")

    payload = json.loads(description.read_text())
    if not payload.get("takes"):
        raise ValueError(f"session {root} contains no takes")
    return payload


def extract_session(
    session: str | Path,
    out_dir: str | Path,
    threshold: int = DEFAULT_DIFFERENCE_THRESHOLD,
    min_area_ratio: float = DEFAULT_MIN_AREA_RATIO,
    skip: int = 0,
    every: int = 1,
    limit: int = 0,
    size: int = DEFAULT_SIZE,
) -> dict[str, int]:
    """Segment every take in a session and write masks plus a manifest.

    Args:
        session: session directory written by `totbb.data.clip`.
        out_dir: root for the emitted masks and `manifest.csv`.
        threshold: grey-level difference that counts as foreground.
        min_area_ratio: smallest blob accepted as the player, as a frame fraction.
        skip: frames discarded from the start of each clip.
        every: keep one frame in this many.
        limit: maximum frames per take, 0 for all.
        size: side length of the canonical mask.

    Returns:
        Per-take counts: `{clip name: masks written}`.

    Side effects:
        Writes `<out_dir>/<participant>/<pose>/<index>.png` and
        appends to `<out_dir>/manifest.csv`.
    """
    root = Path(session)
    payload = load_session(root)
    participant = payload["participant"]
    out_root = Path(out_dir)

    reference = cv2.imread(str(root / "reference.png"), cv2.IMREAD_GRAYSCALE)
    if reference is None:
        raise RuntimeError(f"could not read {root / 'reference.png'}")

    model = BackgroundModel(difference_threshold=threshold)
    model.load_reference(reference)

    manifest_path = out_root / "manifest.csv"
    out_root.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    new_rows: list[list[object]] = []

    # Extraction is expected to be re-run with different settings, so it must be
    # idempotent: the rows it writes replace any earlier rows for the same
    # participant, session and pose, and the mask directory for a pose is cleared
    # first. Appending blindly would double every row on the second run and leave
    # stale masks behind when a stricter setting produces fewer of them.
    session_name = root.name
    replaced = {(str(payload["participant"]), session_name, str(t["pose"])) for t in payload["takes"]}

    for take in payload["takes"]:
        clip_path = root / take["clip"]
        if not clip_path.exists():
            print(f"  missing clip, skipped: {clip_path.name}")
            continue

        capture = cv2.VideoCapture(str(clip_path))
        if not capture.isOpened():
            print(f"  unreadable clip, skipped: {clip_path.name}")
            continue

        directory = out_root / participant / take["pose"]
        directory.mkdir(parents=True, exist_ok=True)
        for stale in directory.glob("*.png"):
            stale.unlink()

        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        wanted = set(select_frames(total, skip=skip, every=every, limit=limit))
        kept = 0
        index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if index in wanted:
                    mask = model.foreground(frame)
                    silhouette = extract(mask, min_area_ratio=min_area_ratio)
                    if silhouette is not None:
                        canonical = canonical_mask(silhouette, size=size)
                        path = directory / f"{kept:04d}.png"
                        cv2.imwrite(str(path), canonical)
                        new_rows.append(
                            [
                                participant,
                                session_name,
                                0.0,
                                take["pose"],
                                kept,
                                str(path),
                                dt.datetime.fromtimestamp(clip_path.stat().st_mtime).isoformat(timespec="seconds"),
                                frame.shape[1],
                                frame.shape[0],
                                size,
                            ]
                        )
                        kept += 1
                index += 1
        finally:
            capture.release()

        counts[take["clip"]] = kept
        print(f"  {take['clip']}: {kept} masks from {index} frames")

    kept_rows: list[list[str]] = []
    if manifest_path.exists():
        with manifest_path.open(newline="") as handle:
            reader = csv.reader(handle)
            next(reader, None)  # skip the manifest's header row
            for row in reader:
                if not row or len(row) < 3:
                    continue
                if (row[0], row[1], row[3] if len(row) > 3 else "") in replaced:
                    continue
                kept_rows.append(row)

    with manifest_path.open("w", newline="") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(MANIFEST_COLUMNS)
        writer.writerows(kept_rows)
        writer.writerows(new_rows)

    return counts


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and extract one session."""
    parser = argparse.ArgumentParser(description="Extract labelled masks from recorded clips.")
    parser.add_argument("--session", required=True, help="session directory containing session.json")
    parser.add_argument("--out", default="captures", help="output root (default captures)")
    parser.add_argument(
        "--threshold", type=int, default=DEFAULT_DIFFERENCE_THRESHOLD, help="foreground threshold 0-255"
    )
    parser.add_argument(
        "--min-area", type=float, default=DEFAULT_MIN_AREA_RATIO, help="minimum blob area as a frame fraction"
    )
    parser.add_argument("--skip", type=int, default=0, help="frames to discard at the start of each clip")
    parser.add_argument("--every", type=int, default=1, help="keep one frame in this many (default 1)")
    parser.add_argument("--limit", type=int, default=0, help="maximum frames per take (default all)")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="canonical mask side length")
    args = parser.parse_args(argv)

    counts = extract_session(
        session=args.session,
        out_dir=args.out,
        threshold=args.threshold,
        min_area_ratio=args.min_area,
        skip=args.skip,
        every=args.every,
        limit=args.limit,
        size=args.size,
    )
    print(f"total {sum(counts.values())} masks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
