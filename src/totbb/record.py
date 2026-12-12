"""Dataset capture tool.

Single responsibility: walk an operator through a fixed list of recording
conditions, save the canonical silhouette from every usable frame, and record what
was captured in a manifest.

The tool is deliberately sequential and manual. It shows one condition at a time
and waits for a key, because a capture session is short, a mislabelled burst is
expensive, and nobody should have to trust that frames were labelled correctly by
a timer. Recording is not automated for that reason.

Keys while a condition is pending:
    space  record the frames for this condition
    n      skip this condition
    c      recalibrate the background (step out of frame first)
    q      finish and write the manifest

Output layout, under the capture directory:

    <out>/<participant>/d<distance>/<pose>/<frame index>.png
    <out>/manifest.csv
"""

from __future__ import annotations

import argparse
import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import cv2
import numpy as np

from .background import BackgroundModel
from .capture import DEFAULT_DEVICE, Camera, lock_exposure, restore_auto_exposure
from .normalise import DEFAULT_SIZE, canonical_mask
from .silhouette import extract

WINDOW = "totbb — record"

# Manifest columns, in write order. Written as a header only when the file is new,
# so a session can be appended to an earlier one without corrupting the schema.
MANIFEST_COLUMNS = [
    "participant",
    "distance_m",
    "pose",
    "frame_index",
    "path",
    "captured_at",
    "frame_width",
    "frame_height",
    "canonical_size",
]

PROMPT_COLOUR = (0, 220, 0)
RECORD_COLOUR = (0, 80, 255)


@dataclass(frozen=True)
class Condition:
    """One recording condition: a pose performed at a measured distance.

    Attributes:
        distance_m: distance between the player and the camera, in metres, as
            measured by the operator. Recorded verbatim into the manifest.
        pose: class label this burst will be assigned.
    """

    distance_m: float
    pose: str


def build_plan(poses: list[str], distances: list[float]) -> list[Condition]:
    """Expand poses and distances into the ordered list of conditions.

    Args:
        poses: class labels, in the order they should be recorded.
        distances: distances in metres, in the order they should be recorded.

    Returns:
        Every pose at every distance, ordered by distance first and pose second,
        so the operator moves the camera once per distance rather than once per
        pose.

    Raises:
        ValueError: if either list is empty, or a distance is not positive.
    """
    if not poses:
        raise ValueError("at least one pose is required")
    if not distances:
        raise ValueError("at least one distance is required")
    for distance in distances:
        if distance <= 0:
            raise ValueError(f"distances must be positive, got {distance}")

    return [Condition(distance_m=d, pose=p) for d in distances for p in poses]


def write_manifest_row(handle: TextIO | None, row: Mapping[str, object]) -> None:
    """Append one capture row to an open CSV handle.

    Args:
        handle: an open text file positioned for writing, or None to skip.
        row: mapping keyed by the names in MANIFEST_COLUMNS.

    Returns:
        None. The row is written immediately so an interrupted session keeps
        every frame it already saved.

    Side effects:
        Writes one line to `handle` and flushes it, which costs nothing at capture
        rates and avoids losing the tail of a session that is closed abruptly.

    Raises:
        KeyError: if a required column is missing from `row`.
    """
    if handle is None:
        return
    handle.write(",".join(str(row[column]) for column in MANIFEST_COLUMNS) + "\n")
    handle.flush()


def run(
    participant: str,
    poses: list[str],
    distances: list[float],
    frames: int,
    out_dir: Path,
    device: str,
    settle: int,
    size: int,
    lock_camera_exposure: bool = True,
) -> int:
    """Drive the capture session until the operator quits.

    Args:
        participant: short identifier recorded in the manifest and used as the
            first directory level. Must be filesystem-safe.
        poses: class labels to record.
        distances: distances in metres to record at.
        frames: maximum frames to keep per condition. Frames in which no
            silhouette is found are skipped and do not consume this budget.
        out_dir: root directory for masks and the manifest.
        device: V4L2 device path.
        settle: empty-scene frames used to build the background reference.
        size: side length of the saved canonical mask.
        lock_camera_exposure: when True, switch the camera to manual exposure
            before calibration and restore automatic exposure on exit. Left on
            automatic, the frame brightens as the player enters and every mask in
            the burst is segmented against a reference of a different brightness.

    Returns:
        Process exit code: 0 when the operator quit normally.

    Side effects:
        Creates directories under `out_dir`, writes PNG masks and appends to
        `<out_dir>/manifest.csv`. Opens a window and blocks on key input. Closes
        the camera and destroys the window on exit, including on error.

    Raises:
        RuntimeError: propagated from `Camera` when the device cannot be opened.
    """
    out_dir = Path(out_dir)
    (out_dir / participant).mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    manifest_is_new = not manifest_path.exists()

    plan = build_plan(poses, distances)
    model = BackgroundModel(settle_frames=settle)
    counts: dict[tuple[float, str], int] = {}
    skipped = 0

    with manifest_path.open("a", newline="") as manifest, Camera(device=device) as camera:
        if manifest_is_new:
            manifest.write(",".join(MANIFEST_COLUMNS) + "\n")

        # 0. Freeze the exposure before anything is learned or recorded. A camera
        #    left on auto will brighten the frame the moment the operator steps
        #    in, and every mask in the burst would then be segmented against a
        #    reference of different brightness.
        if lock_camera_exposure:
            print("exposure:", lock_exposure(device))

        try:
            # 1. Calibrate on the empty scene before anything is recorded. A
            #    reference built with the player already in frame would contain
            #    them, and every later frame would segment a hole where they were.
            while not model.is_ready:
                frame = camera.read()
                model.learn(frame)
                preview = frame.copy()
                _annotate(
                    preview,
                    [f"calibrating {model.progress * 100:.0f}%", "step out of frame", "q to quit"],
                    RECORD_COLOUR,
                )
                cv2.imshow(WINDOW, preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return 0
                if key == ord("c"):
                    model.reset()

            # 2. Walk the plan one condition at a time. The operator sees the
            #    condition and presses space to record it, so a mistake is caught
            #    before the burst rather than after.
            for index, condition in enumerate(plan):
                while True:
                    frame = camera.read()
                    mask = model.foreground(frame)
                    silhouette = extract(mask)
                    preview = frame.copy()
                    if silhouette is not None:
                        x, y, w, h = silhouette.bbox
                        cv2.rectangle(preview, (x, y), (x + w, y + h), PROMPT_COLOUR, 2)
                    _annotate(
                        preview,
                        [
                            f"{index + 1}/{len(plan)}  d={condition.distance_m:.1f}m  {condition.pose}",
                            "space record   n skip   c recalibrate   q quit",
                            "player found" if silhouette is not None else "no player",
                        ],
                        PROMPT_COLOUR if silhouette is not None else RECORD_COLOUR,
                    )
                    cv2.imshow(WINDOW, preview)

                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        return 0
                    if key == ord("c"):
                        model.reset()
                        while not model.is_ready:
                            frame = camera.read()
                            model.learn(frame)
                            preview = frame.copy()
                            _annotate(preview, ["recalibrating", "step out of frame"], RECORD_COLOUR)
                            cv2.imshow(WINDOW, preview)
                            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                                return 0
                        break
                    if key == ord("n"):
                        break
                    if key == ord(" "):
                        # 3. Record the burst. Each kept frame is written as soon
                        #    as it exists, so an interruption loses at most one
                        #    frame rather than the whole condition.
                        directory = out_dir / participant / f"d{condition.distance_m:g}" / condition.pose
                        directory.mkdir(parents=True, exist_ok=True)
                        kept = 0
                        while kept < frames:
                            frame = camera.read()
                            mask = model.foreground(frame)
                            silhouette = extract(mask)
                            if silhouette is None:
                                skipped += 1
                                continue
                            canonical = canonical_mask(silhouette, size=size)
                            path = directory / f"{kept:04d}.png"
                            cv2.imwrite(str(path), canonical)
                            write_manifest_row(
                                manifest,
                                {
                                    "participant": participant,
                                    "distance_m": condition.distance_m,
                                    "pose": condition.pose,
                                    "frame_index": kept,
                                    "path": str(path),
                                    "captured_at": dt.datetime.now().isoformat(timespec="seconds"),
                                    "frame_width": frame.shape[1],
                                    "frame_height": frame.shape[0],
                                    "canonical_size": size,
                                },
                            )
                            kept += 1

                            preview = frame.copy()
                            _annotate(
                                preview,
                                [
                                    f"recording {kept}/{frames}  d={condition.distance_m:.1f}m  {condition.pose}",
                                    "hold the pose still",
                                ],
                                RECORD_COLOUR,
                            )
                            cv2.imshow(WINDOW, preview)
                            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                                return 0

                        counts[(condition.distance_m, condition.pose)] = kept
                        break

            return 0
        finally:
            cv2.destroyAllWindows()
            # Leave the camera as it was found, so a manual exposure set here
            # does not carry into whatever runs next.
            if lock_camera_exposure:
                try:
                    print("exposure restored:", restore_auto_exposure(device))
                except RuntimeError as error:
                    print(f"could not restore auto exposure: {error}")
            # 4. Report what was actually captured, per condition. A condition
            #    that recorded nothing is the one thing worth noticing before the
            #    operator packs up.
            print(f"captured {sum(counts.values())} masks, skipped {skipped} frames without a player")
            for (distance, pose), kept in sorted(counts.items()):
                print(f"  d={distance:.1f}m  {pose:<10} {kept}")


def _annotate(frame: np.ndarray, lines: list[str], colour: tuple[int, int, int]) -> None:
    """Draw diagnostic lines down the left edge of a frame, in place.

    Args:
        frame: BGR image to draw on. Mutated.
        lines: text rows, drawn top-down. An empty list draws nothing.
        colour: BGR colour for the text.

    Returns:
        None. The frame is modified directly.

    Side effects:
        Writes pixels into `frame`.
    """
    for index, line in enumerate(lines):
        origin = (10, 28 + 26 * index)
        cv2.putText(frame, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 1, cv2.LINE_AA)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and start a capture session.

    Args:
        argv: argument list without the program name; None means sys.argv[1:].

    Returns:
        Process exit code from `run`.
    """
    parser = argparse.ArgumentParser(description="Record a labelled silhouette dataset.")
    parser.add_argument("--participant", required=True, help="short identifier, e.g. p1")
    parser.add_argument("--poses", default="idle,arms_out,arms_up,crouch", help="comma-separated class labels")
    parser.add_argument(
        "--distances",
        default="3.0,4.5",
        help="comma-separated distances in metres (default 3.0,4.5: a 16:9 frame is too short to hold a standing body any closer)",
    )
    parser.add_argument("--frames", type=int, default=100, help="frames per condition (default 100)")
    parser.add_argument("--out", default="captures", help="output directory (default captures)")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="V4L2 device path")
    parser.add_argument("--settle", type=int, default=25, help="empty-scene frames for the reference")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="canonical mask side length")
    parser.add_argument(
        "--no-lock-exposure",
        action="store_true",
        help="leave the camera on automatic exposure (not recommended: it breaks segmentation mid-burst)",
    )
    args = parser.parse_args(argv)

    return run(
        participant=args.participant,
        poses=[p.strip() for p in args.poses.split(",") if p.strip()],
        distances=[float(d) for d in args.distances.split(",") if d.strip()],
        frames=args.frames,
        out_dir=Path(args.out),
        device=args.device,
        settle=args.settle,
        size=args.size,
        lock_camera_exposure=not args.no_lock_exposure,
    )


if __name__ == "__main__":
    raise SystemExit(main())
