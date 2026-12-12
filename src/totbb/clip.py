"""Record raw video takes instead of finished masks.

Single responsibility: capture one short clip per condition, plus the empty-scene
reference, and write a session description. Nothing is segmented here.

Splitting capture from labelling is the point. A take is cheap to reshoot, and
the masks are derived later by `totbb.extract`, which can be re-run with a
different threshold or a trimmed frame range without standing in front of the
camera again. Mistakes cost seconds, not a dataset.

Keys while a condition is pending:
    space  record this take
    n      skip this condition
    c      recalibrate the empty scene
    q      finish
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .background import BackgroundModel
from .capture import DEFAULT_DEVICE, Camera, lock_exposure, restore_auto_exposure

WINDOW = "totbb — clip"
PROMPT_COLOUR = (0, 220, 0)
RECORD_COLOUR = (0, 80, 255)
DEFAULT_SECONDS = 7.0
COUNTDOWN_SECONDS = 3
DEFAULT_FPS = 15.0


@dataclass(frozen=True)
class Take:
    """One clip: a pose held at a distance.

    Attributes:
        pose: class label this take will produce.
        distance_m: distance from the lens in metres, as measured by the operator.
        clip: filename of the recorded video inside the session directory.
        seconds: requested duration.
        frames: number of frames actually written.
        fps: frame rate the file was written at.
    """

    pose: str
    distance_m: float
    clip: str
    seconds: float
    frames: int
    fps: float


def _annotate(frame: np.ndarray, lines: list[str], colour: tuple[int, int, int]) -> None:
    """Draw diagnostic lines down the left edge of a frame, in place."""
    for index, line in enumerate(lines):
        origin = (10, 28 + 26 * index)
        cv2.putText(frame, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 1, cv2.LINE_AA)


def record_take(
    camera: Camera,
    writer_path: Path,
    seconds: float,
    fps: float,
    pose: str,
    distance: float,
    countdown: int = COUNTDOWN_SECONDS,
) -> int:
    """Record one clip to disk, after a countdown so the pose can settle.

    Args:
        camera: an open camera.
        writer_path: destination `.avi` file.
        seconds: duration to record once the countdown ends.
        fps: frame rate to write. Must be positive; a wrong value plays back at
            the wrong speed but does not corrupt the frames.
        pose: label, shown on screen during the countdown.
        distance: distance in metres, shown on screen during the countdown.
        countdown: seconds to wait before recording starts, so the operator can
            raise the pose and stop moving. Zero records immediately.

    Returns:
        Number of frames written.

    Side effects:
        Writes the video file and opens a window while recording.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    # 1. Countdown in the preview. Movement during the first frames of a take is
    #    the commonest way a clip is wasted, and it is free to avoid.
    deadline = time.perf_counter() + countdown
    while time.perf_counter() < deadline:
        frame = camera.read()
        remaining = max(0, int(round(deadline - time.perf_counter())))
        preview = frame.copy()
        _annotate(preview, [f"{pose} @ {distance:.1f} m", f"recording in {remaining}s", "hold the pose"], PROMPT_COLOUR)
        cv2.imshow(WINDOW, preview)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            return 0

    # 2. Record. MJPG in AVI because it is the format every editor and every
    #    ffmpeg build reads without argument, and a clip is short enough that the
    #    larger file does not matter.
    first = camera.read()
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(writer_path), cv2.VideoWriter.fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer for {writer_path}")

    written = 0
    try:
        deadline = time.perf_counter() + seconds
        frame = first
        while time.perf_counter() < deadline:
            writer.write(frame)
            written += 1
            preview = frame.copy()
            _annotate(preview, [f"{pose} @ {distance:.1f} m", f"recording {written}", "hold still"], RECORD_COLOUR)
            cv2.imshow(WINDOW, preview)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
            frame = camera.read()
    finally:
        writer.release()

    return written


def run(
    participant: str,
    poses: list[str],
    distances: list[float],
    seconds: float,
    out_dir: Path,
    device: str,
    settle: int,
) -> int:
    """Drive one recording session and write the session description.

    Args:
        participant: identifier recorded in the session file.
        poses: class labels to record.
        distances: distances in metres to record at.
        seconds: clip length per condition.
        out_dir: session root, created if absent.
        device: V4L2 device path.
        settle: empty-scene frames for the reference.

    Returns:
        Process exit code: 0 when the operator quit normally.

    Side effects:
        Creates the session directory, writes `reference.png`, one `.avi` per
        recorded condition, and `session.json` describing all of it.
    """
    session = Path(out_dir) / participant / time.strftime("%Y%m%d-%H%M%S")
    session.mkdir(parents=True, exist_ok=True)

    model = BackgroundModel(settle_frames=settle)
    takes: list[Take] = []

    with Camera(device=device) as camera:
        print("exposure:", lock_exposure(device))
        try:
            # 1. Learn the empty scene first and write it down. Extraction needs
            #    it later, and deriving it from the clips themselves would tie
            #    every mask to whatever that clip happened to contain.
            while not model.is_ready:
                frame = camera.read()
                model.learn(frame)
                preview = frame.copy()
                _annotate(preview, [f"calibrating {model.progress * 100:.0f}%", "step out of frame", "q to quit"], RECORD_COLOUR)
                cv2.imshow(WINDOW, preview)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    return 0

            reference = model.reference_image
            if reference is None:
                raise RuntimeError("calibration finished without a reference")
            cv2.imwrite(str(session / "reference.png"), reference)

            fps = DEFAULT_FPS
            if camera.last_interval:
                fps = 1.0 / camera.last_interval

            # 2. One take per condition. The operator sees the label and distance
            #    before recording, so a wrong pose is caught before the clip.
            for distance in distances:
                for pose in poses:
                    while True:
                        frame = camera.read()
                        preview = frame.copy()
                        _annotate(
                            preview,
                            [f"{pose} @ {distance:.1f} m", "space record   n skip", "c recalibrate   q quit"],
                            PROMPT_COLOUR,
                        )
                        cv2.imshow(WINDOW, preview)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            _write_session(session, participant, takes, settle)
                            return 0
                        if key == ord("n"):
                            break
                        if key == ord("c"):
                            model.reset()
                            while not model.is_ready:
                                frame = camera.read()
                                model.learn(frame)
                                preview = frame.copy()
                                _annotate(preview, ["recalibrating", "step out of frame"], RECORD_COLOUR)
                                cv2.imshow(WINDOW, preview)
                                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                                    break
                            reference = model.reference_image
                            if reference is not None:
                                cv2.imwrite(str(session / "reference.png"), reference)
                            break
                        if key == ord(" "):
                            name = f"d{distance:g}_{pose}.avi"
                            written = record_take(
                                camera, session / name, seconds, fps, pose, distance
                            )
                            if written:
                                takes.append(
                                    Take(pose=pose, distance_m=distance, clip=name, seconds=seconds, frames=written, fps=fps)
                                )
                                print(f"  recorded {name}: {written} frames")
                            break

            _write_session(session, participant, takes, settle)
            return 0
        finally:
            cv2.destroyAllWindows()
            try:
                print("exposure restored:", restore_auto_exposure(device))
            except RuntimeError as error:
                print(f"could not restore auto exposure: {error}")


def _write_session(session: Path, participant: str, takes: list[Take], settle: int) -> None:
    """Write `session.json` describing everything captured.

    Args:
        session: session directory.
        participant: who was recorded.
        takes: the takes that were written.
        settle: frames used for the reference, recorded for provenance.

    Side effects:
        Writes `<session>/session.json`, overwriting any earlier copy.
    """
    payload = {
        "participant": participant,
        "captured_at": session.name,
        "reference": "reference.png",
        "reference_settle_frames": settle,
        "takes": [
            {
                "pose": t.pose,
                "distance_m": t.distance_m,
                "clip": t.clip,
                "seconds": t.seconds,
                "frames": t.frames,
                "fps": round(t.fps, 3),
            }
            for t in takes
        ],
    }
    (session / "session.json").write_text(json.dumps(payload, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and start a recording session."""
    parser = argparse.ArgumentParser(description="Record raw video takes for later extraction.")
    parser.add_argument("--participant", required=True, help="short identifier, e.g. p1")
    parser.add_argument("--poses", default="idle,arms_out,arms_up,crouch", help="comma-separated class labels")
    parser.add_argument("--distances", default="3.0,4.5", help="comma-separated distances in metres")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help="clip length (default 7)")
    parser.add_argument("--out", default="captures/sessions", help="session root (default captures/sessions)")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="V4L2 device path")
    parser.add_argument("--settle", type=int, default=25, help="empty-scene frames for the reference")
    args = parser.parse_args(argv)

    return run(
        participant=args.participant,
        poses=[p.strip() for p in args.poses.split(",") if p.strip()],
        distances=[float(d) for d in args.distances.split(",") if d.strip()],
        seconds=args.seconds,
        out_dir=Path(args.out),
        device=args.device,
        settle=args.settle,
    )


if __name__ == "__main__":
    raise SystemExit(main())
