"""Interactive preview: camera beside extracted silhouette.

Single responsibility: show the operator what the pipeline sees, and let them
recalibrate without restarting.

This is the debugging instrument, not the toy. It draws the raw frame, the
foreground mask, the accepted silhouette's bounding box and centroid, and the
live delivered rate — because a silhouette that fails looks identical to a
gesture that was never formed, and the difference only shows up in this view.

Keys while running:
    c — clear the reference and recalibrate (step out of frame first)
    q — quit
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from .background import BackgroundModel
from .capture import Camera
from .silhouette import extract

WINDOW = "totbb — live"

# Overlay colours in BGR. Green is the accepted silhouette; amber is the
# reference still being learned, so the two states never look alike.
ACCEPTED_COLOUR = (0, 220, 0)
CALIBRATING_COLOUR = (0, 200, 255)


def _annotate(frame: np.ndarray, lines: list[str], colour: tuple[int, int, int]) -> None:
    """Draw diagnostic lines down the left edge of a frame, in place.

    Args:
        frame: BGR image to draw on. Mutated.
        lines: text rows, drawn top-down. An empty list draws nothing.
        colour: BGR colour for the text.

    Returns:
        None. The frame is modified directly, because this is a debug overlay
        and copying a 720p frame per annotation would cost more than the
        drawing.

    Side effects:
        Writes pixels into `frame`.
    """
    # One row per line, 26 px apart, starting below the top edge. Every
    # diagnostic gets its own row: two values written to the same position
    # render as unreadable overlap rather than as two numbers.
    for index, line in enumerate(lines):
        origin = (10, 28 + 26 * index)
        # Draw a dark outline first so the text stays legible over a bright wall.
        cv2.putText(frame, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 1, cv2.LINE_AA)


def run(device: str, settle: int, mirror: bool) -> int:
    """Open the camera and run the preview until the operator quits.

    Args:
        device: V4L2 device path.
        settle: empty-scene frames used to build the reference.
        mirror: when True the preview is horizontally flipped so the operator's
            right hand appears on the right. Display only — the mask and
            silhouette are computed from the unflipped frame, so measurements
            are unaffected either way.

    Returns:
        Process exit code: 0 when the operator quit with 'q' or Escape.

    Side effects:
        Opens the camera, opens an OpenCV window, writes to it, and blocks until
        a quit key is pressed. On exit the window is destroyed and the camera
        released, including when the loop raises.

    Raises:
        RuntimeError: propagated from `Camera` when the device cannot be opened.
            Not caught here: a dead camera has nothing to preview.
    """
    model = BackgroundModel(settle_frames=settle)
    processing_ms: list[float] = []
    frames_seen = 0
    rate_started = time.perf_counter()
    rate = 0.0

    with Camera(device=device) as camera:
        try:
            while True:
                frame = camera.read()

                # 1. While calibrating, feed frames into the reference and show
                #    progress. The mask is not shown yet because an unlearned
                #    model returns nothing, and an empty mask reads as a fault.
                if not model.is_ready:
                    model.learn(frame)
                    preview = frame.copy()
                    _annotate(
                        preview,
                        [f"calibrating {model.progress * 100:.0f}% — step out of frame"],
                        CALIBRATING_COLOUR,
                    )
                    cv2.imshow(WINDOW, preview)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        return 0
                    if key == ord("c"):
                        model.reset()
                    continue

                # 2. Steady state: segment, extract, and time the work between the
                #    two clocks so the reported cost is measured, not estimated.
                frame_started = time.perf_counter()
                mask = model.foreground(frame)
                silhouette = extract(mask)
                processing_ms.append((time.perf_counter() - frame_started) * 1000.0)

                # 3. Derive the displayed rate from wall-clock frames over
                #    wall-clock seconds, refreshed once a second so the number
                #    does not jitter on every frame.
                frames_seen += 1
                now = time.perf_counter()
                if now - rate_started >= 1.0:
                    rate = frames_seen / (now - rate_started)
                    frames_seen = 0
                    rate_started = now

                # 4. Compose the view: camera on the left with the accepted
                #    bbox, mask on the right. Both are mirrored together when
                #    requested so the operator's left and right stay consistent
                #    with what they see of themselves.
                view = frame.copy()
                if silhouette is not None:
                    x, y, w, h = silhouette.bbox
                    cv2.rectangle(view, (x, y), (x + w, y + h), ACCEPTED_COLOUR, 2)
                    centre = (int(silhouette.centroid[0]), int(silhouette.centroid[1]))
                    cv2.circle(view, centre, 5, ACCEPTED_COLOUR, -1)

                mask_view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

                if mirror:
                    view = cv2.flip(view, 1)
                    mask_view = cv2.flip(mask_view, 1)

                # 5. Report what was measured, labelling the rate for what it is:
                #    delivered frames per second, which is the experience rate,
                #    not an inference-only figure.
                status = [
                    f"delivered {rate:5.1f} fps",
                    f"process   {np.median(processing_ms[-30:]):5.1f} ms"
                    if processing_ms
                    else "process    --.- ms",
                    "player found" if silhouette is not None else "no player",
                    "c recalibrate   q quit",
                ]
                _annotate(view, status, ACCEPTED_COLOUR if silhouette is not None else CALIBRATING_COLOUR)
                cv2.imshow(WINDOW, np.hstack([view, mask_view]))

                # 6. waitKey both pumps the window and reads the keyboard; 1 ms is
                #    enough because the loop is paced by the camera, not by this
                #    call.
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return 0
                if key == ord("c"):
                    model.reset()
        finally:
            cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and start the preview.

    Args:
        argv: argument list without the program name; None means sys.argv[1:].

    Returns:
        Process exit code from `run`.
    """
    parser = argparse.ArgumentParser(description="Live silhouette preview.")
    parser.add_argument("--device", default="/dev/video0", help="V4L2 device path (default /dev/video0)")
    parser.add_argument("--settle", type=int, default=25, help="empty-scene frames for the reference (default 25)")
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="do not flip the preview horizontally (default is mirrored, so it reads like a mirror)",
    )
    args = parser.parse_args(argv)
    return run(device=args.device, settle=args.settle, mirror=not args.no_mirror)


if __name__ == "__main__":
    raise SystemExit(main())
