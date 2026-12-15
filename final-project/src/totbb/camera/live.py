"""Interactive preview: camera beside extracted silhouette, optionally labelled.

Single responsibility: show the operator what the pipeline sees, and let them
recalibrate without restarting.

This is the debugging instrument, not the toy. It draws the raw frame, the
foreground mask, the accepted silhouette's bounding box and centroid, and the
live delivered rate — because a silhouette that fails looks identical to a
gesture that was never formed, and the difference only shows up in this view.

With `--model RUN_DIR` the preview also labels the person the model thinks it
sees. That label is a demo, not a measured result: the model was trained on
public-dataset silhouettes, a webcam mask is noisier and is shot from another
angle, and its accuracy on a webcam has not been measured. Every frame that can
show a label also shows `demo, not a measured result`.

Keys while running:
    c — clear the reference and recalibrate (step out of frame first); the label
        window is cleared with it
    q — quit
"""

from __future__ import annotations

import argparse
import csv
import pickle
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..data.dataset import POSES
from ..data.normalise import canonical_mask
from .background import BackgroundModel
from .capture import Camera, lock_exposure, restore_auto_exposure
from .silhouette import extract

if TYPE_CHECKING:
    from torch import nn

    from ..inference.predict import Prediction, Smoother
    from .silhouette import Silhouette

WINDOW = "totbb — live"

# Overlay colours in BGR. Green is the accepted silhouette; amber is the
# reference still being learned, so the two states never look alike. Grey is for
# the disclaimer, which must stay readable without competing with a label.
ACCEPTED_COLOUR = (0, 220, 0)
CALIBRATING_COLOUR = (0, 200, 255)
CAPTION_COLOUR = (200, 200, 200)

# The label is a demonstration over a model trained on another camera's
# silhouettes. This sentence is drawn on every frame that carries a label, so a
# reader of the window cannot mistake the label for a measured result.
CAPTION = "demo, not a measured result"

# How many recent probability vectors the label averages. At the delivered rate
# of about fifteen frames per second this covers a third of a second: enough to
# stop a single bad frame from flickering, short enough that a pose change shows
# immediately. One means no averaging.
DEFAULT_SMOOTH = 5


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


def classify(model: nn.Module, smoother: Smoother, silhouette: Silhouette | None) -> Prediction | None:
    """Turn one accepted silhouette into the label the preview should draw.

    Steps:
        1. With no silhouette there is nobody to label: forget the averaging
           window, so a pose from before the player left cannot come back, and
           return None.
        2. Normalise the silhouette into the 128x128 binary figure training
           consumed.
        3. Score that figure with the loaded network.
        4. Average the probability vector with the last few frames and name the
           mean's peak. Averaging happens here, not at the drawing site, so the
           label and the window can never disagree.

    Args:
        model: a network from `predict.load_model`, on the CPU.
        smoother: the averaging window for this session.
        silhouette: the accepted silhouette, or None for a frame without one.

    Returns:
        The smoothed label, or None when there is no player in the frame.

    Side effects:
        Updates `smoother`; clears it when `silhouette` is None.
    """
    if silhouette is None:
        smoother.reset()
        return None

    from ..inference.predict import predict

    return smoother.update(predict(model, canonical_mask(silhouette)).probabilities)


def label_lines(prediction: Prediction | None) -> list[str]:
    """Return the rows drawn for one frame's label, caption always included.

    Args:
        prediction: the smoothed label, or None when no player is in frame.

    Returns:
        The pose and its whole-percent confidence when there is a prediction,
        followed by the disclaimer. With no prediction the disclaimer is alone.
    """
    lines: list[str] = []
    if prediction is not None:
        lines.append(f"{prediction.pose}  {prediction.probability * 100:.0f}%")
    lines.append(CAPTION)
    return lines


def draw_label(frame: np.ndarray, prediction: Prediction | None) -> None:
    """Draw the label and its disclaimer along the bottom of a frame, in place.

    Steps:
        1. Build the rows, which always end with the disclaimer.
        2. Stack them upwards from the bottom edge, so they never collide with
           the status rows drawn from the top.
        3. Outline each row in black before drawing it in its colour, which is
           what keeps the text legible over a bright wall.

    Args:
        frame: BGR image to draw on. Mutated.
        prediction: the smoothed label, or None to draw the disclaimer alone.

    Side effects:
        Writes pixels into `frame`. Callers apply the display flip before this,
        so the text itself is never mirrored.
    """
    lines = label_lines(prediction)
    bottom = frame.shape[0] - 20
    for index, line in enumerate(lines):
        origin = (10, bottom - 26 * (len(lines) - 1 - index))
        colour = ACCEPTED_COLOUR if index == 0 and prediction is not None else CAPTION_COLOUR
        cv2.putText(frame, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 1, cv2.LINE_AA)


def handle_key(key: int, background: BackgroundModel, smoother: Smoother | None) -> None:
    """Apply the recalibrate key to the state it invalidates.

    The reference and the label window were both built from the scene being
    left behind, so clearing one without the other would show a pose learnt
    before recalibration beside a freshly empty background.

    Args:
        key: the code `cv2.waitKey` returned.
        background: the empty-scene model.
        smoother: the label window, or None when no model is loaded.

    Side effects:
        On 'c', clears the reference and the smoother. Other keys change nothing.
    """
    if key != ord("c"):
        return
    background.reset()
    if smoother is not None:
        smoother.reset()


def run(
    device: str,
    settle: int,
    mirror: bool,
    model: nn.Module | None = None,
    smooth: int = DEFAULT_SMOOTH,
    *,
    log: Path | None = None,
    lock_exposure_enabled: bool = True,
    lock: Callable[[str], str] = lock_exposure,
    restore: Callable[[str], str] = restore_auto_exposure,
) -> int:
    """Open the camera and run the preview until the operator quits.

    Args:
        device: V4L2 device path.
        settle: empty-scene frames used to build the reference.
        mirror: when True the preview is horizontally flipped so the operator's
            right hand appears on the right. Display only — the mask and
            silhouette are computed from the unflipped frame, so measurements
            are unaffected either way.
        model: a network from `predict.load_model`. When None the preview is
            unlabelled and behaves exactly as before.
        smooth: how many recent probability vectors the label averages. Must be
            at least 1; 1 means no averaging.
        log: when set, a CSV path that receives one row per post-calibration
            frame: the frame number, elapsed seconds, whether a silhouette was
            found, and the smoothed label with its four probabilities. It
            records how the label behaved, not whether it was right. The file is
            created exclusively, so an existing path is refused instead of
            overwritten, and it is closed when `run` returns or raises.
        lock_exposure_enabled: when True, switch the camera to manual exposure
            once it is open and warmed up, before any frame is used for the
            reference, and restore automatic exposure on the way out. When False
            the camera's exposure is left alone.
        lock: the exposure lock, called with the device path. Defaults to
            `capture.lock_exposure`, which writes the camera controls through
            `v4l2-ctl`; tests pass a fake instead.
        restore: the exposure restore, called with the device path when the
            preview ends. Defaults to `capture.restore_auto_exposure`.

    Returns:
        Process exit code: 0 when the operator quit with 'q' or Escape, 2 when
        `log` cannot be created or the exposure cannot be locked.

    Side effects:
        Opens the camera, opens an OpenCV window, writes to it, and blocks until
        a quit key is pressed. On exit the window is destroyed and the camera
        released, including when the loop raises. When the lock is enabled, the
        exposure report goes to stdout and automatic exposure is restored on
        exit unless that restore fails, which is reported in one line. When
        `log` is set, creates and flushes that file.

    Raises:
        RuntimeError: propagated from `Camera` when the device cannot be opened.
            Not caught here: a dead camera has nothing to preview.
        ValueError: if `smooth` is below 1.
    """
    background = BackgroundModel(settle_frames=settle)
    smoother: Smoother | None = None
    if model is not None:
        from ..inference.predict import Smoother as SmootherWindow

        smoother = SmootherWindow(window=smooth)
    processing_ms: list[float] = []
    frames_seen = 0
    rate_started = time.perf_counter()
    rate = 0.0

    log_file = None
    log_writer = None
    log_started: float | None = None
    logged = 0
    try:
        if log is not None:
            try:
                # Exclusive creation is the atomic test: an existing path must
                # never be truncated, and the camera must stay shut on failure.
                log_file = log.open("x", newline="", encoding="utf-8")
            except FileExistsError:
                print(f"cannot write the log: {log} already exists", file=sys.stderr)
                return 2
            except OSError as error:
                reason = (str(error).splitlines() or [type(error).__name__])[0]
                print(f"cannot write the log: {reason}", file=sys.stderr)
                return 2
            log_writer = csv.writer(log_file)
            log_writer.writerow(["frame", "seconds", "silhouette", "pose", "probability", *POSES])
            log_file.flush()

        with Camera(device=device) as camera:
            if lock_exposure_enabled:
                try:
                    print("exposure:", lock(device))
                except RuntimeError as error:
                    # A blanket fallback to auto-exposure would put the
                    # empty-scene reference back at the mercy of whoever walks in.
                    reason = (str(error).splitlines() or ["the camera refused the change"])[0]
                    print(
                        f"cannot lock the camera exposure: {reason}; use --auto-exposure to run without the lock",
                        file=sys.stderr,
                    )
                    return 2
            try:
                # A normal window can be resized by the operator; the default one is fixed at the
                # frame size, which is wider than most screens once the mask is shown beside it.
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                while True:
                    frame = camera.read()

                    # 1. While calibrating, feed frames into the reference and show
                    #    progress. The mask is not shown yet because an unlearned
                    #    model returns nothing, and an empty mask reads as a fault.
                    if not background.is_ready:
                        background.learn(frame)
                        preview = frame.copy()
                        _annotate(
                            preview,
                            [f"calibrating {background.progress * 100:.0f}% — step out of frame"],
                            CALIBRATING_COLOUR,
                        )
                        if model is not None:
                            draw_label(preview, None)
                        cv2.imshow(WINDOW, preview)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            return 0
                        handle_key(key, background, smoother)
                        continue

                    # 2. Steady state: segment, extract, and time the work between the
                    #    two clocks so the reported cost is measured, not estimated.
                    frame_started = time.perf_counter()
                    mask = background.foreground(frame)
                    silhouette = extract(mask)
                    processing_ms.append((time.perf_counter() - frame_started) * 1000.0)

                    # 2b. Label the silhouette with the smoothed prediction. The
                    #     mask comes from the unflipped frame, so mirroring never
                    #     reaches the model; classification happens after extraction
                    #     because it needs the canonical figure, not the frame.
                    prediction: Prediction | None = None
                    if model is not None and smoother is not None:
                        prediction = classify(model, smoother, silhouette)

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
                    if model is not None:
                        draw_label(view, prediction)
                    cv2.imshow(WINDOW, np.hstack([view, mask_view]))

                    # 6. Write the row for the frame just drawn, from the same
                    #    smoothed prediction, so the log cannot disagree with the
                    #    view. Calibration frames returned above and never reach it.
                    if log_writer is not None and log_file is not None:
                        now_log = time.perf_counter()
                        if log_started is None:
                            log_started = now_log
                        if prediction is None:
                            pose_cell = ""
                            probability_cell = ""
                            pose_cells = [""] * len(POSES)
                        else:
                            pose_cell = prediction.pose
                            probability_cell = f"{prediction.probability:.6f}"
                            pose_cells = [f"{value:.6f}" for value in prediction.probabilities]
                        log_writer.writerow(
                            [
                                logged,
                                f"{now_log - log_started:.6f}",
                                "1" if silhouette is not None else "0",
                                pose_cell,
                                probability_cell,
                                *pose_cells,
                            ]
                        )
                        # Flush per row: an interrupted run keeps what it logged.
                        log_file.flush()
                        logged += 1

                    # 7. waitKey both pumps the window and reads the keyboard; 1 ms is
                    #    enough because the loop is paced by the camera, not by this
                    #    call.
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        return 0
                    handle_key(key, background, smoother)
            finally:
                cv2.destroyAllWindows()
                if lock_exposure_enabled:
                    try:
                        print("exposure restored:", restore(device))
                    except RuntimeError as error:
                        print(f"could not restore auto exposure: {error}", file=sys.stderr)
    finally:
        if log_file is not None:
            log_file.close()


def _parser() -> argparse.ArgumentParser:
    """The command's options, built without opening a camera."""
    parser = argparse.ArgumentParser(description="Live silhouette preview.")
    parser.add_argument("--device", default="/dev/video0", help="V4L2 device path (default /dev/video0)")
    parser.add_argument("--settle", type=int, default=25, help="empty-scene frames for the reference (default 25)")
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="do not flip the preview horizontally (default is mirrored, so it reads like a mirror)",
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="RUN_DIR",
        help="run directory with run.json and model.pt; labels the person as a demo",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=DEFAULT_SMOOTH,
        metavar="K",
        help=f"average the last K labels; 1 draws the raw label (default {DEFAULT_SMOOTH})",
    )
    parser.add_argument(
        "--log",
        default=None,
        metavar="PATH",
        help="write one CSV row per frame to PATH; never overwrites an existing file; needs --model",
    )
    parser.add_argument(
        "--auto-exposure",
        action="store_true",
        help="leave the camera's exposure alone instead of locking it and restoring it on exit",
    )
    return parser


def main(argv: list[str] | None = None, *, run_viewer: Callable[..., int] = run) -> int:
    """Parse arguments and start the preview.

    Args:
        argv: argument list without the program name; None means sys.argv[1:].
        run_viewer: the viewer to start with the parsed arguments. Defaults to
            `run`; tests pass a fake to observe the arguments without a camera.

    Returns:
        Process exit code from `run`: 2 when the arguments or the run folder are
        unusable, in which case one line goes to stderr and the camera is never
        opened.
    """
    parser = _parser()
    args = parser.parse_args(argv)

    if args.smooth < 1:
        print(f"--smooth must be at least 1, got {args.smooth}", file=sys.stderr)
        return 2

    if args.log is not None and args.model is None:
        print("--log needs --model: the log records the label the model draws", file=sys.stderr)
        return 2

    model: nn.Module | None = None
    if args.model is not None:
        try:
            from ..inference.predict import load_model
        except ImportError:
            print(
                "cannot load the model: the label needs the training dependencies; "
                "install them with uv sync --group train",
                file=sys.stderr,
            )
            return 2

        try:
            model = load_model(args.model)
        except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
            # torch.load reports a corrupt file as RuntimeError (bad zip or bad
            # magic), EOFError (truncated or empty) or UnpicklingError (bad
            # payload). Its messages can span lines; a single line is the
            # contract the caller reads.
            reason = (str(error).splitlines() or [f"the saved weights could not be read ({type(error).__name__})"])[0]
            print(f"cannot load the model: {reason}", file=sys.stderr)
            return 2

    return run_viewer(
        device=args.device,
        settle=args.settle,
        mirror=not args.no_mirror,
        model=model,
        smooth=args.smooth,
        log=Path(args.log) if args.log is not None else None,
        lock_exposure_enabled=not args.auto_exposure,
    )


if __name__ == "__main__":
    raise SystemExit(main())
