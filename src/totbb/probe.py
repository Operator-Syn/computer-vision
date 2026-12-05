"""Headless measurement of the capture and segmentation stages.

Single responsibility: run the pipeline without a window and print what it
actually measured, so a number can be quoted in a report without a human
watching a preview.

This exists because a preview is not evidence. A moving picture tells the author
that something happened; this tells everyone what rate the frames arrived at and
what fraction of the frame the segmentation claimed.

Read-only with respect to the repository: it prints to stdout and writes nothing.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from .background import BackgroundModel
from .capture import Camera
from .silhouette import extract


def measure(frames: int, settle: int, device: str) -> dict[str, float | int | None]:
    """Capture a fixed number of frames and report pipeline measurements.

    Args:
        frames: number of frames to measure after calibration. Must be positive;
            each frame costs one delivered frame interval, so this sets the
            experiment's duration.
        settle: number of empty-scene frames used to build the reference. Must be
            at least 3, matching `BackgroundModel`'s floor.
        device: V4L2 device path.

    Returns:
        A mapping with:
            width, height — delivered frame size in pixels
            warmup_and_settle_seconds — wall-clock cost of calibration, in seconds
            measured_fps — frames divided by the wall-clock span of the measured
                phase, in frames per second. Computed from wall clock, never from
                summed stage times, so a slow camera cannot be hidden.
            mean_frame_ms — median per-frame processing cost in milliseconds
            max_frame_ms — worst single frame's processing cost, in milliseconds
            mean_foreground_ratio — mean fraction of frame pixels marked
                foreground, 0.0 to 1.0
            frames_with_silhouette — count of frames where a region passed the
                area floor
        Every value is None-safe: this function does not fail on an empty scene,
        because an empty scene is a legitimate measurement.

    Side effects:
        Opens and closes the camera. Prints nothing.

    Raises:
        RuntimeError: propagated from `Camera` when the device cannot be opened
            or drops a frame — a dead device is not a measurement result.
        ValueError: propagated when `frames` or `settle` is out of range.
    """
    if frames <= 0:
        raise ValueError(f"frames must be positive, got {frames}")
    if settle < 3:
        raise ValueError(f"settle must be at least 3, got {settle}")

    model = BackgroundModel(settle_frames=settle)
    processing_ms: list[float] = []
    foreground_ratios: list[float] = []
    silhouette_count = 0

    started_calibration = time.perf_counter()
    with Camera(device=device) as camera:
        # 1. Calibrate on the empty scene. Each `learn` call copies a greyscale
        #    frame, and the last one triggers the median, so this phase costs
        #    more than a plain read loop — which is why it is timed separately
        #    and never included in the throughput figure.
        while not model.learn(camera.read()):
            pass
        calibration_seconds = time.perf_counter() - started_calibration

        # 2. Measure the steady state. Timing starts at the first measured frame
        #    and stops after the last, so the rate is wall-clock frames per
        #    wall-clock second rather than an inference-only figure.
        first_read_at = time.perf_counter()
        for _ in range(frames):
            frame = camera.read()
            frame_started = time.perf_counter()

            mask = model.foreground(frame)
            foreground_ratios.append(float(np.count_nonzero(mask)) / mask.size)
            if extract(mask) is not None:
                silhouette_count += 1

            processing_ms.append((time.perf_counter() - frame_started) * 1000.0)
        elapsed = time.perf_counter() - first_read_at

        width, height = camera.frame_size or (0, 0)

    # 3. Report the median rather than the mean for the per-frame cost: one GC
    #    pause or scheduler preemption lands in a mean and never in a median,
    #    and the max is reported beside it so the tail is visible rather than
    #    hidden.
    return {
        "width": width,
        "height": height,
        "warmup_and_settle_seconds": round(calibration_seconds, 3),
        "measured_fps": round(frames / elapsed, 2) if elapsed > 0 else None,
        "mean_frame_ms": round(float(np.median(processing_ms)), 2),
        "max_frame_ms": round(float(np.max(processing_ms)), 2),
        "mean_foreground_ratio": round(float(np.mean(foreground_ratios)), 4),
        "frames_with_silhouette": silhouette_count,
    }


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the measurement, and print one line per statistic.

    Args:
        argv: argument list without the program name; None means sys.argv[1:].

    Returns:
        Process exit code: 0 on a completed measurement. Non-zero means the
        measurement did not happen, never that the scene was empty.

    Side effects:
        Opens the camera; writes the report to stdout.
    """
    parser = argparse.ArgumentParser(description="Measure capture rate and segmentation headlessly.")
    parser.add_argument("--frames", type=int, default=90, help="frames to measure after calibration (default 90)")
    parser.add_argument("--settle", type=int, default=25, help="empty-scene frames for the reference (default 25)")
    parser.add_argument("--device", default="/dev/video0", help="V4L2 device path (default /dev/video0)")
    args = parser.parse_args(argv)

    result = measure(frames=args.frames, settle=args.settle, device=args.device)

    print(f"frame size           : {result['width']}x{result['height']}")
    print(f"calibration seconds  : {result['warmup_and_settle_seconds']}")
    print(f"measured fps         : {result['measured_fps']}")
    print(f"processing median ms : {result['mean_frame_ms']}")
    print(f"processing worst ms  : {result['max_frame_ms']}")
    print(f"foreground ratio     : {result['mean_foreground_ratio']}")
    print(f"frames with player   : {result['frames_with_silhouette']}/{args.frames}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
