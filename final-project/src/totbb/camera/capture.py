"""Camera frame source for the Shadow Beast pipeline.

Single responsibility: hand out BGR frames from one V4L2 device, and report what
that device actually delivers rather than what it advertises.

Consumers may rely on one contract: every frame returned by `Camera.read()` is a
`numpy.uint8` array of shape `(height, width, 3)` in BGR channel order, which is
what OpenCV's `VideoCapture` produces and what every consumer in this package
expects. The requested width and height are a request to the driver, not a
guarantee, so callers read the shape from the frame.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable

import cv2
import numpy as np

DEFAULT_DEVICE = "/dev/video0"

# The development camera is a USB 2.0 UVC device. Measured 2026-12-05 with
# `v4l2-ctl --stream-mmap --stream-count=60`: it advertises 30 fps at both
# 640x480 and 1280x720 and delivers 15.07 fps at both. The smaller frame
# therefore buys no extra rate, so the larger one is requested — it gives the
# silhouette roughly twice the linear resolution for free.
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720

# Frames read immediately after open() arrive before auto-exposure and white
# balance settle, and the first read can block for up to a second. Feeding those
# to the background model teaches it a frame the player will never reproduce.
DEFAULT_WARMUP = 10


def _v4l2_ctl(
    device: str,
    arguments: list[str],
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> subprocess.CompletedProcess[str]:
    """Run `v4l2-ctl` on `device`; a missing or unrunnable tool is a RuntimeError.

    `subprocess.run` raises `FileNotFoundError` when the program is absent. The
    exposure helpers promise a RuntimeError for every failure, so callers have one
    thing to catch.

    Args:
        device: V4L2 device path.
        arguments: command-line arguments after the device.
        runner: process launcher; defaults to `subprocess.run`.
    """
    try:
        return runner(
            ["v4l2-ctl", "-d", device, *arguments],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise RuntimeError(f"could not run v4l2-ctl: {error}") from error


def lock_exposure(
    device: str = DEFAULT_DEVICE,
    exposure: int | None = None,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> str:
    """Switch the camera to manual exposure and stop it adapting per frame.

    Auto-exposure brightens the whole frame when a person enters, which makes the
    empty-scene reference appear to have changed and corrupts every silhouette
    recorded during the burst. Locking the exposure before capture removes that
    failure at its source rather than trying to filter it out afterwards.

    Args:
        device: V4L2 device path.
        exposure: exposure time in the device's own units, usually
            hundred-microseconds. None leaves whatever manual value the device
            currently holds.
        runner: process launcher; defaults to `subprocess.run`.

    Returns:
        A one-line human-readable report of the resulting control values, so a
        capture session can record what the camera was actually doing.

    Side effects:
        Writes camera controls through `v4l2-ctl`. These persist after this
        process exits and affect any other application using the device until they
        are changed again.

    Raises:
        RuntimeError: if `v4l2-ctl` is missing or rejects the request. A capture
            session must not continue with auto-exposure silently still on.
    """

    def run(arguments: list[str]) -> subprocess.CompletedProcess[str]:
        return _v4l2_ctl(device, arguments, runner=runner)

    # 1. Manual mode first. Setting the exposure time before the control is
    #    manual is rejected by most drivers as inactive.
    manual = run(["--set-ctrl=auto_exposure=1"])
    if manual.returncode != 0:
        raise RuntimeError(f"could not switch {device} to manual exposure: {manual.stderr.strip()}")

    # 2. Only then set a fixed time, and only if one was supplied.
    if exposure is not None:
        fixed = run([f"--set-ctrl=exposure_time_absolute={exposure}"])
        if fixed.returncode != 0:
            raise RuntimeError(f"could not set exposure time on {device}: {fixed.stderr.strip()}")

    # 3. Stop the driver from trading exposure against frame rate. Left enabled,
    #    a long exposure lowers the delivered rate mid-session and the burst
    #    silently runs slower than the plan assumes.
    run(["--set-ctrl=exposure_dynamic_framerate=0"])

    # 4. Read back rather than assume. A driver may accept a write and clamp it.
    readback = run(["--get-ctrl=auto_exposure,exposure_time_absolute,exposure_dynamic_framerate"])
    return " ".join(readback.stdout.split()) or "controls written, no readback"


def restore_auto_exposure(
    device: str = DEFAULT_DEVICE,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> str:
    """Return the camera to automatic exposure and its dynamic frame rate.

    Args:
        device: V4L2 device path.
        runner: process launcher; defaults to `subprocess.run`.

    Returns:
        A one-line report of the resulting control value.

    Side effects:
        Writes camera controls through `v4l2-ctl`, affecting other applications
        using the device.

    Raises:
        RuntimeError: if `v4l2-ctl` is missing or rejects the request.
    """
    result = _v4l2_ctl(device, ["--set-ctrl=auto_exposure=3"], runner=runner)
    if result.returncode != 0:
        raise RuntimeError(f"could not restore auto exposure on {device}: {result.stderr.strip()}")
    # Undo the other half of lock_exposure. Some cameras have no such control, and
    # the exposure is already back to automatic, so a refusal here is not an error.
    _v4l2_ctl(device, ["--set-ctrl=exposure_dynamic_framerate=1"], runner=runner)
    readback = _v4l2_ctl(device, ["--get-ctrl=auto_exposure"], runner=runner)
    return " ".join(readback.stdout.split())


class Camera:
    """A single V4L2 camera that yields BGR frames on demand.

    Constructing the object performs no I/O; call `open()` or use it as a
    context manager. The camera is not thread-safe: one reader at a time.

    Attributes:
        device: V4L2 device path, e.g. "/dev/video0".
        width, height: requested frame size in pixels. The driver may return a
            different size, and often does — read `frame.shape` rather than
            trusting these, and read `frame_size` for what actually arrived.
        last_interval: seconds between the two most recently returned frames, or
            None until two frames have been read. This is measured delivery, not
            the requested rate.
    """

    def __init__(
        self,
        device: str = DEFAULT_DEVICE,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        warmup: int = DEFAULT_WARMUP,
    ) -> None:
        """Record the requested configuration; touch no hardware.

        Args:
            device: V4L2 device path.
            width, height: requested frame size in pixels. Both must be
                positive; the driver may round or reject them.
            warmup: number of frames to read and discard during `open()`. These
                cost real time (warmup / delivered_rate seconds) and exist to
                let sensor settings settle before the caller sees a frame.

        Raises:
            ValueError: if any dimension is not positive, or warmup is negative.
        """
        if width <= 0 or height <= 0:
            raise ValueError(f"frame size must be positive, got {width}x{height}")
        if warmup < 0:
            raise ValueError(f"warmup must be non-negative, got {warmup}")

        self.device = device
        self.width = width
        self.height = height
        self.warmup = warmup
        self.last_interval: float | None = None

        self._capture: cv2.VideoCapture | None = None
        self._frame_size: tuple[int, int] | None = None
        self._last_read_at: float | None = None

    @property
    def frame_size(self) -> tuple[int, int] | None:
        """The (width, height) the driver actually delivered, or None if unopened."""
        return self._frame_size

    def open(self) -> None:
        """Open the device and discard the warm-up frames.

        Raises:
            RuntimeError: if the device cannot be opened or returns no frame at
                all. A device that is present but busy raises here rather than
                failing later inside `read()`, so the caller learns at start-up.
        """
        # 1. Open through the V4L2 backend explicitly. The default backend may
        #    pick GStreamer on some installs and negotiate a different format
        #    than the MJPEG mode this camera is fastest in.
        capture = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"could not open camera {self.device!r}")

        # 2. Request MJPG before the size: the driver negotiates the format and
        #    the frame size together, and asking for size first can leave it on
        #    the uncompressed YUYV path, which delivers 10 fps at 720p on this
        #    device instead of 15.
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        # 3. Ask for the smallest driver-side buffer. A deep queue would hand
        #    back stale frames after a stall, which reads as input lag.
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # 4. Burn the warm-up frames. Each read may block, so this is time spent,
        #    not work done; the loop drains whatever the driver already queued.
        for _ in range(self.warmup):
            if not capture.read()[0]:
                capture.release()
                raise RuntimeError(f"camera {self.device!r} produced no frame during warm-up")

        self._capture = capture
        self._last_read_at = None
        self.last_interval = None

        # Record the delivered size from a real frame rather than from the
        # requested values, which the driver may have silently ignored.
        ok, frame = capture.read()
        if not ok:
            capture.release()
            self._capture = None
            raise RuntimeError(f"camera {self.device!r} produced no frame after warm-up")
        height, width = frame.shape[:2]
        self._frame_size = (width, height)

    def read(self) -> np.ndarray:
        """Return the next BGR frame.

        Returns:
            `numpy.uint8` array of shape (height, width, 3), BGR channel order,
            sized as the driver delivers it — see `frame_size`.

        Side effects:
            Updates `last_interval` with the wall-clock gap since the previous
            successful read, which callers use to size time-based gates.

        Raises:
            RuntimeError: if the camera is not open, or the driver fails to
                deliver a frame. Both mean the pipeline cannot continue; there
                is no retry inside this method, because a dead device does not
                recover within a frame interval.
        """
        if self._capture is None:
            raise RuntimeError("camera is not open; call open() first")

        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"camera {self.device!r} dropped a frame")

        # Measure the interval from consecutive successful reads only. Timing the
        # attempt would include any stall, which is exactly the number a consumer
        # must not build a frame-count gate on.
        now = time.perf_counter()
        if self._last_read_at is not None:
            self.last_interval = now - self._last_read_at
        self._last_read_at = now

        return frame

    def close(self) -> None:
        """Release the device. Safe to call twice and safe on an unopened camera."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> Camera:
        """Open on entry so `with Camera() as camera:` is the only setup needed."""
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Release the device even when the body raised, so the node is freed."""
        self.close()
