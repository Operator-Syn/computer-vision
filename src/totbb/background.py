"""Empty-scene model and foreground segmentation.

Single responsibility: decide which pixels of a frame differ from the scene the
camera memorised, and return that decision as a binary mask.

Nothing above this module needs to know how the reference was built. The only
contract is `foreground(frame) -> uint8 mask of 0 or 255, one channel, same
height and width as the frame`.
"""

from __future__ import annotations

import cv2
import numpy as np

# A grey-level difference below this is treated as sensor noise rather than a
# person. 25 of 255 is a starting point on a lit indoor scene; it is a number to
# tune against real footage, not a derived constant, and every measurement made
# with it must quote it.
DEFAULT_DIFFERENCE_THRESHOLD = 25

# The number of frames the median is taken over. Median, not mean: a passer-by
# occupies fewer than half the calibration frames and is therefore discarded
# entirely, where a mean would smear them across the reference and leave a
# permanent ghost that reads as a person standing still.
DEFAULT_SETTLE_FRAMES = 25

# Morphology sizes in pixels. The open pass removes speckle smaller than this so
# sensor grain never becomes a blob; the close pass fills gaps inside a body
# (between an arm and the torso) so one person stays one silhouette.
DEFAULT_OPEN_SIZE = 5
DEFAULT_CLOSE_SIZE = 9


class BackgroundModel:
    """Accumulates a reference image of the empty scene, then segments against it.

    Usage is two-phase and deliberately so: `learn()` is called repeatedly with
    an empty scene, then `foreground()` is called per frame forever after. A
    model that is never fully learned returns an all-zero mask rather than
    guessing, because a mask built from one frame is noise.

    Attributes:
        difference_threshold: grey-level difference required to call a pixel
            foreground, in 0..255.
        settle_frames: how many frames the reference is built from.
        is_ready: True once `settle_frames` frames have been learned.
    """

    def __init__(
        self,
        difference_threshold: int = DEFAULT_DIFFERENCE_THRESHOLD,
        settle_frames: int = DEFAULT_SETTLE_FRAMES,
        open_size: int = DEFAULT_OPEN_SIZE,
        close_size: int = DEFAULT_CLOSE_SIZE,
    ) -> None:
        """Configure the segmentation without touching any frame.

        Args:
            difference_threshold: grey-level difference in 0..255 that counts as
                foreground. Lower catches more of a dark silhouette but also more
                sensor noise.
            settle_frames: frames required before the reference is complete.
                Must be at least 3; a median over two frames is just an average.
            open_size: odd kernel size for the open pass, in pixels. 0 disables.
            close_size: odd kernel size for the close pass, in pixels. 0 disables.

        Raises:
            ValueError: if settle_frames < 3, the threshold is outside 0..255, or
                either kernel size is non-zero and even (OpenCV requires odd
                sizes for a centred kernel and silently rounds otherwise).
        """
        if not 0 <= difference_threshold <= 255:
            raise ValueError(f"difference_threshold must be 0..255, got {difference_threshold}")
        if settle_frames < 3:
            raise ValueError(f"settle_frames must be at least 3, got {settle_frames}")
        for name, size in (("open_size", open_size), ("close_size", close_size)):
            if size and size % 2 == 0:
                raise ValueError(f"{name} must be odd or 0, got {size}")

        self.difference_threshold = difference_threshold
        self.settle_frames = settle_frames
        self._open_kernel = (
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size)) if open_size else None
        )
        self._close_kernel = (
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size)) if close_size else None
        )

        self._samples: list[np.ndarray] = []
        self._reference: np.ndarray | None = None

    @property
    def is_ready(self) -> bool:
        """True when a reference image exists and `foreground()` will segment."""
        return self._reference is not None

    @property
    def reference_image(self) -> np.ndarray | None:
        """The learned empty-scene reference as `uint8`, or None if unlearned.

        Returned as a copy so a caller cannot mutate the model's own reference by
        accident; a modified reference would silently change every later mask.
        """
        return None if self._reference is None else self._reference.copy()

    def load_reference(self, reference: np.ndarray) -> None:
        """Adopt an externally computed reference image.

        This exists so segmentation can run offline, long after capture: a
        recording session saves its empty-scene reference to disk, and extraction
        reuses it here. The shape must match the frames it will be applied to.

        Args:
            reference: single-channel `uint8` image of the empty scene.

        Raises:
            ValueError: if the array is not a 2-D `uint8` image.
        """
        if reference.ndim != 2:
            raise ValueError(f"reference must be 2-D, got shape {reference.shape}")
        if reference.dtype != np.uint8:
            raise ValueError(f"reference must be uint8, got {reference.dtype}")
        self._reference = reference.copy()
        self._samples = []

    @property
    def progress(self) -> float:
        """Fraction of the calibration complete, 0.0 to 1.0."""
        return len(self._samples) / self.settle_frames

    def reset(self) -> None:
        """Discard the reference and any partial calibration.

        Side effects:
            Frees the stored sample frames and returns the model to the
            unlearned state, after which `foreground()` yields empty masks again.
        """
        self._samples = []
        self._reference = None

    def learn(self, frame: np.ndarray) -> bool:
        """Add one empty-scene frame to the reference.

        Args:
            frame: BGR image, `uint8`, shape (height, width, 3). Any size; the
                first frame fixes the expected shape for later calls.

        Returns:
            True when this call completed the reference, False while calibration
            is still in progress. Also True for every call made after it is
            already complete, which keeps the reporting loop simple.

        Side effects:
            Appends a greyscale copy of the frame (a copy, not a view, so the
            caller may reuse its buffer). On the completing call, computes the
            per-pixel median and stores it as the reference and drops the
            samples, leaving roughly one frame of memory instead of N.

        Raises:
            ValueError: if the frame is not a single 3-channel image, or does not
                match the shape of the frames already collected.
        """
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"expected a BGR frame of shape (h, w, 3), got {frame.shape}")
        if self._samples and frame.shape[:2] != self._samples[0].shape[:2]:
            raise ValueError(
                f"frame size changed during calibration: {self._samples[0].shape[:2]} then {frame.shape[:2]}"
            )

        # 1. Reduce to grey before storing. Segmentation compares brightness, not
        #    colour, so holding three channels would triple memory for no signal.
        self._samples.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

        # 2. An already-complete model ignores further learning rather than
        #    silently rebuilding; recalibration has to be asked for with reset().
        if self._reference is not None:
            return True
        if len(self._samples) < self.settle_frames:
            return False

        # 3. Median across time, per pixel. Cost is a sort of N values per pixel
        #    over the whole frame, so this is a one-off second, not a per-frame
        #    cost — it runs once, when calibration completes.
        stack = np.stack(self._samples, axis=0)
        self._reference = np.median(stack, axis=0).astype(np.uint8)

        # 4. Release the samples: the reference replaces them and keeping both
        #    would hold settle_frames frames of memory for the session's lifetime.
        self._samples = []
        return True

    def foreground(self, frame: np.ndarray) -> np.ndarray:
        """Return the mask of pixels that differ from the memorised scene.

        Args:
            frame: BGR image, `uint8`, shape (height, width, 3), matching the
                calibration shape.

        Returns:
            `uint8` array, shape (height, width), values 0 or 255. 255 marks
            foreground. Returns an all-zero mask when the model is not yet
            learned, because an unlearned model has nothing to compare against.

        Side effects:
            None. The reference is not adapted here — deliberate, since adapting
            on every frame lets a player who stands still for a while become
            part of the background, which reads to them as the toy losing them.

        Raises:
            ValueError: if the frame shape does not match the reference, or if
                the model is ready and the frame is not a 3-channel image.
        """
        if self._reference is None:
            return np.zeros(frame.shape[:2], dtype=np.uint8)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"expected a BGR frame of shape (h, w, 3), got {frame.shape}")

        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if grey.shape != self._reference.shape:
            raise ValueError(
                f"frame size {grey.shape} does not match the calibrated reference {self._reference.shape}"
            )

        # 1. Absolute difference, so a pixel counts whether it went lighter or
        #    darker than the empty scene.
        difference = cv2.absdiff(grey, self._reference)

        # 2. Threshold to binary. Everything at or below the threshold is noise.
        _, mask = cv2.threshold(difference, self.difference_threshold, 255, cv2.THRESH_BINARY)

        # 3. Open then close: open removes grain before it can become a blob,
        #    close repairs holes inside the body so one person is one region.
        #    Order matters — closing first would weld specks into the person.
        if self._open_kernel is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._open_kernel)
        if self._close_kernel is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._close_kernel)

        return mask
