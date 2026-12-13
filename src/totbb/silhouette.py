"""Largest-blob silhouette extraction.

Single responsibility: turn a binary foreground mask into the one object the
interaction cares about — the player — carrying its filled outline, bounding
box, centroid and area.

The module deliberately keeps only the largest region. Multiple people, a chair
and a poster all produce foreground; the interaction is defined around one
player, so the rest is discarded here rather than reasoned about by every
caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# The smallest region that can plausibly be the player, as a fraction of frame
# area. At 1280x720 this is 9216 px, roughly a 96x96 square: a person standing
# three metres back is several times that, while a hand alone is not, and a
# hand alone is what the creature should ignore. It is a starting value to be
# checked against recorded footage, not a derived constant.
DEFAULT_MIN_AREA_RATIO = 0.01


@dataclass(frozen=True)
class Silhouette:
    """The player's outline, as extracted from one frame.

    Attributes:
        mask: `uint8` array, shape (height, width), values 0 or 255. The filled
            region of the chosen contour only — every other blob is erased, so
            this mask can be compared directly against another silhouette.
        contour: `int32` array of shape (N, 1, 2) in (x, y) image coordinates,
            as OpenCV's `findContours` returns it. Not closed: the last point is
            not repeated.
        bbox: (x, y, width, height) of the contour's upright bounding box, in
            pixels, with the origin at the top-left of the frame.
        centroid: (x, y) pixel coordinates of the region's centre of mass.
            Fractional; computed from image moments, so it is the shape's true
            centroid rather than the bounding box centre.
        area: contour area in pixels, filled, as computed by `cv2.contourArea`.
    """

    mask: np.ndarray
    contour: np.ndarray
    bbox: tuple[int, int, int, int]
    centroid: tuple[float, float]
    area: float


def extract(mask: np.ndarray, min_area_ratio: float = DEFAULT_MIN_AREA_RATIO) -> Silhouette | None:
    """Find the largest foreground region and describe it.

    Args:
        mask: binary foreground mask, `uint8`, shape (height, width), values 0
            or 255. A multi-channel array is rejected rather than converted, so
            a colour image passed by mistake fails loudly instead of being
            interpreted as a mask.
        min_area_ratio: smallest acceptable region as a fraction of frame area,
            in 0.0..1.0. Regions below it are treated as absent.

    Returns:
        A `Silhouette` for the largest region, or None when the mask is empty,
        every region is below the floor, or the centroid cannot be computed
        (which happens only for a zero-area contour).

    Raises:
        ValueError: if the mask is not a 2-D array, or min_area_ratio is outside
            0.0..1.0 or not positive.
    """
    if mask.ndim != 2:
        raise ValueError(f"expected a single-channel mask, got shape {mask.shape}")
    if not 0.0 < min_area_ratio <= 1.0:
        raise ValueError(f"min_area_ratio must be in (0.0, 1.0], got {min_area_ratio}")

    # 1. External contours only. A hole inside the body is repaired by the
    #    background model's close pass, and asking for internal contours would
    #    turn one person into several regions.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # 2. Pick the largest by filled area. `contourArea` rather than the bounding
    #    box, because a thin raised arm has a large box and a small body.
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))

    # 3. Apply the floor in frame-relative terms, so the same setting behaves the
    #    same way whether the frame is 640x480 or 1280x720.
    frame_area = float(mask.shape[0] * mask.shape[1])
    if area < min_area_ratio * frame_area:
        return None

    # 4. Centroid from image moments. m00 is the area in pixel units; a zero
    #    value means the contour enclosed nothing, and dividing by it is the
    #    only way this function could raise — so it is checked here and the
    #    frame is reported as absent instead.
    moments = cv2.moments(largest)
    if moments["m00"] == 0:
        return None
    centroid = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])

    # 5. Rebuild a clean mask holding only the chosen contour, filled. This is
    #    the array later stages compare, so it must contain one object and no
    #    speckle from regions that were discarded.
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [largest], contourIdx=-1, color=255, thickness=cv2.FILLED)

    x, y, width, height = cv2.boundingRect(largest)
    return Silhouette(
        mask=filled,
        contour=largest,
        bbox=(x, y, width, height),
        centroid=centroid,
        area=area,
    )
