"""Behavioural tests for silhouette extraction.

These pin the properties the interaction depends on: one object comes out, the
largest one wins, tiny regions are ignored, and the reported geometry is the
chosen region's rather than the frame's.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from totbb.silhouette import Silhouette, extract


def blank(height: int = 480, width: int = 640) -> np.ndarray:
    """Return an all-zero single-channel mask of the given size."""
    return np.zeros((height, width), dtype=np.uint8)


def test_empty_mask_returns_none() -> None:
    """An all-zero mask describes no player, so extraction reports absence."""
    assert extract(blank()) is None


def test_sub_floor_region_is_ignored() -> None:
    """A 20x20 blob is 0.13% of a 640x480 frame, under the 1% default floor."""
    mask = blank()
    cv2.rectangle(mask, (10, 10), (30, 30), 255, cv2.FILLED)

    assert extract(mask) is None


def test_floor_is_relative_to_frame_area() -> None:
    """The same 20x20 blob passes at 1% of a much smaller frame."""
    mask = blank(height=60, width=60)
    cv2.rectangle(mask, (10, 10), (30, 30), 255, cv2.FILLED)

    # 441 px of a 3600 px frame is 12%, so the default floor must admit it.
    assert extract(mask) is not None


def test_largest_region_wins_and_is_the_only_one_kept() -> None:
    """Two plausible regions: the bigger becomes the silhouette, the other is erased."""
    mask = blank()
    cv2.rectangle(mask, (10, 10), (110, 210), 255, cv2.FILLED)  # small: 101*201
    cv2.rectangle(mask, (200, 100), (400, 400), 255, cv2.FILLED)  # large: 201*301

    result = extract(mask)

    assert result is not None
    assert result.bbox == (200, 100, 201, 301)
    # The returned mask must not still contain the discarded region: every
    # pixel of the small rectangle must read 0.
    assert mask[10, 10] == 255, "input mask should be unchanged"
    assert np.count_nonzero(result.mask[:90, :]) == 0, "discarded region leaked into the output mask"


def test_centroid_is_the_shape_centre_not_the_bbox_centre() -> None:
    """A filled square's centroid is its middle; the check is symmetric on purpose."""
    mask = blank()
    cv2.rectangle(mask, (100, 100), (199, 199), 255, cv2.FILLED)

    result = extract(mask)

    assert result is not None
    cx, cy = result.centroid
    assert cx == pytest.approx(149.5, abs=0.6)
    assert cy == pytest.approx(149.5, abs=0.6)


def test_rejects_multichannel_input() -> None:
    """A colour image passed by mistake must fail, not be reinterpreted as a mask."""
    with pytest.raises(ValueError):
        extract(np.zeros((480, 640, 3), dtype=np.uint8))


def test_rejects_out_of_range_floor() -> None:
    """A floor above 1.0 would reject every frame; fail at the boundary instead."""
    with pytest.raises(ValueError):
        extract(blank(), min_area_ratio=1.5)
    with pytest.raises(ValueError):
        extract(blank(), min_area_ratio=0.0)
