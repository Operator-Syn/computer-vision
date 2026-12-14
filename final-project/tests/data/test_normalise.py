"""Behavioural tests for canonical silhouette normalisation.

These pin the three invariances the project is named for, because each one can
break silently while the output still looks like a plausible silhouette.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from totbb.data.normalise import canonical_mask, empty_mask
from totbb.camera.silhouette import extract


def frame(height: int = 480, width: int = 640) -> np.ndarray:
    """Return an all-zero mask of the given frame size."""
    return np.zeros((height, width), dtype=np.uint8)


def silhouette_from(mask: np.ndarray):
    """Extract the silhouette from a mask, failing loudly if there is none."""
    result = extract(mask)
    assert result is not None, "fixture produced no silhouette"
    return result


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two binary masks, in 0.0..1.0."""
    a = a > 0
    b = b > 0
    union = np.count_nonzero(a | b)
    if union == 0:
        return 1.0
    return np.count_nonzero(a & b) / union


def test_output_shape_and_values() -> None:
    """The canonical mask is square, uint8, and holds exactly two values."""
    mask = frame()
    cv2.rectangle(mask, (100, 100), (199, 299), 255, cv2.FILLED)

    canonical = canonical_mask(silhouette_from(mask))

    assert canonical.shape == (128, 128)
    assert canonical.dtype == np.uint8
    assert set(np.unique(canonical)) <= {0, 255}


def test_translation_is_removed() -> None:
    """The same shape at two frame positions must produce identical output."""
    left = frame()
    cv2.rectangle(left, (50, 50), (149, 249), 255, cv2.FILLED)

    right = frame()
    cv2.rectangle(right, (400, 180), (499, 379), 255, cv2.FILLED)

    assert np.array_equal(canonical_mask(silhouette_from(left)), canonical_mask(silhouette_from(right)))


def test_scale_is_removed() -> None:
    """The same pose at twice the pixel size must come out almost identical.

    Resampling introduces a few boundary pixels, so the assertion is on overlap
    rather than exact equality.
    """
    small = frame()
    cv2.rectangle(small, (100, 100), (199, 249), 255, cv2.FILLED)

    large = frame()
    cv2.rectangle(large, (50, 50), (249, 349), 255, cv2.FILLED)

    score = iou(canonical_mask(silhouette_from(small)), canonical_mask(silhouette_from(large)))

    assert score > 0.95, f"scale invariance failed: IoU {score:.3f}"


def test_aspect_ratio_is_preserved() -> None:
    """A tall narrow silhouette must stay tall rather than being stretched.

    Stretching everything into a square would make a crouch resemble a stand,
    which is the confusion the classifier is already at risk of.
    """
    mask = frame()
    # 60 wide by 240 tall: aspect 0.25.
    cv2.rectangle(mask, (100, 100), (159, 339), 255, cv2.FILLED)

    canonical = canonical_mask(silhouette_from(mask))
    _, _, width, height = cv2.boundingRect(
        cv2.findContours(canonical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    )

    measured = width / height
    assert measured == pytest.approx(0.25, abs=0.05), f"aspect changed to {measured:.3f}"


def test_different_poses_are_not_collapsed_together() -> None:
    """A wide shape and a tall shape must not normalise to the same image.

    This is the test that would fail if the padding step were replaced by a
    squash-to-square resize.
    """
    tall = frame()
    cv2.rectangle(tall, (300, 100), (359, 339), 255, cv2.FILLED)

    wide = frame()
    cv2.rectangle(wide, (200, 200), (439, 259), 255, cv2.FILLED)

    score = iou(canonical_mask(silhouette_from(tall)), canonical_mask(silhouette_from(wide)))

    assert score < 0.5, f"distinct poses normalised too close: IoU {score:.3f}"


def test_empty_bounding_box_is_rejected() -> None:
    """A silhouette with no extent cannot be normalised and must fail loudly."""
    mask = frame()
    cv2.rectangle(mask, (100, 100), (199, 299), 255, cv2.FILLED)
    broken = silhouette_from(mask)

    # Rebuild the dataclass with a degenerate box rather than hand-editing pixels.
    from dataclasses import replace

    with pytest.raises(ValueError):
        canonical_mask(replace(broken, bbox=(10, 10, 0, 50)))


def test_non_positive_size_is_rejected() -> None:
    """A zero or negative side length is a caller error, not a clamp."""
    mask = frame()
    cv2.rectangle(mask, (100, 100), (199, 299), 255, cv2.FILLED)
    silhouette = silhouette_from(mask)

    with pytest.raises(ValueError):
        canonical_mask(silhouette, size=0)


def test_empty_mask_is_all_zero() -> None:
    """The no-player placeholder must be empty and correctly shaped."""
    placeholder = empty_mask()

    assert placeholder.shape == (128, 128)
    assert np.count_nonzero(placeholder) == 0
