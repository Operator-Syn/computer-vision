"""Tests for mask-safe augmentation.

The failure these guard against is quiet: augmentation that turns a hard outline
into a grey ramp, or that draws the same variant for every sample because the
generator was reseeded inside the loop. Neither raises an error; both change what
the model learns.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from totbb.training.augment import augment_mask, is_binary


def sample_mask(size: int = 128) -> np.ndarray:
    """A silhouette-shaped mask: a body bar with a horizontal arm."""
    mask = np.zeros((size, size), np.uint8)
    cv2.rectangle(mask, (58, 20), (70, 108), 255, -1)
    cv2.rectangle(mask, (10, 44), (118, 56), 255, -1)
    return mask


def test_output_stays_binary():
    """A warped mask must be 0 or 255, never a ramp the classifier misreads."""
    out = augment_mask(sample_mask(), np.random.default_rng(1))

    assert is_binary(out)
    assert set(np.unique(out)) <= {0, 255}


def test_output_keeps_shape_and_dtype():
    """The classifier expects the canonical size and type downstream."""
    mask = sample_mask()

    out = augment_mask(mask, np.random.default_rng(2))

    assert out.shape == mask.shape
    assert out.dtype == np.uint8


def test_same_seed_reproduces_the_same_augmentation():
    """A seeded run has to replay its own augmentations exactly."""
    first = augment_mask(sample_mask(), np.random.default_rng(7))
    second = augment_mask(sample_mask(), np.random.default_rng(7))

    assert np.array_equal(first, second)


def test_different_seeds_differ():
    """Two seeds must not produce one fixed transform for every sample."""
    first = augment_mask(sample_mask(), np.random.default_rng(7))
    second = augment_mask(sample_mask(), np.random.default_rng(8))

    assert not np.array_equal(first, second)


def test_a_shared_generator_varies_across_samples():
    """One generator advanced per call is what makes an epoch varied.

    Reseeding inside `__getitem__` would pass every other test here and still give
    the model the same image on every pass, so this checks the sequence, not one call.
    """
    rng = np.random.default_rng(3)
    outputs = [augment_mask(sample_mask(), rng) for _ in range(5)]

    distinct = {out.tobytes() for out in outputs}
    assert len(distinct) > 1


def test_foreground_area_stays_in_a_plausible_range():
    """A rotation should move the outline, not erase or double the body."""
    mask = sample_mask()
    original = int((mask > 0).sum())

    for seed in range(5):
        out = augment_mask(mask, np.random.default_rng(seed))
        area = int((out > 0).sum())
        assert 0.5 * original < area < 2.0 * original


def test_flip_can_be_disabled():
    """Asymmetric classes must be able to turn the flip off entirely."""
    mask = sample_mask()
    # A shape that is not symmetric: if flipping happened, this would change.
    marker = np.zeros((128, 128), np.uint8)
    marker[10:20, 10:20] = 255

    outputs = [augment_mask(marker, np.random.default_rng(seed), flip=False, morph_chance=0) for seed in range(6)]

    # Rotation and shift may move the square, but its centre must stay on the same
    # side of the frame; a flip would put it opposite.
    centres = [np.argwhere(out > 0).mean(axis=0) for out in outputs]
    assert all(centre[1] < mask.shape[1] / 2 for centre in centres)


def test_rejects_a_non_binary_shaped_input():
    """A 3-channel or float input is a caller bug, not something to coerce."""
    with pytest.raises(ValueError):
        augment_mask(np.zeros((128, 128, 3), np.uint8), np.random.default_rng(0))
    with pytest.raises(ValueError):
        augment_mask(np.zeros((128, 128), np.float32), np.random.default_rng(0))
