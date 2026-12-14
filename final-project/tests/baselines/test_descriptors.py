"""Tests for the four hand-made shape descriptors.

Every mask is a 128x128 PNG written to `tmp_path` and drawn from rectangles or
ellipses, so each expected distance follows from the geometry rather than from a
recorded number. The Hu-moment distance is checked against `cv2.matchShapes`, and
the vectorised dynamic time warping against a plain scalar implementation, on
random input.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from totbb.baselines.descriptors import (
    DESCRIPTOR_NAMES,
    dtw_distances,
    hu_distances,
    load_mask,
    pairwise,
    prepare,
    turning_points,
)
from totbb.data.dataset import Record


def write_mask(root: Path, name: str, mask: np.ndarray, pose: str = "standing") -> Record:
    """Write one 128x128 mask and return a record that points at it."""
    path = root / name
    cv2.imwrite(str(path), mask)
    return Record(path=path, participant="test", session=f"session-{name}", pose=pose, frame_index=0)


def block(rows: tuple[int, int], cols: tuple[int, int]) -> np.ndarray:
    """Return a 128x128 mask with a filled rectangle."""
    mask = np.zeros((128, 128), np.uint8)
    mask[rows[0] : rows[1], cols[0] : cols[1]] = 255
    return mask


def largest_contour(mask: np.ndarray) -> np.ndarray:
    """Return the largest outer contour of a mask, the way the descriptor defines it."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("no contour")
    return max(contours, key=cv2.contourArea).astype(np.float32)


def scalar_dtw(a: np.ndarray, b: np.ndarray, band: int) -> float:
    """Plain dynamic time warping on two angle sequences, normalised by path length.

    Candidate order is diagonal, up, left; the first minimum wins, as in the
    vectorised version. Cells outside the Sakoe-Chiba band stay infinite.
    """
    n = len(a)
    cost = np.abs(a[:, None] - b[None, :])
    total = np.full((n, n), np.inf)
    steps = np.zeros((n, n), int)
    for i in range(n):
        for j in range(max(0, i - band), min(n, i + band + 1)):
            if i == 0 and j == 0:
                total[i, j] = cost[i, j]
                steps[i, j] = 1
                continue
            candidates: list[tuple[float, int]] = []
            if i > 0 and j > 0:
                candidates.append((total[i - 1, j - 1], steps[i - 1, j - 1]))
            if i > 0:
                candidates.append((total[i - 1, j], steps[i - 1, j]))
            if j > 0:
                candidates.append((total[i, j - 1], steps[i, j - 1]))
            best, length = min(candidates, key=lambda pair: pair[0])
            total[i, j] = cost[i, j] + best
            steps[i, j] = length + 1
    return float(total[n - 1, n - 1] / steps[n - 1, n - 1])


@pytest.mark.parametrize("descriptor", DESCRIPTOR_NAMES)
def test_identical_masks_have_zero_distance(tmp_path, descriptor):
    record = write_mask(tmp_path, "one.png", block((40, 80), (50, 72)))
    prepared = prepare([record], descriptor)
    distance = pairwise(prepared, prepared, descriptor)
    assert distance.shape == (1, 1)
    assert distance[0, 0] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("descriptor", ("raw_iou", "aligned_iou"))
def test_the_two_iou_distances_are_symmetric(tmp_path, descriptor):
    first = prepare([write_mask(tmp_path, "a.png", block((30, 70), (40, 60)))], descriptor)
    second = prepare([write_mask(tmp_path, "b.png", block((35, 74), (45, 61)))], descriptor)
    forward = pairwise(first, second, descriptor)
    backward = pairwise(second, first, descriptor)
    assert forward == pytest.approx(backward.T)


def test_raw_iou_is_not_invariant_to_a_shift(tmp_path):
    original = write_mask(tmp_path, "a.png", block((44, 64), (44, 64)))
    shifted = write_mask(tmp_path, "b.png", block((44, 64), (54, 74)))
    prepared = prepare([original, shifted], "raw_iou")
    assert 1.0 - pairwise(prepared, prepared, "raw_iou")[0, 1] < 0.9
    assert pairwise(prepared, prepared, "raw_iou")[0, 1] > 0.5


def test_aligned_iou_ignores_a_translation_that_raw_iou_does_not(tmp_path):
    original = write_mask(tmp_path, "a.png", block((44, 64), (44, 64)))
    shifted = write_mask(tmp_path, "b.png", block((44, 64), (54, 74)))
    raw = prepare([original, shifted], "raw_iou")
    aligned = prepare([original, shifted], "aligned_iou", scale=40.0)
    assert pairwise(raw, raw, "raw_iou")[0, 1] > 0.5
    assert pairwise(aligned, aligned, "aligned_iou")[0, 1] == pytest.approx(0.0, abs=1e-9)


def test_aligned_iou_normalises_a_scale_change_that_raw_iou_does_not(tmp_path):
    small = write_mask(tmp_path, "a.png", block((44, 64), (44, 64)))
    large = write_mask(tmp_path, "b.png", block((34, 74), (34, 74)))
    raw = prepare([small, large], "raw_iou")
    aligned = prepare([small, large], "aligned_iou", scale=40.0)
    assert pairwise(raw, raw, "raw_iou")[0, 1] > 0.5
    assert pairwise(aligned, aligned, "aligned_iou")[0, 1] < 0.02


def test_hu_distance_equals_match_shapes_on_random_rectangles(tmp_path):
    rng = np.random.default_rng(7)
    masks = []
    for _ in range(10):
        row, column = (int(value) for value in rng.integers(20, 60, 2))
        height, width = (int(value) for value in rng.integers(15, 50, 2))
        masks.append(block((row, row + height), (column, column + width)))
    records = [write_mask(tmp_path, f"{index}.png", mask) for index, mask in enumerate(masks)]
    prepared = prepare(records, "hu")
    got = hu_distances(prepared[:5], prepared[5:])
    for left in range(5):
        for right in range(5):
            expected = cv2.matchShapes(
                largest_contour(masks[left]), largest_contour(masks[right + 5]), cv2.CONTOURS_MATCH_I1, 0
            )
            assert got[left, right] == pytest.approx(expected, abs=1e-9)


def test_hu_distance_handles_zero_moments_like_opencv(tmp_path):
    empty = write_mask(tmp_path, "empty.png", np.zeros((128, 128), np.uint8))
    filled = write_mask(tmp_path, "filled.png", block((40, 80), (50, 70)))
    prepared = prepare([empty, filled], "hu")
    assert pairwise(prepared[:1], prepared[:1], "hu")[0, 0] == 0.0
    assert pairwise(prepared[:1], prepared[1:], "hu")[0, 0] == np.finfo(np.float64).max


@pytest.mark.parametrize("band", (5, 48))
def test_vectorised_dtw_equals_scalar_dtw(band):
    rng = np.random.default_rng(11)
    queries = rng.uniform(-math.pi, math.pi, size=(6, 48))
    references = rng.uniform(-math.pi, math.pi, size=(5, 48))
    got = dtw_distances(queries, references, band)
    expected = np.array([[scalar_dtw(query, reference, band) for reference in references] for query in queries])
    assert got == pytest.approx(expected, abs=1e-12)


def test_turning_samples_start_at_the_topmost_then_leftmost_contour_point(tmp_path):
    mask = np.zeros((128, 128), np.uint8)
    mask[30:100, 50:56] = 255
    mask[30:36, 20:56] = 255
    record = write_mask(tmp_path, "corner.png", mask)
    samples = turning_points(load_mask(record.path), points=32)
    assert samples.shape == (32, 2)
    # The top row of this L is rows 30..35, columns 20..55; the leftmost point of
    # that row is (20, 30) in (x, y) order, and the sequence starts there.
    assert samples[0] == pytest.approx((20.0, 30.0))


def test_a_mask_is_read_as_a_binary_foreground(tmp_path):
    record = write_mask(tmp_path, "one.png", block((10, 20), (10, 20)))
    mask = load_mask(record.path)
    assert mask.shape == (128, 128)
    assert mask.dtype == np.bool_
    assert mask.sum() == 100
