"""Behavioural tests for the empty-scene model.

The model's job is to say "this pixel is not the room". These tests pin that it
reports nothing before calibration, finds a solid change after it, and refuses
configurations that would silently do something else.
"""

from __future__ import annotations

import numpy as np
import pytest

from totbb.camera.background import BackgroundModel


def room(value: int = 120, height: int = 120, width: int = 160) -> np.ndarray:
    """Return a uniform BGR frame standing in for an empty, evenly lit wall."""
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_unlearned_model_returns_no_foreground() -> None:
    """Before calibration the model has no reference, so it must claim nothing."""
    model = BackgroundModel(settle_frames=3)

    mask = model.foreground(room())

    assert mask.shape == (120, 160)
    assert np.count_nonzero(mask) == 0


def test_calibration_completes_after_settle_frames() -> None:
    """learn() reports completion exactly once, on the settle-th frame."""
    model = BackgroundModel(settle_frames=3)

    assert model.learn(room()) is False
    assert model.learn(room()) is False
    assert model.learn(room()) is True
    assert model.is_ready


def test_identical_frame_produces_almost_no_foreground() -> None:
    """A frame identical to the reference differs by zero, so nothing is foreground."""
    model = BackgroundModel(settle_frames=3)
    for _ in range(3):
        model.learn(room())

    mask = model.foreground(room())

    assert np.count_nonzero(mask) == 0


def test_solid_change_is_detected() -> None:
    """A bright 60x60 patch stands in for a person and must be segmented."""
    model = BackgroundModel(settle_frames=3)
    for _ in range(3):
        model.learn(room())

    occupied = room()
    occupied[30:90, 50:110] = 240
    mask = model.foreground(occupied)

    # The patch's centre must be foreground.
    assert mask[60, 80] == 255
    # And the untouched corner must not be.
    assert mask[5, 5] == 0


def test_median_ignores_a_frame_that_is_not_the_room() -> None:
    """One frame with an intruder must not become part of the reference.

    This is the whole reason the reference is a median rather than a mean: a
    passer-by during calibration occupies fewer than half the frames.
    """
    model = BackgroundModel(settle_frames=5)
    for index in range(5):
        frame = room()
        if index == 2:
            frame[:] = 20  # one dark, intruded frame
        model.learn(frame)

    # The reference must equal the room, so the now-empty room shows nothing.
    mask = model.foreground(room())

    assert np.count_nonzero(mask) == 0


def test_reset_returns_to_unlearned_state() -> None:
    """reset() must discard the reference, so foreground goes quiet again."""
    model = BackgroundModel(settle_frames=3)
    for _ in range(3):
        model.learn(room())
    assert model.is_ready

    model.reset()

    assert not model.is_ready
    assert np.count_nonzero(model.foreground(room())) == 0


def test_rejects_even_kernel_size() -> None:
    """OpenCV silently rounds even kernel sizes; a wrong kernel should fail loudly."""
    with pytest.raises(ValueError):
        BackgroundModel(open_size=4)


def test_rejects_too_few_settle_frames() -> None:
    """A median over two frames is an average, which is the bug this prevents."""
    with pytest.raises(ValueError):
        BackgroundModel(settle_frames=2)
