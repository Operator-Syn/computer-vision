"""Tests for the recording overlay.

The overlay is drawn on every frame the operator sees, so a row that spills
past its letters shows a ghost tail on the frame and a misaligned read.
"""

from __future__ import annotations

import numpy as np

import totbb.data.clip as clip

WIDTH = 640
HEIGHT = 480
GREY = 128


def test_annotate_outline_stays_within_three_pixels_of_the_fill() -> None:
    """The black outline must not spell out a second, wider string past the fill."""
    frame = np.full((HEIGHT, WIDTH, 3), GREY, dtype=np.uint8)
    clip._annotate(frame, ["recording 000 - hold still"], clip.PROMPT_COLOUR)

    drawn = np.any(frame != GREY, axis=2)
    fill = np.all(frame == clip.PROMPT_COLOUR, axis=2)
    assert fill.sum() > 0

    rightmost_drawn = int(np.nonzero(drawn)[1].max())
    rightmost_fill = int(np.nonzero(fill)[1].max())
    assert abs(rightmost_drawn - rightmost_fill) <= 3
