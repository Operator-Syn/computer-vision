"""Tests for the frame selection used by offline extraction.

Extraction is re-run whenever a setting changes, so which frames a configuration
selects has to be predictable without opening a video.
"""

from __future__ import annotations

import pytest

from totbb.data.dataset import POSES
from totbb.data.extract import select_frames


def test_defaults_keep_everything():
    """With no arguments every frame is selected, in order."""
    assert select_frames(5) == [0, 1, 2, 3, 4]


def test_skip_discards_the_start():
    """The settling frames at the head of a take are what `skip` removes."""
    assert select_frames(10, skip=3) == [3, 4, 5, 6, 7, 8, 9]


def test_every_sub_samples():
    """Near-duplicate frames are dropped by striding."""
    assert select_frames(10, every=3) == [0, 3, 6, 9]


def test_skip_and_every_compose():
    """Striding starts after the skip, not before it."""
    assert select_frames(10, skip=2, every=2) == [2, 4, 6, 8]


def test_limit_caps_the_selection():
    """A cap applies after skipping and striding, so it keeps the earliest."""
    assert select_frames(100, skip=10, every=5, limit=3) == [10, 15, 20]


def test_skip_beyond_length_yields_nothing():
    """Asking to skip more frames than exist selects none, rather than failing."""
    assert select_frames(4, skip=10) == []


def test_empty_clip_selects_nothing():
    """A clip that reports zero frames is not an error here."""
    assert select_frames(0) == []


def test_negative_arguments_are_rejected():
    """Bad arguments are caller errors, not clamps."""
    with pytest.raises(ValueError):
        select_frames(-1)
    with pytest.raises(ValueError):
        select_frames(10, skip=-1)
    with pytest.raises(ValueError):
        select_frames(10, every=0)
    with pytest.raises(ValueError):
        select_frames(10, limit=-2)


def _write_session(tmp_path, frames=12, height=240, width=320):
    """Build a synthetic session: a flat reference and a clip with a moving blob."""
    import cv2
    import numpy as np

    session = tmp_path / "s1"
    session.mkdir()

    reference = np.full((height, width), 110, dtype=np.uint8)
    cv2.imwrite(str(session / "reference.png"), reference)

    writer = cv2.VideoWriter(str(session / "d3_idle.avi"), cv2.VideoWriter.fourcc(*"MJPG"), 15.0, (width, height))
    assert writer.isOpened(), "synthetic clip could not be created"
    for i in range(frames):
        frame = cv2.cvtColor(reference, cv2.COLOR_GRAY2BGR)
        # A bright block standing where a person would, drifting slowly.
        cv2.rectangle(frame, (120 + i, 40), (190 + i, 200), (240, 240, 240), cv2.FILLED)
        writer.write(frame)
    writer.release()

    (session / "session.json").write_text(
        '{"participant": "p1", "reference": "reference.png", "takes": '
        '[{"pose": "' + POSES[0] + '", "clip": "d3_idle.avi", '
        '"seconds": 1.0, "frames": 12, "fps": 15.0}]}'
    )
    return session


def test_extract_session_writes_masks_and_manifest(tmp_path):
    """A synthetic take must produce masks and a manifest the loader can read."""
    from totbb.data.dataset import read_manifest
    from totbb.data.extract import extract_session

    session = _write_session(tmp_path)
    out = tmp_path / "out"

    counts = extract_session(session, out, every=2)

    assert counts == {"d3_idle.avi": 6}
    masks = sorted((out / "p1" / POSES[0]).glob("*.png"))
    assert len(masks) == 6

    records = read_manifest(out / "manifest.csv")
    assert len(records) == 6
    assert {r.pose for r in records} == {POSES[0]}
    assert all(r.session == "s1" for r in records)


def test_extract_session_rejects_missing_reference(tmp_path):
    """Without a reference nothing can be segmented, so it fails before writing."""
    from totbb.data.extract import extract_session

    session = _write_session(tmp_path)
    (session / "reference.png").unlink()

    with pytest.raises(FileNotFoundError, match=r"reference.png"):
        extract_session(session, tmp_path / "out")


def test_extraction_is_idempotent(tmp_path):
    """Re-running extraction must not duplicate manifest rows or leave stale masks."""
    from totbb.data.dataset import read_manifest
    from totbb.data.extract import extract_session

    session = _write_session(tmp_path)
    out = tmp_path / "out"

    first = extract_session(session, out)
    second = extract_session(session, out)

    assert first == second
    assert len(read_manifest(out / "manifest.csv")) == 12
    assert len(list((out / "p1" / POSES[0]).glob("*.png"))) == 12


def test_extraction_clears_masks_when_fewer_are_kept(tmp_path):
    """A stricter setting must not leave the previous run's extra masks behind."""
    from totbb.data.extract import extract_session

    session = _write_session(tmp_path)
    out = tmp_path / "out"

    extract_session(session, out)
    assert len(list((out / "p1" / POSES[0]).glob("*.png"))) == 12

    extract_session(session, out, every=3)

    assert len(list((out / "p1" / POSES[0]).glob("*.png"))) == 4
