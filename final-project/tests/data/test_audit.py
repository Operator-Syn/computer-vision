"""Tests for the split audit.

The audit decides whether a number may be reported, so these tests pin the
arithmetic that a report will quote: the interval, the minimum detectable gap,
and the difference between frames and independent takes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from totbb.data.audit import (
    accuracy_interval,
    audit_split,
    format_audit,
    largest_class_baseline,
    minimum_detectable_difference,
    summarise,
    take_ids,
)
from totbb.data.dataset import POSES, Record, split


def make_records(sessions=("s1", "s2"), per_class=50, poses=POSES) -> list[Record]:
    """Build records with one take per pose per session."""
    return [
        Record(Path(f"{session}-{pose}-{index}.png"), "p1", session, pose, index)
        for session in sessions
        for pose in poses
        for index in range(per_class)
    ]


def test_interval_brackets_the_estimate():
    """A 5-of-10 result must not be quoted as anything tighter than a wide band."""
    low, high = accuracy_interval(5, 10)

    assert low < 0.5 < high
    assert 0.2 < low < 0.3
    assert 0.7 < high < 0.8


def test_interval_stays_inside_zero_one():
    """Wilson never reports a negative lower bound, unlike the textbook interval."""
    assert accuracy_interval(0, 10)[0] == 0.0
    assert accuracy_interval(10, 10)[1] == 1.0


def test_interval_narrows_with_more_frames():
    """The whole point of more data is a tighter band."""
    narrow = accuracy_interval(100, 200)
    wide = accuracy_interval(10, 20)

    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_interval_rejects_impossible_counts():
    """A count outside 0..total is a caller bug, not a 0 or 1 result."""
    with pytest.raises(ValueError):
        accuracy_interval(11, 10)
    with pytest.raises(ValueError):
        accuracy_interval(0, 0)


def test_minimum_detectable_difference_matches_the_arithmetic():
    """200 test frames cannot separate runs closer than about ten points."""
    assert minimum_detectable_difference(200) == pytest.approx(0.098, abs=0.002)
    assert minimum_detectable_difference(447) == pytest.approx(0.066, abs=0.002)


def test_minimum_detectable_difference_shrinks_with_more_frames():
    """More test frames buy finer resolution, which is why the count is reported."""
    assert minimum_detectable_difference(800) < minimum_detectable_difference(200)


def test_effective_sample_size_counts_takes_not_frames():
    """Eighty frames from two sittings are eight drawings, not eighty samples."""
    records = make_records(per_class=10)

    report = summarise(records)

    assert report.frames == 80
    assert report.takes == 8
    assert report.frames_per_take == 10.0


def test_take_ids_ignores_frame_index():
    """Two frames of the same pose in the same session are one take."""
    records = make_records(per_class=5)

    assert take_ids(records) == {(session, pose) for session in ("s1", "s2") for pose in POSES}


def test_baseline_is_the_largest_class_share():
    """A balanced four-class set has a chance baseline of 0.25, and it is quoted."""
    assert largest_class_baseline(make_records()) == pytest.approx(0.25)


def test_audit_passes_a_balanced_two_session_split():
    """The planned split, on synthetic records, has no support problem."""
    result = audit_split(split(make_records()))

    assert result.ok, result.problems
    # 50 frames per take: 10 go to validation, 10 are the gap, 30 train.
    assert result.sets["train"].frames == 120
    assert result.sets["validation"].frames == 40
    assert result.sets["test"].frames == 100
    assert result.baseline == pytest.approx(0.25)
    assert 0.0 < result.min_difference < 0.5


def test_audit_flags_a_class_missing_from_the_test_set():
    """A class absent from test cannot be scored, whatever the total says."""
    records = [r for r in make_records() if not (r.session == "s2" and r.pose == POSES[-1])]

    result = audit_split(split(records))

    assert not result.ok
    assert any(f"test has no takes for {POSES[-1]}" in problem for problem in result.problems)


def test_audit_flags_an_empty_set():
    """An empty test set is a hard failure, not a zero score."""
    records = make_records(per_class=12)
    result = split(records)

    from dataclasses import replace

    broken = replace(result, test=())

    audited = audit_split(broken)

    assert not audited.ok
    assert any("test is empty" in problem for problem in audited.problems)


def test_format_reports_takes_alongside_frames():
    """The rendered audit must show the redundancy, not hide it behind frame counts."""
    text = format_audit(audit_split(split(make_records())))

    assert "takes" in text
    assert "frames/take" in text
    assert "always-the-largest-class baseline" in text
    assert "smallest distinguishable gap" in text


def test_the_interval_is_centred_on_the_baseline_not_on_one_half():
    """Four-class chance is about 0.25. An interval around 0.5 is not chance."""
    result = audit_split(split(make_records()))
    assert result.interval is not None
    low, high = result.interval

    assert low < result.baseline < high
    assert high < 0.5, "an interval that reaches 0.5 is centred on the wrong value"


def test_smoke_mode_runs_with_the_default_split():
    """The documented smoke command must not trip over the group split."""
    from totbb.data.audit import main

    assert main(["--smoke"]) == 0
