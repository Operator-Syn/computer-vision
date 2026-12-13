"""Tests for manifest reading and the session split.

The split decides what the reported accuracy means, so these tests pin the
properties that matter: it holds out a whole sitting, the proportions are right,
the sets are disjoint, and it refuses to pretend a single session is a
held-out axis.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from totbb.dataset import GAP_FRAMES, POSES, Record, read_manifest, sessions_in, split

HEADER = [
    "participant",
    "session",
    "distance_m",
    "pose",
    "frame_index",
    "path",
    "captured_at",
    "frame_width",
    "frame_height",
    "canonical_size",
]


def write_manifest(tmp_path, sessions=("20261212-0900", "20261213-1900"), frames=100, poses=POSES):
    """Write a synthetic manifest and return its path."""
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for session in sessions:
            for pose in poses:
                for index in range(frames):
                    writer.writerow(
                        [
                            "p1",
                            session,
                            0.0,
                            pose,
                            index,
                            f"captures/p1/{pose}/{index:04d}.png",
                            session,
                            1280,
                            720,
                            128,
                        ]
                    )
    return path


def test_read_manifest_parses_rows(tmp_path):
    """Every count in the file comes back as a typed record."""
    records = read_manifest(write_manifest(tmp_path, frames=5))

    assert len(records) == len(POSES) * 2 * 5
    first = records[0]
    assert first.participant == "p1"
    assert first.pose == POSES[0]
    assert first.session == "20261212-0900"
    assert first.frame_index == 0
    assert first.label == 0


def test_label_matches_pose_order():
    """The class index is the pose's position in POSES, so columns stay stable."""
    labels = {pose: Record(Path("x"), "p", "s", pose, 0).label for pose in POSES}

    assert labels == {pose: index for index, pose in enumerate(POSES)}


def test_read_manifest_tolerates_a_manifest_without_session(tmp_path):
    """An older manifest loads, but its records carry no session."""
    path = tmp_path / "old.csv"
    path.write_text(f"participant,distance_m,pose,frame_index,path\np1,3.0,{POSES[0]},0,a.png\n")

    records = read_manifest(path)

    assert len(records) == 1
    assert records[0].session == ""
    assert sessions_in(records) == []


def test_read_manifest_rejects_unknown_pose(tmp_path):
    """A misspelt pose must not become an absent class downstream."""
    path = write_manifest(tmp_path, frames=1, poses=("idle", "arms_up", "crouch"))
    path.write_text(path.read_text().replace("arms_up", "arms-up"))

    with pytest.raises(ValueError, match="unknown pose"):
        read_manifest(path)


def test_read_manifest_rejects_missing_column(tmp_path):
    """A manifest without a required column cannot be split meaningfully."""
    path = tmp_path / "manifest.csv"
    path.write_text("participant,session,pose\np1,s,idle\n")

    with pytest.raises(ValueError, match="missing columns"):
        read_manifest(path)


def test_read_manifest_missing_file(tmp_path):
    """A wrong path is an error, not an empty dataset."""
    with pytest.raises(FileNotFoundError):
        read_manifest(tmp_path / "nope.csv")


def test_sessions_are_listed_oldest_first(tmp_path):
    """Session ids sort chronologically, which is what picking the newest relies on."""
    records = read_manifest(write_manifest(tmp_path, sessions=("20261213-1900", "20261212-0900")))

    assert sessions_in(records) == ["20261212-0900", "20261213-1900"]


def test_split_holds_out_a_whole_session(tmp_path):
    """No test record may come from a training session; that is the whole point."""
    records = read_manifest(write_manifest(tmp_path))

    result = split(records)

    assert {r.session for r in result.train} == {"20261212-0900"}
    assert {r.session for r in result.validation} == {"20261212-0900"}
    assert {r.session for r in result.test} == {"20261213-1900"}
    assert {r.session for r in result.adaptation_pool} == {"20261213-1900"}


def test_split_proportions(tmp_path):
    """800 records across two sittings yield 280 / 80 / 160 / 200, 80 discarded as gaps."""
    records = read_manifest(write_manifest(tmp_path))

    result = split(records)

    assert result.summary() == {"train": 280, "validation": 80, "adaptation_pool": 160, "test": 200}


def test_split_requires_two_sessions(tmp_path):
    """One sitting is not a held-out axis, and the error says so."""
    records = read_manifest(write_manifest(tmp_path, sessions=("20261212-0900",)))

    with pytest.raises(ValueError, match="at least two recording sessions"):
        split(records)


def test_split_honours_an_explicit_test_session(tmp_path):
    """An earlier sitting can be held out instead of the newest."""
    records = read_manifest(write_manifest(tmp_path))

    result = split(records, test_session="20261212-0900")

    assert {r.session for r in result.test} == {"20261212-0900"}
    assert {r.session for r in result.train} == {"20261213-1900"}


def test_split_rejects_unknown_test_session(tmp_path):
    """A misspelt session id is an error, not a silent default."""
    records = read_manifest(write_manifest(tmp_path))

    with pytest.raises(ValueError, match="not present in the manifest"):
        split(records, test_session="20260101-0000")


def test_split_sets_are_disjoint():
    """No frame may appear in two sets; a leak inflates the test score."""
    records = [
        Record(Path(f"{s}-{p}-{i}.png"), "p1", s, p, i)
        for s in ("s1", "s2")
        for p in POSES
        for i in range(100)
    ]

    result = split(records)
    sets = {
        "train": {r.path for r in result.train},
        "validation": {r.path for r in result.validation},
        "pool": {r.path for r in result.adaptation_pool},
        "test": {r.path for r in result.test},
    }

    # Eight takes of ten discarded frames each sit between the blocks.
    assert sum(len(s) for s in sets.values()) == len(records) - 8 * GAP_FRAMES
    for name, paths in sets.items():
        others = [p for other, s in sets.items() if other != name for p in s]
        assert not (paths & set(others)), f"{name} overlaps another set"


def test_split_is_deterministic():
    """Two runs with the same seed must produce identical sets."""
    records = [
        Record(Path(f"{s}-{p}-{i}.png"), "p1", s, p, i)
        for s in ("s1", "s2")
        for p in POSES
        for i in range(50)
    ]

    first = split(records, seed=7)
    second = split(records, seed=7)

    assert [r.path for r in first.train] == [r.path for r in second.train]
    assert [r.path for r in first.validation] == [r.path for r in second.validation]


def test_split_keeps_every_class_in_validation(tmp_path):
    """Validation must cover all four classes or macro-F1 is computed on a subset."""
    records = read_manifest(write_manifest(tmp_path))

    poses = {r.pose for r in split(records).validation}

    assert poses == set(POSES)


def test_split_rejects_bad_fraction(tmp_path):
    """A fraction of 0 or 1 would produce an empty set."""
    records = read_manifest(write_manifest(tmp_path, frames=10))

    with pytest.raises(ValueError, match="validation_fraction"):
        split(records, validation_fraction=0.0)


def _min_gap(left, right) -> int:
    """Smallest frame-index distance between records of the same take."""
    gaps = []
    for record in left:
        siblings = [r for r in right if r.session == record.session and r.pose == record.pose]
        if siblings:
            gaps.append(min(abs(r.frame_index - record.frame_index) for r in siblings))
    return min(gaps) if gaps else 10**9


def test_validation_is_never_adjacent_to_training(tmp_path):
    """A validation frame one tick from a training frame scores memorisation.

    This is the regression that matters: striding the ordered list put a held-out
    frame 67 ms away from a training frame of the same held pose.
    """
    result = split(read_manifest(write_manifest(tmp_path)))

    assert _min_gap(result.validation, result.train) >= GAP_FRAMES


def test_test_half_is_never_adjacent_to_the_pool(tmp_path):
    """The pool frames must not neighbour the frames the adaptation curve scores."""
    result = split(read_manifest(write_manifest(tmp_path)))

    assert _min_gap(result.adaptation_pool, result.test) >= GAP_FRAMES


def test_gap_is_respected_per_take(tmp_path):
    """Every take loses exactly the gap, not the session as a whole."""
    records = read_manifest(write_manifest(tmp_path, frames=40))
    result = split(records)

    per_take_train = len(result.train) // len(POSES)
    assert per_take_train == 40 - round(40 * 0.2) - GAP_FRAMES
