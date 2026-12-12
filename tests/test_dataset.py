"""Tests for manifest reading and the deterministic split.

The split decides what the reported accuracy means, so these tests pin the
properties that matter: the proportions, disjointness, determinism, and that a
malformed manifest fails loudly instead of becoming a silently absent class.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from totbb.dataset import POSES, Record, read_manifest, split

HEADER = [
    "participant",
    "distance_m",
    "pose",
    "frame_index",
    "path",
    "captured_at",
    "frame_width",
    "frame_height",
    "canonical_size",
]


def write_manifest(tmp_path, distances=(3.0, 4.5), frames=100, poses=POSES):
    """Write a synthetic manifest and return its path."""
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for distance in distances:
            for pose in poses:
                for index in range(frames):
                    writer.writerow(
                        [
                            "p1",
                            distance,
                            pose,
                            index,
                            f"captures/p1/d{distance}/{pose}/{index:04d}.png",
                            "2026-12-12T00:00:00",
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
    assert first.pose == "idle"
    assert first.distance_m == 3.0
    assert first.frame_index == 0
    assert first.label == 0


def test_label_matches_pose_order():
    """The class index is the pose's position in POSES, so columns stay stable."""
    labels = {pose: Record(Path("x"), "p", 3.0, pose, 0).label for pose in POSES}

    assert labels == {pose: index for index, pose in enumerate(POSES)}


def test_read_manifest_rejects_unknown_pose(tmp_path):
    """A misspelt pose must not become an absent class downstream."""
    path = write_manifest(tmp_path, frames=1, poses=("idle", "arms_up", "crouch"))
    text = path.read_text().replace("arms_up", "arms-up")
    path.write_text(text)

    with pytest.raises(ValueError, match="unknown pose"):
        read_manifest(path)


def test_read_manifest_rejects_missing_column(tmp_path):
    """A manifest without a required column cannot be split meaningfully."""
    path = tmp_path / "manifest.csv"
    path.write_text("participant,distance_m,pose\np1,3.0,idle\n")

    with pytest.raises(ValueError, match="missing columns"):
        read_manifest(path)


def test_read_manifest_missing_file(tmp_path):
    """A wrong path is an error, not an empty dataset."""
    with pytest.raises(FileNotFoundError):
        read_manifest(tmp_path / "nope.csv")


def test_split_proportions_for_the_planned_dataset(tmp_path):
    """800 records must yield 320 / 80 / 200 / 200, as the proposal states."""
    records = read_manifest(write_manifest(tmp_path))

    result = split(records)

    assert result.summary() == {"train": 320, "validation": 80, "adaptation_pool": 200, "test": 200}


def test_split_sets_are_disjoint():
    """No frame may appear in two sets; a leak inflates the test score."""
    records = [
        Record(Path(f"{p}-{d}-{i}.png"), "p1", d, p, i)
        for d in (3.0, 4.5)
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

    assert sum(len(s) for s in sets.values()) == len(records)
    for name, paths in sets.items():
        others = [p for other, s in sets.items() if other != name for p in s]
        assert not (paths & set(others)), f"{name} overlaps another set"


def test_split_is_deterministic():
    """Two runs with the same seed must produce identical sets."""
    records = [
        Record(Path(f"{p}-{i}.png"), "p1", 3.0, p, i) for p in POSES for i in range(50)
    ]
    records += [
        Record(Path(f"far-{p}-{i}.png"), "p1", 4.5, p, i) for p in POSES for i in range(50)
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


def test_split_rejects_equal_distances():
    """Training and testing on the same distance would leak every test frame."""
    records = [Record(Path("a.png"), "p1", 3.0, "idle", 0)]

    with pytest.raises(ValueError, match="must differ"):
        split(records, train_distance=3.0, test_distance=3.0)


def test_split_rejects_missing_distance():
    """A missing test distance must fail here, not at evaluation time."""
    records = [Record(Path("a.png"), "p1", 3.0, "idle", 0)]

    with pytest.raises(ValueError, match="no records at the test distance"):
        split(records)


def test_split_rejects_bad_fraction():
    """A fraction of 0 or 1 would produce an empty set."""
    records = [
        Record(Path(f"{d}-{p}-{i}.png"), "p1", d, p, i)
        for d in (3.0, 4.5)
        for p in POSES
        for i in range(10)
    ]

    with pytest.raises(ValueError, match="validation_fraction"):
        split(records, validation_fraction=0.0)
