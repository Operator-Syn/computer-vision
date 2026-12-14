"""Tests for the nearest-neighbour classifier over the four descriptors.

The tiny dataset here draws one distinctive outline per pose, with a second copy
moved by a pixel to stand in for a held-out frame. The synthetic records of
`totbb.training.train` are used for the cross-validation and command-line checks.
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from totbb.baselines import classical
from totbb.training.crossval import cross_validate
from totbb.data.dataset import POSES, Record, read_manifest, split_groups
from totbb.baselines.descriptors import DESCRIPTOR_NAMES
from totbb.training.train import synthetic_records


def shape(pose: str, offset: int = 0) -> np.ndarray:
    """Return a 128x128 outline that is distinctive for `pose`, moved by `offset`."""
    mask = np.zeros((128, 128), np.uint8)
    left = 58 + offset
    if pose == "standing":
        cv2.rectangle(mask, (left, 20), (left + 12, 108), 255, -1)
    elif pose == "sitting":
        cv2.rectangle(mask, (left, 20), (left + 12, 108), 255, -1)
        cv2.rectangle(mask, (10 + offset, 44), (118 + offset, 56), 255, -1)
    elif pose == "bending":
        cv2.rectangle(mask, (left, 20), (left + 12, 100), 255, -1)
        cv2.rectangle(mask, (30 + offset, 8), (98 + offset, 20), 255, -1)
    else:
        cv2.rectangle(mask, (34 + offset, 60), (94 + offset, 108), 255, -1)
    return mask


def write_records(root: Path) -> tuple[list[Record], list[Record]]:
    """Write one training and one test frame per pose, in separate groups."""
    train: list[Record] = []
    test: list[Record] = []
    for pose in POSES:
        for split, offset, bucket in (("train", 0, train), ("test", 1, test)):
            path = root / f"{pose}-{split}.png"
            cv2.imwrite(str(path), shape(pose, offset))
            bucket.append(Record(path=path, participant="test", session=f"{pose}-{split}", pose=pose, frame_index=0))
    return train, test


@pytest.mark.parametrize("descriptor", DESCRIPTOR_NAMES)
def test_one_nearest_neighbour_picks_the_right_class(tmp_path, descriptor):
    train, test = write_records(tmp_path)
    record = classical.fit(train, (), test, tmp_path / "run", seed=0, descriptor=descriptor)

    result = record["test"]
    matrix = result["confusion_matrix"]
    assert result["classes"] == list(POSES)
    assert len(matrix) == len(POSES) and all(len(row) == len(POSES) for row in matrix)
    assert sum(sum(row) for row in matrix) == len(test)
    assert sum(matrix[index][index] for index in range(len(POSES))) == len(test)
    assert result["accuracy"] == pytest.approx(1.0)
    assert 0.0 <= result["macro_f1"] <= 1.0
    assert record["selection"]["descriptor"] == descriptor
    assert record["recipe"]["descriptor"] == descriptor
    assert record["history"] == []


def test_a_test_frame_takes_the_pose_of_its_nearest_training_frame(tmp_path):
    train, test = write_records(tmp_path)
    # A test frame drawn as a standing figure must be called standing even though
    # the other classes are present in training.
    standing = next(record for record in test if record.pose == "standing")
    record = classical.fit(train, (), (standing,), tmp_path / "run", seed=0, descriptor="hu")
    predicted = int(np.argmax(record["test"]["confusion_matrix"][POSES.index("standing")]))
    assert POSES[predicted] == "standing"


def grouped_synthetic(per_class: int = 20) -> list[Record]:
    """Synthetic frames, two consecutive frames per near-duplicate group."""
    records = synthetic_records(per_class=per_class)
    return [replace(record, session=f"{record.pose}-{record.frame_index // 2}") for record in records]


def test_cross_validation_runs_end_to_end_and_writes_a_cv_record(tmp_path):
    records = grouped_synthetic()
    out = tmp_path / "runs" / "descriptors" / "cv-raw_iou"
    result = cross_validate(records, classical.fit, k=3, seeds=(0,), out_dir=out, descriptor="raw_iou")
    stored = json.loads((out / "cv.json").read_text())
    assert stored["k"] == 3
    assert stored["seeds"] == [0]
    assert stored["recipe"] == {"descriptor": "raw_iou"}
    assert stored["effective_recipe"]["descriptor"] == "raw_iou"
    assert len(stored["runs"]) == 3
    assert result.frames_tested == len(records)


def write_manifest(records: list[Record], path: Path) -> None:
    """Write the columns `read_manifest` needs, plus the group id."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["participant", "session", "distance_m", "pose", "frame_index", "path"],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "participant": record.participant,
                    "session": record.session,
                    "distance_m": record.distance_m,
                    "pose": record.pose,
                    "frame_index": record.frame_index,
                    "path": str(record.path),
                }
            )


def test_the_cross_validation_command_writes_under_runs_descriptors(tmp_path, capsys, monkeypatch):
    records = grouped_synthetic(per_class=20)
    manifest = tmp_path / "manifest.csv"
    write_manifest(records, manifest)
    monkeypatch.chdir(tmp_path)
    status = classical.main(["--manifest", str(manifest), "--descriptor", "raw_iou", "--k", "3", "--purge", "0"])
    printed = capsys.readouterr().out
    assert status == 0
    assert "accuracy" in printed
    stored = json.loads((tmp_path / "runs" / "descriptors" / "cv-raw_iou" / "cv.json").read_text())
    assert stored["k"] == 3
    assert stored["recipe"] == {"descriptor": "raw_iou", "points": 32, "band": 1, "scale": 40.0}
    assert stored["effective_recipe"]["descriptor"] == "raw_iou"


@pytest.mark.parametrize("half", ["validation", "test"])
def test_the_single_split_command_scores_the_half_it_was_asked_for(tmp_path, capsys, half):
    """`--on validation` is how every setting was chosen, so it must never score the test half.

    The printed header names the number of frames scored. The two halves differ in size here, so a
    command that scored the wrong half would print the other half's count.
    """
    records = grouped_synthetic(per_class=20)
    manifest = tmp_path / "manifest.csv"
    write_manifest(records, manifest)
    split = split_groups(read_manifest(manifest))
    assert len(split.validation) != len(split.test), (
        "the halves must differ in size or this test cannot tell them apart"
    )
    expected = split.validation if half == "validation" else split.test

    status = classical.main(["--manifest", str(manifest), "--descriptor", "raw_iou", "--single-split", "--on", half])

    printed = capsys.readouterr().out
    assert status == 0
    assert f"on {half}: {len(expected)} frames" in printed
    assert "accuracy" in printed
    assert "macro-F1" in printed
    assert "confusion matrix" in printed


def test_a_purge_is_applied_to_cross_validation_and_refused_when_it_would_empty_a_class(tmp_path, capsys):
    """With purging on, this synthetic set (near-identical frames) must be refused, not silently run unpurged.

    Purging at 0.85 removes the near-twins the synthetic frames are made of and would leave a class
    empty, which the purge refuses. If the purge were never wired in, the run would succeed.
    """
    records = grouped_synthetic(per_class=20)
    manifest = tmp_path / "manifest.csv"
    write_manifest(records, manifest)

    with pytest.raises(SystemExit) as stopped:
        classical.main(
            [
                "--manifest",
                str(manifest),
                "--descriptor",
                "raw_iou",
                "--k",
                "3",
                "--purge",
                "0.85",
                "--out",
                str(tmp_path / "runs" / "descriptors"),
            ]
        )

    assert stopped.value.code != 0
    assert "no frames" in capsys.readouterr().err
