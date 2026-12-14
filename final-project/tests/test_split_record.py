"""Tests for the split record the training command writes beside a run.

`run.json` says what was trained and how well it scored, but a saved model can be
replayed over any manifest. `split.json` names the partition the score came from, so
the replay can refuse a model rather than guess.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="training tests need the train dependency group")

from totbb.data.dataset import POSES, Record, Split, split, split_groups  # noqa: E402
from totbb.inference.demo import HeldOutError, verify_held_out  # noqa: E402
from totbb.data.purge import purge_split  # noqa: E402
from totbb.training.train import main, synthetic_records  # noqa: E402

GROUPS_PER_POSE = 10
FRAMES_PER_GROUP = 4
PURGE_THRESHOLD = 0.9
SPLIT_FIELDS = {"mode", "seed", "purge", "manifest", "manifest_sha256", "frames"}
FRAME_FIELDS = {"train", "validation", "test"}


def _read_split(out: Path) -> dict[str, Any]:
    """Read the split record a training command left in `out`."""
    path = out / "split.json"
    assert path.is_file(), f"the run did not write {path}"
    return json.loads(path.read_text())


def _sizes(result: Split) -> dict[str, int]:
    """The three counts the split record keeps, in the record's key order."""
    return {"train": len(result.train), "validation": len(result.validation), "test": len(result.test)}


def _group_records(root: Path) -> list[Record]:
    """Give every frame a group id, ten groups per pose, four frames in a group."""
    records: list[Record] = []
    for record in synthetic_records(per_class=GROUPS_PER_POSE * FRAMES_PER_GROUP, root=root):
        group = POSES.index(record.pose) * GROUPS_PER_POSE + record.frame_index // FRAMES_PER_GROUP
        records.append(replace(record, session=f"g{group:02d}", frame_index=record.frame_index % FRAMES_PER_GROUP))
    return records


def _block(slot: int) -> np.ndarray:
    """Write an 8x8 block in grid slot `slot`; two different slots do not overlap."""
    mask = np.zeros((128, 128), dtype=np.uint8)
    row, column = divmod(slot, 16)
    mask[row * 8 : row * 8 + 8, column * 8 : column * 8 + 8] = 255
    return mask


def _twin_records(records_root: Path) -> list[Record]:
    """Group records where one test frame is a copy of a train frame, so a purge removes it."""
    records_root.mkdir(parents=True, exist_ok=True)
    records: list[Record] = []
    for pose_index, pose in enumerate(POSES):
        for group in range(GROUPS_PER_POSE):
            for frame in range(2):
                slot = pose_index * 2 * GROUPS_PER_POSE + group * 2 + frame
                if pose_index == 0 and group == 5 and frame == 0:
                    # g05 is held out for test; g02 is a training group, so this pair is purged.
                    slot = pose_index * 2 * GROUPS_PER_POSE + 2 * 2 + 0
                path = records_root / f"{pose_index}-{group}-{frame}.png"
                cv2.imwrite(str(path), _block(slot))
                records.append(Record(path, "p", f"g{pose_index * GROUPS_PER_POSE + group:02d}", pose, frame))
    return records


def _write_manifest(path: Path, records: list[Record]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "participant", "session", "pose", "frame_index", "distance_m"])
        for record in records:
            writer.writerow(
                [str(record.path), record.participant, record.session, record.pose, record.frame_index, 0.0]
            )


def _trained_group_run(tmp_path: Path) -> tuple[Path, Path]:
    """Train one epoch on a group manifest, the way a recording is turned into a run.

    These are the real commands, not a hand-written record: `main` writes `split.json`
    and `run.json` beside the model, and the replay reads them back.
    """
    records = _group_records(tmp_path / "masks")
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, records)
    out = tmp_path / "run"
    code = main(
        [
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--split",
            "group",
            "--stage1-epochs",
            "1",
            "--stage2-epochs",
            "1",
            "--device",
            "cpu",
            "--no-pretrained",
            "--prefetch",
            "0",
        ]
    )
    assert code == 0
    return out, manifest


def test_the_replay_check_accepts_the_run_the_training_command_wrote(tmp_path):
    """The writer and the reader agree: the record a real run leaves is accepted by the replay.

    A drift in the hash or in a frame count shows up here and nowhere else, because
    every other test has one side of the pair written by hand.
    """
    out, manifest = _trained_group_run(tmp_path)

    _, frames = verify_held_out(out, manifest)

    assert len(frames) == _read_split(out)["frames"]["test"]


def test_the_replay_check_refuses_a_manifest_altered_after_training(tmp_path):
    """One appended newline changes the manifest bytes, so the record no longer describes them."""
    out, manifest = _trained_group_run(tmp_path)
    altered = tmp_path / "altered.csv"
    altered.write_bytes(manifest.read_bytes() + b"\n")

    with pytest.raises(HeldOutError, match="manifest_sha256"):
        verify_held_out(out, altered)


def test_a_smoke_run_records_the_session_split_it_trained_on(tmp_path):
    """Smoke mode trains the session split, so the record must say so and name no manifest."""
    out = tmp_path / "run"

    assert main(["--smoke", "--out", str(out)]) == 0

    record = _read_split(out)
    assert set(record) == SPLIT_FIELDS
    assert record["mode"] == "session"
    assert record["seed"] == 0
    assert record["purge"] is None
    assert record["manifest"] is None
    assert record["manifest_sha256"] is None
    assert set(record["frames"]) == FRAME_FIELDS
    assert record["frames"] == _sizes(split(synthetic_records(per_class=30, root=tmp_path / "masks")))


def test_a_group_run_records_the_manifest_and_the_frame_counts(tmp_path):
    """A group-split run names the manifest it read, hashed, and the split it trained on."""
    records = _group_records(tmp_path / "masks")
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, records)
    out = tmp_path / "run"

    code = main(
        [
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--split",
            "group",
            "--stage1-epochs",
            "1",
            "--stage2-epochs",
            "1",
            "--unfreeze-blocks",
            "1",
            "--no-pretrained",
        ]
    )

    assert code == 0
    record = _read_split(out)
    assert record["mode"] == "group"
    assert record["purge"] is None
    assert record["manifest"] == str(manifest)
    assert record["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert record["frames"] == _sizes(split_groups(records))


def test_a_purged_run_records_the_threshold_and_the_drop_side(tmp_path):
    """A purge changes the frames a score came from, so both settings are kept."""
    records = _twin_records(tmp_path / "masks")
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, records)
    out = tmp_path / "run"

    code = main(
        [
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--split",
            "group",
            "--purge",
            str(PURGE_THRESHOLD),
            "--stage1-epochs",
            "1",
            "--stage2-epochs",
            "1",
            "--unfreeze-blocks",
            "1",
            "--no-pretrained",
        ]
    )

    assert code == 0
    record = _read_split(out)
    assert record["purge"] == {"threshold": PURGE_THRESHOLD, "drop": "heldout"}
    purged, report = purge_split(split_groups(records), threshold=PURGE_THRESHOLD, drop="heldout")
    assert report.removed_per_class["test"] == {"standing": 1, "sitting": 0, "bending": 0, "lying": 0}
    assert record["frames"] == _sizes(purged)
