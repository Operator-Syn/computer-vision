"""Tests for the replay viewer and the held-out check in front of it.

The demo's value is that it refuses a model whose frames it cannot vouch for, so
the tests build one honest save and one saved on a different partition, and pin
the difference: the honest one plays, the other exits non-zero and writes nothing.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="demo tests need the train dependency group")

import totbb.inference.demo as demo_module  # noqa: E402
from totbb.data.dataset import POSES, Record, split_groups  # noqa: E402
from totbb.inference.demo import (  # noqa: E402
    CORRECT_COLOR,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    WRONG_COLOR,
    HeldOutError,
    draw_frame,
    main,
    order_frames,
    rebuild_test_frames,
    verify_held_out,
)
from totbb.inference.predict import Prediction, load_model, predict  # noqa: E402
from totbb.training.train import fine_tune, synthetic_records  # noqa: E402

GROUPS_PER_POSE = 10
FRAMES_PER_GROUP = 4


@dataclass(frozen=True)
class DemoSet:
    """The manifest, the two saved runs and the split under the tests."""

    manifest: Path
    honest_run: Path
    other_split_run: Path
    records: tuple[Record, ...]
    test_frames: tuple[Record, ...]


def _group_records(root: Path) -> list[Record]:
    """Give every frame a group id, ten groups per pose, four frames in a group."""
    records: list[Record] = []
    for record in synthetic_records(per_class=GROUPS_PER_POSE * FRAMES_PER_GROUP, root=root):
        pose_index = POSES.index(record.pose)
        group = pose_index * GROUPS_PER_POSE + record.frame_index // FRAMES_PER_GROUP
        records.append(replace(record, session=f"g{group:02d}", frame_index=record.frame_index % FRAMES_PER_GROUP))
    return records


def _write_manifest(path: Path, records: list[Record]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "participant", "session", "pose", "frame_index", "distance_m"])
        for record in records:
            writer.writerow(
                [str(record.path), record.participant, record.session, record.pose, record.frame_index, 0.0]
            )


@pytest.fixture(scope="module")
def demo_set(tmp_path_factory: pytest.TempPathFactory) -> DemoSet:
    """One saved run scored on its own group split, and one scored on another partition."""
    torch.set_num_threads(2)
    root = tmp_path_factory.mktemp("demo-masks")
    records = _group_records(root)
    manifest = root / "manifest.csv"
    _write_manifest(manifest, records)
    result = split_groups(records)

    honest = root / "honest"
    fine_tune(
        result.train,
        result.validation,
        result.test,
        honest,
        seed=0,
        unfreeze_blocks=1,
        stage1_epochs=1,
        stage2_epochs=1,
        device="cpu",
        pretrained=False,
    )

    # Deliberately trained and scored on a different partition: its own test set is
    # eight frames drawn from the honest run's training frames, so replay must not
    # accept its record as a description of the split rebuilt from this manifest.
    other_split = root / "other-split"
    fine_tune(
        result.test,
        result.validation,
        result.train[:8],
        other_split,
        seed=0,
        unfreeze_blocks=1,
        stage1_epochs=1,
        stage2_epochs=1,
        device="cpu",
        pretrained=False,
    )

    return DemoSet(
        manifest=manifest,
        honest_run=honest,
        other_split_run=other_split,
        records=tuple(records),
        test_frames=result.test,
    )


def _mask() -> np.ndarray:
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[20:108, 58:70] = 255
    return mask


def _has_colour(frame: np.ndarray, colour: tuple[int, int, int]) -> bool:
    return bool(np.all(frame == np.array(colour, dtype=np.uint8), axis=2).any())


def test_rebuild_finds_exactly_the_frames_the_record_scored(demo_set):
    """The reconstructed test set is the one the saved confusion matrix counted."""
    rebuilt = rebuild_test_frames(demo_set.manifest)
    record = json.loads((demo_set.honest_run / "run.json").read_text())
    scored = sum(sum(row) for row in record["test"]["confusion_matrix"])

    assert len(rebuilt) == scored
    assert [frame.path for frame in rebuilt] == [frame.path for frame in demo_set.test_frames]


def test_a_matching_model_replays_and_writes_a_readable_video(demo_set, tmp_path):
    """A short silent run writes one frame per held-out frame, at the stated size."""
    video = tmp_path / "replay.mp4"

    code = main(
        [
            "replay",
            "--run-dir",
            str(demo_set.honest_run),
            "--manifest",
            str(demo_set.manifest),
            "--count",
            "6",
            "--fps",
            "5",
            "--no-window",
            "--record",
            str(video),
        ]
    )

    assert code == 0
    assert video.is_file()
    capture = cv2.VideoCapture(str(video))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 6
    assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == FRAME_WIDTH
    assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == FRAME_HEIGHT
    ok, frame = capture.read()
    capture.release()
    assert ok
    assert frame.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)


def test_a_model_scored_on_a_different_split_is_refused_and_shows_nothing(demo_set, tmp_path, capsys):
    """The honesty check exits non-zero before any frame is drawn or recorded."""
    video = tmp_path / "should-not-exist.mp4"

    code = main(
        [
            "replay",
            "--run-dir",
            str(demo_set.other_split_run),
            "--manifest",
            str(demo_set.manifest),
            "--count",
            "4",
            "--no-window",
            "--record",
            str(video),
        ]
    )

    assert code != 0
    assert not video.exists()
    error = capsys.readouterr().err
    assert "do not belong together" in error


def test_a_record_whose_accuracy_disagrees_with_the_rescore_is_refused_even_when_the_counts_match(
    demo_set, tmp_path, capsys
):
    """The second guard: right number of frames, wrong accuracy, so nothing is shown.

    The frame-count guard cannot catch a model scored on a different partition of the same size. Only
    the accuracy comparison can, so it needs a test of its own: copy the honest run and forge just the
    recorded accuracy, leaving the confusion matrix, and so the frame count, untouched.
    """
    forged = tmp_path / "forged"
    shutil.copytree(demo_set.honest_run, forged)
    record = json.loads((forged / "run.json").read_text())
    honest_accuracy = record["test"]["accuracy"]
    record["test"]["accuracy"] = 0.0 if honest_accuracy > 0.5 else 1.0
    (forged / "run.json").write_text(json.dumps(record))
    video = tmp_path / "should-not-exist.mp4"

    code = main(
        [
            "replay",
            "--run-dir",
            str(forged),
            "--manifest",
            str(demo_set.manifest),
            "--count",
            "4",
            "--no-window",
            "--record",
            str(video),
        ]
    )

    assert code != 0
    assert not video.exists()
    error = capsys.readouterr().err
    assert "do not belong together" in error
    assert "re-scoring" in error


def _recorded_split(demo_set: DemoSet) -> dict[str, Any]:
    """The split record the training command writes for the honest run's partition."""
    result = split_groups(list(demo_set.records))
    return {
        "mode": "group",
        "seed": 0,
        "purge": None,
        "manifest": str(demo_set.manifest),
        "manifest_sha256": hashlib.sha256(demo_set.manifest.read_bytes()).hexdigest(),
        "frames": {
            "train": len(result.train),
            "validation": len(result.validation),
            "test": len(result.test),
        },
    }


def _run_with_split(demo_set: DemoSet, tmp_path: Path, split: dict[str, Any] | None) -> Path:
    """Copy the honest run and, when given one, write a fabricated split record beside it."""
    copied = tmp_path / "run"
    shutil.copytree(demo_set.honest_run, copied)
    if split is not None:
        (copied / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    return copied


def test_a_recorded_split_that_matches_the_manifest_is_accepted(demo_set, tmp_path):
    """When every recorded field agrees, the replay uses the rebuilt frames."""
    copied = _run_with_split(demo_set, tmp_path, _recorded_split(demo_set))

    _, frames = verify_held_out(copied, demo_set.manifest)

    assert [frame.path for frame in frames] == [frame.path for frame in demo_set.test_frames]


@pytest.mark.parametrize("field", ["mode", "purge", "manifest_sha256", "frames"])
def test_a_recorded_split_that_disagrees_with_the_manifest_is_refused(demo_set, tmp_path, field):
    """Each recorded field is checked, and the refusal names it with both values."""
    split = _recorded_split(demo_set)
    recorded_hash = split["manifest_sha256"]
    observed_count = len(rebuild_test_frames(demo_set.manifest))

    if field == "mode":
        split["mode"] = "session"
        recorded, observed = "'session'", "'group'"
    elif field == "purge":
        split["purge"] = {"threshold": 0.9, "drop": "heldout"}
        recorded, observed = "0.9", "None"
    elif field == "manifest_sha256":
        split["manifest_sha256"] = "0" * 64
        recorded, observed = "0" * 64, recorded_hash
    else:
        split["frames"]["test"] = observed_count + 1
        recorded, observed = str(observed_count + 1), str(observed_count)

    copied = _run_with_split(demo_set, tmp_path, split)

    with pytest.raises(HeldOutError) as raised:
        verify_held_out(copied, demo_set.manifest)

    message = str(raised.value)
    assert field in message, message
    assert recorded in message, message
    assert observed in message, message


def test_a_wrong_split_record_is_refused_before_the_model_is_loaded(demo_set, tmp_path):
    """The split record decides before any weights are read, so a mismatch needs no model.pt."""
    split = _recorded_split(demo_set)
    split["mode"] = "session"
    copied = _run_with_split(demo_set, tmp_path, split)
    (copied / "model.pt").unlink()

    with pytest.raises(HeldOutError, match="mode"):
        verify_held_out(copied, demo_set.manifest)


def test_a_run_without_a_split_record_is_still_checked_by_count_and_accuracy(demo_set):
    """Runs made before the split record existed keep replaying on the two old guards."""
    assert not (demo_set.honest_run / "split.json").exists()

    _, frames = verify_held_out(demo_set.honest_run, demo_set.manifest)

    assert [frame.path for frame in frames] == [frame.path for frame in demo_set.test_frames]


def _rescored_matrix(demo_set: DemoSet) -> list[list[int]]:
    """The confusion matrix the replay computes, rows the true pose and columns the predicted one."""
    model = load_model(demo_set.honest_run)
    matrix = [[0] * len(POSES) for _ in POSES]
    for frame in demo_set.test_frames:
        predicted = predict(model, demo_module._read_mask(frame.path)).pose
        matrix[POSES.index(frame.pose)][POSES.index(predicted)] += 1
    return matrix


def _forged_run(demo_set: DemoSet, tmp_path: Path, matrix: list[list[int]]) -> Path:
    """Copy the honest run and forge only its recorded confusion matrix."""
    copied = tmp_path / "run"
    shutil.copytree(demo_set.honest_run, copied)
    record = json.loads((copied / "run.json").read_text())
    record["test"]["confusion_matrix"] = matrix
    (copied / "run.json").write_text(json.dumps(record))
    return copied


def test_a_recorded_matrix_that_differs_from_the_rescore_is_refused(demo_set, tmp_path):
    """A swap of two off-diagonal cells keeps the trace, the accuracy and the count, but not the matrix."""
    rescored = _rescored_matrix(demo_set)
    swapped: list[list[int]] | None = None
    for row in range(len(POSES)):
        columns = [column for column in range(len(POSES)) if column != row]
        for first, second in ((a, b) for index, a in enumerate(columns) for b in columns[index + 1 :]):
            if abs(rescored[row][first] - rescored[row][second]) >= 3:
                candidate = [list(values) for values in rescored]
                candidate[row][first], candidate[row][second] = candidate[row][second], candidate[row][first]
                swapped = candidate
                break
        if swapped is not None:
            break
    assert swapped is not None, "the fixture's matrix offers no off-diagonal pair three counts apart"
    assert sum(swapped[i][i] for i in range(len(POSES))) == sum(rescored[i][i] for i in range(len(POSES)))

    with pytest.raises(HeldOutError) as raised:
        verify_held_out(_forged_run(demo_set, tmp_path, swapped), demo_set.manifest)

    message = str(raised.value)
    assert "confusion matrix" in message
    assert str(rescored) in message
    assert str(swapped) in message


def test_a_recorded_matrix_within_tolerance_is_accepted(demo_set, tmp_path):
    """Moving one count between two off-diagonal cells costs two cells, inside the four allowed."""
    rescored = _rescored_matrix(demo_set)
    perturbed = [list(values) for values in rescored]
    moved = False
    for row in range(len(POSES)):
        columns = [column for column in range(len(POSES)) if column != row]
        donors = [column for column in columns if perturbed[row][column] > 0]
        if donors:
            donor = donors[0]
            receiver = next(column for column in columns if column != donor)
            perturbed[row][donor] -= 1
            perturbed[row][receiver] += 1
            moved = True
            break
    assert moved, "the fixture's matrix holds no off-diagonal count to move"

    _, frames = verify_held_out(_forged_run(demo_set, tmp_path, perturbed), demo_set.manifest)

    assert [frame.path for frame in frames] == [frame.path for frame in demo_set.test_frames]


def test_every_pose_appears_in_the_first_four_frames(demo_set):
    """A short demo must show the four classes before it runs out of time."""
    ordered = order_frames(list(demo_set.test_frames))

    assert len(ordered) == len(demo_set.test_frames)
    assert {record.pose for record in ordered[:4]} == set(POSES)
    assert order_frames(list(demo_set.test_frames)) == ordered


def test_draw_frame_marks_right_green_and_wrong_red():
    """The frame carries the silhouette and a solid mark in the expected colour."""
    mask = _mask()
    right = Prediction("standing", 0.9, (0.9, 0.05, 0.03, 0.02))
    wrong = Prediction("lying", 0.7, (0.1, 0.1, 0.1, 0.7))

    good = draw_frame(mask, "standing", right, True, 0.75, right)
    bad = draw_frame(mask, "standing", wrong, False, 0.25, wrong)

    assert good.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert bad.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert _has_colour(good, CORRECT_COLOR)
    assert _has_colour(bad, WRONG_COLOR)
    assert not _has_colour(good, WRONG_COLOR)
    assert not _has_colour(bad, CORRECT_COLOR)
    drawn = good[90:474, 20:404].max(axis=2)
    assert np.count_nonzero(drawn == 255) > 1000, "the silhouette is not drawn large"


def test_the_drawn_accuracy_is_visible(demo_set):
    """Two running accuracies must produce different images, or the number is not drawn."""
    low = draw_frame(_mask(), "standing", Prediction("standing", 0.9, (0.9, 0.05, 0.03, 0.02)), True, 0.25)
    high = draw_frame(_mask(), "standing", Prediction("standing", 0.9, (0.9, 0.05, 0.03, 0.02)), True, 0.75)

    assert not np.array_equal(low, high)


def _caption_band() -> tuple[slice, slice]:
    """The rows and columns the module's caption is allowed to touch."""
    (width, height), gap = cv2.getTextSize(
        demo_module.SMOOTHED_CAPTION,
        cv2.FONT_HERSHEY_SIMPLEX,
        demo_module.CAPTION_SCALE,
        demo_module.CAPTION_THICKNESS,
    )
    rows = slice(demo_module.CAPTION_BASELINE - height - 2, demo_module.CAPTION_BASELINE + gap + 2)
    return rows, slice(demo_module.TEXT_LEFT - 2, demo_module.TEXT_LEFT + width + 2)


def test_the_caption_drops_the_smoothing_clause_when_smoothing_is_off():
    """With no smoothing drawn, the caption must not describe smoothing as done."""
    mask = _mask()
    raw = Prediction("standing", 0.9, (0.9, 0.05, 0.03, 0.02))
    smoothed = Prediction("lying", 0.4, (0.1, 0.1, 0.4, 0.4))

    with_smoothing = draw_frame(mask, "standing", raw, True, 1.0, smoothed)
    without = draw_frame(mask, "standing", raw, True, 1.0, None)

    rows, columns = _caption_band()
    assert not np.array_equal(with_smoothing[rows, columns], without[rows, columns])

    expected = without.copy()
    expected[rows, columns] = demo_module.BACKDROP
    cv2.putText(
        expected,
        demo_module.RAW_CAPTION,
        (demo_module.TEXT_LEFT, demo_module.CAPTION_BASELINE),
        cv2.FONT_HERSHEY_SIMPLEX,
        demo_module.CAPTION_SCALE,
        demo_module.MUTED_COLOUR,
        demo_module.CAPTION_THICKNESS,
    )
    assert np.array_equal(without, expected)


def _record_replay(demo_set: DemoSet, video: Path, *extra: str) -> int:
    return main(
        [
            "replay",
            "--run-dir",
            str(demo_set.honest_run),
            "--manifest",
            str(demo_set.manifest),
            "--count",
            "6",
            "--fps",
            "5",
            "--no-window",
            "--record",
            str(video),
            *extra,
        ]
    )


@pytest.fixture()
def draw_frame_spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
    """Record every `draw_frame` call while still drawing the real frame."""
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    real_draw_frame = demo_module.draw_frame

    def spy(*args: Any, **kwargs: Any) -> np.ndarray:
        calls.append((args, kwargs))
        return real_draw_frame(*args, **kwargs)

    monkeypatch.setattr(demo_module, "draw_frame", spy)
    return calls


def _smoothed_arguments(calls: list[tuple[tuple[Any, ...], dict[str, Any]]]) -> list[Prediction | None]:
    """Read the `smoothed` argument of each call, whichever way it was passed."""
    smoothed: list[Prediction | None] = []
    for args, kwargs in calls:
        value = kwargs["smoothed"] if "smoothed" in kwargs else args[5]
        smoothed.append(value)
    return smoothed


def test_the_replay_draws_no_smoothed_line_by_default(demo_set, tmp_path, draw_frame_spy):
    """The replay cycles poses, so the default must draw the raw prediction only."""
    code = _record_replay(demo_set, tmp_path / "replay.mp4")

    assert code == 0
    assert len(draw_frame_spy) == 6, "the spy did not see every drawn frame"
    assert all(value is None for value in _smoothed_arguments(draw_frame_spy))


def test_smooth_five_draws_a_smoothed_line_after_the_first_frame(demo_set, tmp_path, draw_frame_spy):
    """Opting into a window brings the smoothed label back."""
    code = _record_replay(demo_set, tmp_path / "smoothed.mp4", "--smooth", "5")

    assert code == 0
    assert len(draw_frame_spy) >= 2
    assert all(value is not None for value in _smoothed_arguments(draw_frame_spy)[1:])


def test_smooth_below_one_is_rejected_and_writes_nothing(demo_set, tmp_path, capsys):
    """A window under one frame is not a window; the command must say so and stop."""
    video = tmp_path / "should-not-exist.mp4"

    with pytest.raises(SystemExit) as error:
        _record_replay(demo_set, video, "--smooth", "0")

    assert error.value.code == 2
    assert not video.exists()
    stderr = capsys.readouterr().err
    assert "--smooth" in stderr
    assert "at least 1" in stderr


ACCURACY_LINE = re.compile(r"played (\d+) held-out frames, raw accuracy (\d+)/(\d+) \(([\d.]+)\)")


def test_the_printed_running_accuracy_counts_raw_predictions(demo_set, tmp_path, capsys, monkeypatch):
    """--smooth 5 draws window labels; the printed number must still count the raw ones."""
    model = load_model(demo_set.honest_run)
    frames = order_frames(rebuild_test_frames(demo_set.manifest))
    count = len(frames)
    raws = [predict(model, demo_module._read_mask(record.path)) for record in frames]
    raw_correct = sum(int(raw.pose == record.pose) for raw, record in zip(raws, frames, strict=True))
    assert raw_correct < count, "the raw labels are all correct, so a smoothed count would print the same number"

    # A smoother that labels every frame with the true pose. If the printed count
    # took its label, the accuracy would read N/N; only the raw count can give less.
    truthful = iter(Prediction(record.pose, 0.99, (0.25, 0.25, 0.25, 0.25)) for record in frames)

    def always_right(_self: object, _probabilities: object) -> Prediction:
        return next(truthful)

    monkeypatch.setattr(demo_module.Smoother, "update", always_right)
    code = main(
        [
            "replay",
            "--run-dir",
            str(demo_set.honest_run),
            "--manifest",
            str(demo_set.manifest),
            "--count",
            str(count),
            "--smooth",
            "5",
            "--no-window",
            "--record",
            str(tmp_path / "raw-accuracy.mp4"),
        ]
    )

    assert code == 0
    printed = capsys.readouterr().out
    match = ACCURACY_LINE.search(printed)
    assert match is not None, printed
    assert int(match.group(1)) == count
    assert int(match.group(3)) == count
    assert int(match.group(2)) == raw_correct
