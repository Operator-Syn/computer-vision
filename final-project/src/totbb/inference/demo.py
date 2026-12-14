"""Replay a saved run over its own held-out frames, and refuse when they do not match.

The viewer exists to show one thing honestly: how a saved network labels frames it
was never trained on. A demo over training frames would show a flattering number, so
before the first frame is drawn this module rebuilds the test set from the manifest,
re-scores the network on every one of those frames, and compares the result with the
run record. A model from another partition fails that comparison and nothing is shown.

For a frame it draws the silhouette, the true pose, the raw prediction and its
confidence, a green or red mark, and the running accuracy of the raw predictions.
Smoothing is off by default, because a replay steps through the poses in turn and the
frames a window would average come from different poses. `--smooth K` turns it on for
a live stream, where consecutive frames hold one pose; the smoothed label is then
drawn under the raw one. The accuracy is never computed from the smoothed label,
because smoothing would hide exactly the errors the demo is for.

Run it as `python -m totbb.inference.demo replay --run-dir <dir> --manifest <csv>`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

from ...data.dataset import POSES, Record, read_manifest, split_groups
from .predict import Prediction, Smoother, load_model, predict

FRAME_WIDTH = 960
FRAME_HEIGHT = 540

# Colours are BGR, the order OpenCV writes and reads.
BACKDROP = (18, 18, 18)
TEXT_COLOUR = (235, 235, 235)
MUTED_COLOUR = (170, 170, 170)
CORRECT_COLOR = (0, 200, 0)
WRONG_COLOR = (0, 0, 255)

MASK_LEFT = 20
MASK_TOP = 96
MASK_DISPLAY = 384
TEXT_LEFT = 430

# The caption under the running accuracy says what that number counts, and the
# wording depends on whether a smoothed label is drawn at all.
CAPTION_BASELINE = 300
CAPTION_SCALE = 0.55
CAPTION_THICKNESS = 1
RAW_CAPTION = "raw predictions"
SMOOTHED_CAPTION = "raw predictions, before smoothing"

DEFAULT_COUNT = 24
DEFAULT_FPS = 3.0
DEFAULT_MANIFEST = "captures/manifest.csv"

# Fixed, so two replays of one run show the same frames in the same order.
ORDER_SEED = 0

# A re-score on another device can flip a frame whose logits are nearly tied. Two
# frames on a test set of a few hundred is well inside that noise; a model scored on
# a different partition misses by far more.
TOLERANCE_FRAMES = 2

# One frame that flips between two devices moves two cells of the confusion matrix,
# so the whole matrix gets twice the frame tolerance: two frames in, two frames out.
MATRIX_TOLERANCE_CELLS = 2 * TOLERANCE_FRAMES

WINDOW_NAME = "totbb replay"


class HeldOutError(Exception):
    """The saved model and the frames rebuilt from the manifest do not belong together."""


def _read_record(run_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    """Read `run.json`, naming the file when it is absent."""
    run_path = Path(run_dir) / "run.json"
    if not run_path.is_file():
        raise FileNotFoundError(f"no run record at {run_path}")
    return run_path, json.loads(run_path.read_text())


def rebuild_test_frames(manifest_path: str | Path) -> tuple[Record, ...]:
    """Rebuild the single group split's test frames from a manifest.

    This is the split `totbb.training.train --split group` builds with its defaults and no
    purge: `split_groups(records)`, whose group choice is a fixed stride through the
    sorted group ids and needs no seed.

    Raises:
        HeldOutError: if the manifest cannot support that split. Guessing a different
            partition here would defeat the check, so the demo refuses instead.
    """
    records = read_manifest(manifest_path)
    try:
        return split_groups(records).test
    except ValueError as error:
        raise HeldOutError(f"the group split cannot be rebuilt from {manifest_path}: {error}") from error


def _read_mask(path: Path) -> np.ndarray:
    """Decode one stored mask as uint8 grey."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise HeldOutError(f"cannot read the held-out frame {path}")
    return mask


def _check_split_record(run_dir: Path, manifest_path: str | Path, frames: Sequence[Record]) -> None:
    """Refuse a run whose recorded split is not the one this replay rebuilds.

    The record is written by `totbb.training.train` beside `run.json`. This replay can rebuild
    only the group split of the manifest it was given, so every field that changes
    which frames a score covered must agree. A missing record means an older run, and
    is left to the count and accuracy checks in `verify_held_out`.

    Args:
        run_dir: the run directory, which may hold `split.json`.
        manifest_path: the manifest the replay was given.
        frames: the test frames rebuilt from that manifest.

    Raises:
        HeldOutError: if a recorded field differs from the rebuilt split. The message
            names the field and both values, so the mismatch is actionable.
    """
    split_path = run_dir / "split.json"
    if not split_path.is_file():
        return
    try:
        recorded = json.loads(split_path.read_text())
        mode = recorded["mode"]
        purge = recorded["purge"]
        recorded_hash = recorded["manifest_sha256"]
        recorded_test = recorded["frames"]["test"]
    except (KeyError, TypeError, ValueError) as error:
        raise HeldOutError(f"{split_path} is not a usable split record: {error}") from error

    if mode != "group":
        raise HeldOutError(
            f"the run and the replay rebuild different splits: {split_path} records mode {mode!r}, "
            "but this replay rebuilds mode 'group'"
        )
    if purge is not None:
        raise HeldOutError(
            f"the run and the replay rebuild different splits: {split_path} records purge {purge!r}, "
            "but this replay rebuilds purge None"
        )
    observed_hash = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    if recorded_hash != observed_hash:
        raise HeldOutError(
            f"the run and the replay rebuild different splits: {split_path} records manifest_sha256 "
            f"{recorded_hash}, but {manifest_path} hashes to {observed_hash}"
        )
    if recorded_test != len(frames):
        raise HeldOutError(
            f"the run and the replay rebuild different splits: {split_path} records frames['test'] = "
            f"{recorded_test}, but the group split rebuilt from {manifest_path} holds {len(frames)}"
        )


def verify_held_out(run_dir: str | Path, manifest_path: str | Path) -> tuple[nn.Module, tuple[Record, ...]]:
    """Rebuild the run's test frames and prove the loaded model was scored on them.

    A run made after the split record was added holds `split.json` beside `run.json`:
    it names the split mode, the seed, the purge settings, the manifest and its
    SHA-256, and the frame counts that were trained on. When that file exists, the
    replay requires the group split with no purge, the same manifest bytes and the
    same test frame count, and refuses before any weights are loaded when a field
    differs.

    An older run has no split record. Replay then rebuilds the documented single
    split and treats the record's own numbers as the test of that assumption: the
    frame count must equal the sum of the recorded confusion matrix, the re-scored
    accuracy must agree to within `TOLERANCE_FRAMES`, and the re-scored confusion
    matrix must differ from the recorded one by at most `MATRIX_TOLERANCE_CELLS`
    cells in total. The matrix catches a model scored on another partition of the
    same size, which the count and the accuracy can both miss.

    Args:
        run_dir: directory holding `run.json` and `model.pt`.
        manifest_path: capture manifest the run's frames came from.

    Returns:
        (the loaded model, the rebuilt test frames)

    Raises:
        HeldOutError: if the split record differs from the rebuilt split, the record
            lacks the numbers needed, the counts differ, the accuracy differs by more
            than the tolerance, or the re-scored matrix differs by more than the cell
            tolerance.
    """
    run_path, record = _read_record(run_dir)
    try:
        recorded_matrix = [[int(value) for value in row] for row in record["test"]["confusion_matrix"]]
        recorded_accuracy = float(record["test"]["accuracy"])
    except (KeyError, TypeError, ValueError) as error:
        raise HeldOutError(
            f"{run_path} has no usable test confusion matrix and accuracy, so the held-out frames cannot be checked"
        ) from error
    if len(recorded_matrix) != len(POSES) or any(len(row) != len(POSES) for row in recorded_matrix):
        raise HeldOutError(
            f"{run_path} does not record a {len(POSES)} by {len(POSES)} test confusion matrix, "
            "so the held-out frames cannot be checked"
        )
    expected_count = sum(sum(row) for row in recorded_matrix)

    frames = rebuild_test_frames(manifest_path)
    _check_split_record(run_path.parent, manifest_path, frames)
    if len(frames) != expected_count:
        raise HeldOutError(
            f"the model and the frames do not belong together: {run_path} scored "
            f"{expected_count} test frames, but the group split rebuilt from {manifest_path} "
            f"holds {len(frames)}; this run was not scored on that split"
        )

    model = load_model(run_dir)
    rescored = [[0] * len(POSES) for _ in POSES]
    correct = 0
    for frame in frames:
        predicted = predict(model, _read_mask(frame.path)).pose
        rescored[POSES.index(frame.pose)][POSES.index(predicted)] += 1
        correct += int(predicted == frame.pose)
    recorded_frames = recorded_accuracy * expected_count
    if abs(correct - recorded_frames) > TOLERANCE_FRAMES:
        raise HeldOutError(
            f"the model and the frames do not belong together: re-scoring gives {correct}/{expected_count} "
            f"({correct / expected_count:.3f}), but {run_path} records {recorded_accuracy:.4f} "
            f"({recorded_frames:.1f} frames); the saved weights were not scored on the frames "
            "this manifest's group split holds out"
        )
    difference = sum(
        abs(recorded - observed)
        for recorded_row, observed_row in zip(recorded_matrix, rescored, strict=True)
        for recorded, observed in zip(recorded_row, observed_row, strict=True)
    )
    if difference > MATRIX_TOLERANCE_CELLS:
        raise HeldOutError(
            f"the model and the frames do not belong together: re-scoring gives the confusion matrix "
            f"{rescored}, but {run_path} records {recorded_matrix}; the {difference} cells of difference "
            f"are more than the {MATRIX_TOLERANCE_CELLS} a re-score on another device can explain"
        )
    return model, frames


def order_frames(records: Sequence[Record], seed: int = ORDER_SEED) -> list[Record]:
    """Interleave the poses, so a short replay shows every class early.

    Each class is shuffled with a fixed seed and the four lists are then read in
    turn, one frame from each class per round. The first four frames therefore hold
    the four poses whenever the test set contains them, instead of whatever happened
    to be first in group order.

    Args:
        records: the frames to order.
        seed: seed for the shuffle inside each class.

    Returns:
        The same records, round-robin across the poses present.
    """
    by_pose: dict[str, list[Record]] = {pose: [] for pose in POSES}
    for record in records:
        by_pose[record.pose].append(record)
    rng = random.Random(seed)
    for pose in POSES:
        by_pose[pose].sort(key=lambda record: str(record.path))
        rng.shuffle(by_pose[pose])

    ordered: list[Record] = []
    longest = max((len(frames) for frames in by_pose.values()), default=0)
    for index in range(longest):
        for pose in POSES:
            if index < len(by_pose[pose]):
                ordered.append(by_pose[pose][index])
    return ordered


def draw_frame(
    mask: np.ndarray,
    true_pose: str,
    prediction: Prediction,
    correct: bool,
    accuracy: float,
    smoothed: Prediction | None = None,
) -> np.ndarray:
    """Render one replay frame.

    Steps:
        1. Fill the backdrop.
        2. Enlarge the 128x128 mask three times with nearest-neighbour sampling and
           paste it on the left, so the silhouette stays crisp.
        3. Write the true pose, the raw prediction and, when given, the smoothed
           label, with the prediction in the correct or wrong colour.
        4. Write the running accuracy of the raw predictions, with a caption that
           mentions smoothing only when a smoothed label is drawn.
        5. Draw a solid circle and a word for right or wrong, plus the colour key.
        6. Return the BGR frame, ready for a window or a video writer.

    Args:
        mask: the 128x128 uint8 silhouette.
        true_pose: the manifest's label.
        prediction: the raw prediction for this frame.
        correct: whether the raw prediction matches `true_pose`.
        accuracy: running accuracy of the raw predictions so far.
        smoothed: the smoother's current label, or None to leave the line out.

    Returns:
        A (FRAME_HEIGHT, FRAME_WIDTH, 3) uint8 BGR image.
    """
    frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), BACKDROP, dtype=np.uint8)

    enlarged = cv2.resize(mask, (MASK_DISPLAY, MASK_DISPLAY), interpolation=cv2.INTER_NEAREST)
    frame[MASK_TOP : MASK_TOP + MASK_DISPLAY, MASK_LEFT : MASK_LEFT + MASK_DISPLAY] = cv2.cvtColor(
        enlarged, cv2.COLOR_GRAY2BGR
    )

    mark_colour = CORRECT_COLOR if correct else WRONG_COLOR
    cv2.putText(frame, "true pose", (TEXT_LEFT, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, MUTED_COLOUR, 1)
    cv2.putText(frame, true_pose, (TEXT_LEFT + 150, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOUR, 2)
    cv2.putText(frame, "frame", (TEXT_LEFT, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.6, MUTED_COLOUR, 1)
    cv2.putText(
        frame,
        f"{prediction.pose}  {prediction.probability:.3f}",
        (TEXT_LEFT + 150, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        mark_colour,
        2,
    )
    if smoothed is not None:
        cv2.putText(frame, "smoothed", (TEXT_LEFT, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.6, MUTED_COLOUR, 1)
        cv2.putText(
            frame,
            f"{smoothed.pose}  {smoothed.probability:.3f}",
            (TEXT_LEFT + 150, 172),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            TEXT_COLOUR,
            2,
        )

    cv2.putText(
        frame,
        f"running accuracy  {accuracy:.3f}",
        (TEXT_LEFT, 262),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        TEXT_COLOUR,
        2,
    )
    cv2.putText(
        frame,
        SMOOTHED_CAPTION if smoothed is not None else RAW_CAPTION,
        (TEXT_LEFT, CAPTION_BASELINE),
        cv2.FONT_HERSHEY_SIMPLEX,
        CAPTION_SCALE,
        MUTED_COLOUR,
        CAPTION_THICKNESS,
    )

    cv2.circle(frame, (880, 70), 40, mark_colour, -1)
    verdict = "RIGHT" if correct else "WRONG"
    (text_width, _), _ = cv2.getTextSize(verdict, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.putText(
        frame,
        verdict,
        (880 - text_width // 2, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        mark_colour,
        2,
    )
    cv2.putText(
        frame,
        "green = right, red = wrong",
        (TEXT_LEFT, 480),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        MUTED_COLOUR,
        1,
    )
    return frame


def _open_writer(path: Path, fps: float) -> cv2.VideoWriter:
    """Open an MP4 writer, creating the parent directory it needs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (FRAME_WIDTH, FRAME_HEIGHT))
    if not writer.isOpened():
        writer.release()
        raise ValueError(f"the video writer could not open {path}")
    return writer


def _play(
    model: nn.Module,
    frames: Sequence[Record],
    args: argparse.Namespace,
) -> tuple[int, int]:
    """Draw, show and record the frames; return (correct, seen) for the raw labels."""
    writer = _open_writer(Path(args.record), args.fps) if args.record else None
    # A window of one frame is no smoothing at all, and drawing its line would only
    # repeat the raw prediction.
    smoother = Smoother(window=args.smooth) if args.smooth > 1 else None
    correct = 0
    seen = 0
    paused = False
    try:
        for record in frames:
            mask = _read_mask(record.path)
            prediction = predict(model, mask)
            smoothed = smoother.update(prediction.probabilities) if smoother is not None else None
            seen += 1
            is_correct = prediction.pose == record.pose
            correct += int(is_correct)
            frame = draw_frame(mask, record.pose, prediction, is_correct, correct / seen, smoothed)
            if writer is not None:
                writer.write(frame)
            if args.no_window:
                continue
            cv2.imshow(WINDOW_NAME, frame)
            delay = 0 if paused else max(1, round(1000 / args.fps))
            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                paused = not paused
    finally:
        if writer is not None:
            writer.release()
        if not args.no_window:
            cv2.destroyAllWindows()
    return correct, seen


def _run(args: argparse.Namespace) -> int:
    model, test_frames = verify_held_out(args.run_dir, args.manifest)
    frames = order_frames(test_frames)[: args.count]
    if not frames:
        raise ValueError("the rebuilt test set holds no frames to replay")
    correct, seen = _play(model, frames, args)
    print(f"played {seen} held-out frames, raw accuracy {correct}/{seen} ({correct / seen:.3f})")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m totbb.inference.demo",
        description="Replay a saved run over its held-out frames, after proving they are held out.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("replay", help="play the saved run's held-out frames")
    replay.add_argument("--run-dir", required=True, help="directory with run.json and model.pt")
    replay.add_argument("--manifest", default=DEFAULT_MANIFEST, help="capture manifest of the run's frames")
    replay.add_argument("--count", type=int, default=DEFAULT_COUNT, help="frames to play")
    replay.add_argument("--fps", type=float, default=DEFAULT_FPS, help="playback speed")
    replay.add_argument(
        "--smooth",
        type=int,
        default=1,
        metavar="K",
        help="average the last K frames for the smoothed label; 1, the default, draws no smoothed label",
    )
    replay.add_argument("--record", default=None, help="write the frames to this MP4 file")
    replay.add_argument(
        "--no-window",
        action="store_true",
        help="draw and record without opening a window",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.count <= 0:
        parser.error(f"--count must be at least 1, got {args.count}")
    if args.fps <= 0:
        parser.error(f"--fps must be above zero, got {args.fps}")
    if args.smooth < 1:
        parser.error(f"--smooth must be at least 1, got {args.smooth}")

    # One frame at a time, on two threads: the demo shares a machine with training
    # and never needs a GPU.
    torch.set_num_threads(2)
    try:
        return _run(args)
    except HeldOutError as error:
        print(f"refusing to replay: {error}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as error:
        print(f"cannot replay: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
