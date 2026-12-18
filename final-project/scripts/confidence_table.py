"""Print how a confidence cut-off trades hidden held-out frames against kept accuracy.

Reads a saved run and the held-out frames its record was scored on. The model and
the frames come from `totbb.inference.demo.verify_held_out`, which also proves they
belong together; each frame is then scored once with
`totbb.inference.predict.predict`, unsmoothed, and a frame counts as kept when its
confidence is at least the cutoff. `src/totbb/camera/live.py` compares the same way.
With `--on validation`, the validation half of the same group split is scored
instead with `read_manifest`, `split_groups` and `load_model`.

Run it from `final-project/`, where the manifest's frame paths resolve:

    python scripts/confidence_table.py --run-dir runs/single-split/final --manifest captures/manifest.csv
    python scripts/confidence_table.py --run-dir runs/single-split/final --manifest captures/manifest.csv \
        --cutoffs 0.5,0.6,0.7,0.8,0.9,0.95
    python scripts/confidence_table.py --run-dir runs/single-split/final --manifest captures/manifest.csv \
        --on validation

The output is one line giving the frame count and overall accuracy, then one
Markdown table. "Mistakes removed" is how many of the overall mistakes the cutoff
hides; "accuracy among kept" is the share of the kept frames labelled correctly.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

DEFAULT_CUTOFFS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


@dataclass(frozen=True)
class Row:
    """One cutoff's effect on the held-out frames.

    Attributes:
        cutoff: the smallest confidence kept.
        kept: how many frames reach the cutoff.
        share: kept frames as a share of all frames, from 0 to 1.
        mistakes_removed: wrong labels the cutoff hides.
        accuracy: share of the kept frames labelled correctly, or None when no
            frame reaches the cutoff.
    """

    cutoff: float
    kept: int
    share: float
    mistakes_removed: int
    accuracy: float | None


def confidence_table(pairs: Iterable[tuple[float, bool]], cutoffs: Sequence[float]) -> list[Row]:
    """Count, for each cutoff, the frames kept and how well they are labelled.

    Args:
        pairs: one `(confidence, correct)` entry per frame, where `correct` says
            whether the predicted pose matches the recorded pose.
        cutoffs: the smallest confidences to test. A confidence equal to a cutoff
            is kept, matching `decide_label` in `live.py`.

    Returns:
        One `Row` per cutoff, in the order given.

    Raises:
        ValueError: if there are no frames: a share of nothing has no meaning.
    """
    scored = list(pairs)
    if not scored:
        raise ValueError("no frames to summarise")
    total = len(scored)
    total_mistakes = sum(1 for _, correct in scored if not correct)
    rows: list[Row] = []
    for cutoff in cutoffs:
        kept_pairs = [(confidence, correct) for confidence, correct in scored if confidence >= cutoff]
        kept = len(kept_pairs)
        kept_correct = sum(1 for _, correct in kept_pairs if correct)
        kept_mistakes = kept - kept_correct
        rows.append(
            Row(
                cutoff=cutoff,
                kept=kept,
                share=kept / total,
                mistakes_removed=total_mistakes - kept_mistakes,
                accuracy=kept_correct / kept if kept else None,
            )
        )
    return rows


def _read_mask(path: str) -> np.ndarray:
    """Decode one stored mask as uint8 grey, naming the file when it is unreadable."""
    import cv2

    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise SystemExit(f"cannot read the held-out frame {path}; run this from final-project/")
    return mask


def _cutoffs(value: str) -> tuple[float, ...]:
    """Parse a comma-separated list of cutoffs, each from 0 to 1."""
    try:
        parsed = tuple(float(part) for part in value.split(",") if part.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"must be comma-separated numbers between 0 and 1, got {value}") from error
    if not parsed:
        raise argparse.ArgumentTypeError(f"needs at least one cutoff, got {value}")
    for cutoff in parsed:
        if not 0.0 <= cutoff <= 1.0:
            raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {cutoff}")
    return parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="How a confidence cutoff trades hidden frames against kept accuracy.")
    parser.add_argument("--run-dir", required=True, metavar="RUN", help="run folder holding run.json and model.pt")
    parser.add_argument("--manifest", required=True, metavar="MANIFEST", help="capture manifest the run was scored on")
    parser.add_argument(
        "--cutoffs",
        type=_cutoffs,
        default=DEFAULT_CUTOFFS,
        metavar="LIST",
        help="comma-separated cutoffs from 0 to 1 (default 0.5,0.6,0.7,0.8,0.9,0.95)",
    )
    parser.add_argument(
        "--on",
        choices=("validation", "test"),
        default="test",
        help="frames to score: the held-out test split (default) or the validation half",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Score the frames once and print the table."""
    args = _parser().parse_args(argv)

    from totbb.inference.predict import predict

    if args.on == "validation":
        from totbb.data.dataset import read_manifest, split_groups
        from totbb.inference.predict import load_model

        model = load_model(args.run_dir)
        frames = split_groups(read_manifest(args.manifest)).validation
        frame_kind = "validation"
    else:
        from totbb.inference.demo import verify_held_out

        model, frames = verify_held_out(args.run_dir, args.manifest)
        frame_kind = "held-out"
    pairs: list[tuple[float, bool]] = []
    for frame in frames:
        prediction = predict(model, _read_mask(str(frame.path)))
        pairs.append((prediction.probability, prediction.pose == frame.pose))

    correct = sum(1 for _, ok in pairs if ok)
    print(f"{len(pairs)} {frame_kind} frames, overall accuracy {correct / len(pairs):.4f}")

    print()
    print("| Cutoff | Frames kept | Share kept | Mistakes removed | Accuracy among kept |")
    print("| --- | --- | --- | --- | --- |")
    for row in confidence_table(pairs, args.cutoffs):
        accuracy = f"{row.accuracy:.4f}" if row.accuracy is not None else "n/a"
        print(f"| {row.cutoff:.2f} | {row.kept} | {row.share * 100:.1f}% | {row.mistakes_removed} | {accuracy} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
