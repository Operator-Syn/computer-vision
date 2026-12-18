"""Fit one softmax temperature on a run's validation frames and record it.

Scores the validation half of the single group split to raw logits with the
saved model, fits `T` by minimising mean NLL of `softmax(logits / T)`, and
writes a `calibration` block into `<run-dir>/run.json` while preserving every
other key. The test half is never read or scored.

Run from `final-project/`:

    python scripts/fit_temperature.py --run-dir runs/single-split/final --manifest captures/manifest.csv

An existing calibration block is refused unless `--force` is passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch import nn

    from totbb.data.dataset import Record

DEFAULT_RUN_DIR = "runs/single-split/final"
DEFAULT_MANIFEST = "captures/manifest.csv"
BATCH_SIZE = 64


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit a single softmax temperature on the validation frames.")
    parser.add_argument(
        "--run-dir", default=DEFAULT_RUN_DIR, metavar="RUN", help="run folder holding run.json and model.pt"
    )
    parser.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
        metavar="MANIFEST",
        help="capture manifest the run was scored on",
    )
    parser.add_argument("--force", action="store_true", help="replace an existing calibration block")
    return parser


def validation_frames(manifest_path: str | Path) -> tuple[Record, ...]:
    """Rebuild the single group split and return only its validation frames."""
    from totbb.data.dataset import read_manifest, split_groups

    return split_groups(read_manifest(manifest_path)).validation


def load_run_model(run_dir: str | Path) -> nn.Module:
    """Load the saved model for `run_dir`."""
    from totbb.inference.predict import load_model

    return load_model(run_dir)


def _read_mask(path: Path) -> np.ndarray:
    import cv2

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"cannot read validation frame {path}")
    return mask


def _score_logits(model: nn.Module, frames: Sequence[Record]) -> np.ndarray:
    """Run the model directly on the preprocessed frames and return raw logits."""
    import torch

    from totbb.inference.predict import preprocess

    if not frames:
        raise ValueError("no validation frames to score")
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(frames), BATCH_SIZE):
            chunk = frames[start : start + BATCH_SIZE]
            batch = torch.stack([preprocess(_read_mask(Path(frame.path))) for frame in chunk])
            logits = model(batch)
            outputs.append(logits.detach().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def _nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    scaled = logits / temperature
    peak = scaled.max(axis=1, keepdims=True)
    log_normaliser = peak + np.log(np.exp(scaled - peak).sum(axis=1, keepdims=True))
    rows = np.arange(labels.shape[0])
    return float(-np.mean((scaled - log_normaliser)[rows, labels]))


def _has_calibration(record: object) -> bool:
    return isinstance(record, dict) and record.get("calibration") is not None


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    run_dir = Path(args.run_dir)
    run_path = run_dir / "run.json"
    if not run_path.is_file():
        print(f"fit_temperature: no run record at {run_path}", file=sys.stderr)
        return 1
    record = json.loads(run_path.read_text())
    if not isinstance(record, dict):
        print(f"fit_temperature: {run_path} is not a JSON object", file=sys.stderr)
        return 1
    if _has_calibration(record) and not args.force:
        print(
            f"fit_temperature: {run_path} already records a calibration block; pass --force to replace it",
            file=sys.stderr,
        )
        return 1

    from totbb.inference.calibration import fit_temperature

    frames = validation_frames(args.manifest)
    model = load_run_model(run_dir)
    logits = _score_logits(model, frames)
    labels = np.array([frame.label for frame in frames], dtype=np.int64)

    nll_at_one = _nll(logits, labels, 1.0)
    temperature = fit_temperature(logits, labels)
    nll_at_fitted = _nll(logits, labels, temperature)
    before = np.argmax(logits, axis=1)
    after = np.argmax(logits / temperature, axis=1)
    if not np.array_equal(before, after):
        print("fit_temperature: fitted temperature changed a validation prediction", file=sys.stderr)
        return 1
    correct = int(np.sum(before == labels))
    accuracy = correct / len(labels)

    record["calibration"] = {
        "method": "temperature",
        "temperature": round(temperature, 6),
        "fit_on": "validation",
        "frames": len(frames),
    }
    run_path.write_text(json.dumps(record, indent=2) + "\n")

    print(f"validation frames: {len(frames)}")
    print(f"validation NLL at T=1: {nll_at_one:.6f}")
    print(f"fitted temperature: {temperature:.6f}")
    print(f"validation NLL at T: {nll_at_fitted:.6f}")
    print(f"validation accuracy unchanged: {accuracy:.4f} ({correct}/{len(frames)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
