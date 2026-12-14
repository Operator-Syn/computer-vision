"""How many labelled frames from new groups does a trained model need?

The proposal asks for an adaptation-cost curve: take a model trained on the training
groups, fine-tune it on N frames drawn from the held-out adaptation pool, and score it
on frames from groups it has never seen. This module builds that curve for the network
and, with the same draw, for the four hand-made descriptors.

Three decisions shape the whole file.

**One draw, nested sizes.** For a draw seed the whole pool is shuffled once and the
adaptation set of size N is the first N frames of that permutation. The sets are
therefore nested across N, so a curve read at one draw moves for one reason — the
frames added — instead of also comparing different samples at every size.

**N is the only variable inside a cell.** No epoch, rate or checkpoint is chosen per
cell. Each cell reloads the base weights and keeps the last epoch, because a few dozen
adaptation frames cannot support a validation split of their own.

**The scored set is not the adaptation pool.** The draw reads only the pool, and the
score is taken on the validation half or, once at the end, on the test half.

Run it as `python -m totbb.training.adapt descriptors` or `python -m totbb.training.adapt cnn --base-run
<dir>`; `docs/method/10-adaptation.md` holds the design and the command line.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..baselines.classical import _score
from ..baselines.descriptors import (
    DEFAULT_BAND,
    DEFAULT_POINTS,
    DEFAULT_SCALE,
    DESCRIPTOR_NAMES,
    pairwise,
    prepare,
    recipe,
)
from ..data.dataset import POSES, Record, Split, read_manifest, split_groups
from ..inference.demo import HeldOutError, verify_held_out
from ..inference.predict import load_model
from .layout import LayoutError, require_experiment_folder
from .train import MaskCache, MaskDataset, _epoch_pass, _make_optimizer, normalise_batch, seed_everything

# The sizes the curve is read at. The last one is the whole pool, and the first one
# is no adaptation at all. They are options, not a law.
DEFAULT_N_VALUES = (0, 5, 10, 20, 40, 80, 160, 320, 527)

# Draw seeds 0 to draws-1. The default of ten is enough to show the spread a small
# draw produces without turning the sweep into an overnight job.
DEFAULT_DRAWS = 10

DEFAULT_MANIFEST = "captures/manifest.csv"
DEFAULT_OUT = {"descriptors": "runs/adaptation/descriptors", "cnn": "runs/adaptation/cnn"}

# The scored sets. Validation is the default because it is the half every setting was
# chosen on; the test half is scored once, at the end.
SCORED_SETS = ("validation", "test")


def draw_pool(pool: Sequence[Record], n: int, draw: int) -> tuple[Record, ...]:
    """Return the first `n` frames of one seeded shuffle of the whole pool.

    Steps:
        1. Reject a size the pool cannot supply, before drawing anything.
        2. Sort by path, so the shuffle starts from one order on every machine and
           every run, whatever order the manifest happened to be in.
        3. Shuffle that order with a generator seeded by `draw`, and take the prefix.

    Sorting first is what makes the shuffle reproducible: `random.shuffle` is
    defined on the list it is given, not on a set of equivalent items. Because every
    size takes the prefix of the same permutation, the N=10 set sits inside the N=20
    set of the same draw.

    Args:
        pool: the frames available for adaptation.
        n: how many frames to draw, from 0 to the pool size.
        draw: the draw seed.

    Returns:
        A tuple of `n` distinct frames from `pool`.

    Raises:
        ValueError: if `n` is negative or larger than the pool.
    """
    if n < 0 or n > len(pool):
        raise ValueError(f"draw of {n} frames needs a pool of at least {n}, but the pool holds {len(pool)}")
    ordered = sorted(pool, key=lambda record: str(record.path))
    random.Random(draw).shuffle(ordered)
    return tuple(ordered[:n])


def draw_seeds(n: int, draws: int, pool_size: int) -> tuple[int, ...]:
    """Return the draw seeds worth running at one size.

    N=0 is the base model and needs no draw. N equal to the pool size is the same set
    for every draw, so running ten cells would repeat one cell ten times and inflate
    its weight in the summary. Every other size runs all `draws` seeds.

    Args:
        n: adaptation set size.
        draws: number of draws requested.
        pool_size: frames in the adaptation pool.

    Returns:
        One seed, or every seed from 0 to `draws - 1`.

    Raises:
        ValueError: if `draws` is below one or `n` is outside 0..pool_size.
    """
    if draws < 1:
        raise ValueError(f"draws must be at least 1, got {draws}")
    if n < 0 or n > pool_size:
        raise ValueError(f"draw of {n} frames needs a pool of at least {n}, but the pool holds {pool_size}")
    if n in (0, pool_size):
        return (0,)
    return tuple(range(draws))


def class_counts(records: Sequence[Record]) -> dict[str, int]:
    """Return how many frames of each pose a set holds, in `POSES` order.

    A small draw can miss a class entirely, and the curve should show that rather than
    leave the reader assuming every class was represented.
    """
    counts = Counter(record.pose for record in records)
    return {pose: counts.get(pose, 0) for pose in POSES}


def _spread(values: Sequence[float]) -> float:
    """Return the sample standard deviation, or 0.0 for a single cell.

    One cell has no spread to estimate. Reporting 0 is a statement about the cells run,
    not a claim that a rerun would repeat.
    """
    return statistics.stdev(values) if len(values) > 1 else 0.0


def summarise_runs(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average every size's cells, in increasing N.

    Steps:
        1. Group the per-draw runs by N.
        2. For each N in ascending order, average accuracy and macro-F1 over the draws
           that were actually run, and report the sample standard deviation.
        3. Count the draws, so a size that ran once cannot be read as ten repeats.

    Args:
        runs: per-(N, draw) entries, each holding `n`, `accuracy` and `macro_f1`.

    Returns:
        One row per N present, with means, spreads and the number of draws.
    """
    by_size: dict[int, list[dict[str, Any]]] = {}
    for run in runs:
        by_size.setdefault(int(run["n"]), []).append(run)

    rows: list[dict[str, Any]] = []
    for n in sorted(by_size):
        cells = by_size[n]
        accuracies = [float(cell["accuracy"]) for cell in cells]
        f1_scores = [float(cell["macro_f1"]) for cell in cells]
        rows.append(
            {
                "n": n,
                "draws": len(cells),
                "accuracy_mean": statistics.fmean(accuracies),
                "accuracy_std": _spread(accuracies),
                "macro_f1_mean": statistics.fmean(f1_scores),
                "macro_f1_std": _spread(f1_scores),
            }
        )
    return rows


def _scored_frames(split: Split, on: str) -> tuple[Record, ...]:
    """Return the split's validation or test frames."""
    if on == "validation":
        return tuple(split.validation)
    if on == "test":
        return tuple(split.test)
    raise ValueError(f"scored set must be one of {SCORED_SETS}, got {on!r}")


def _run_entry(
    n: int,
    draw: int,
    adaptation: Sequence[Record],
    scores: dict[str, Any],
) -> dict[str, Any]:
    """Assemble one (N, draw) record: scores, confusion matrix and the drawn counts."""
    return {
        "n": n,
        "draw": draw,
        "adaptation_frames": len(adaptation),
        "class_counts": class_counts(adaptation),
        "accuracy": scores["accuracy"],
        "macro_f1": scores["macro_f1"],
        "confusion_matrix": scores["confusion_matrix"],
    }


def _method_entry(method: str, settings: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Wrap one method's per-cell runs and their summary."""
    return {"method": method, "recipe": settings, "runs": runs, "summary": summarise_runs(runs)}


def _write_curve(out_dir: Path, curve: dict[str, Any]) -> Path:
    """Write `curve.json` into the result directory and return its path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "curve.json"
    path.write_text(json.dumps(curve, indent=2) + "\n")
    return path


def _print_summary(method: str, rows: Sequence[dict[str, Any]]) -> None:
    """Print one method's curve as N against mean accuracy and its spread."""
    print(f"\n{method}: accuracy by adaptation-set size")
    print(f"{'N':>5}  {'draws':>5}  {'accuracy':>8}  {'sd':>6}  {'macro-F1':>8}  {'sd':>6}")
    for row in rows:
        print(
            f"{row['n']:>5}  {row['draws']:>5}  {row['accuracy_mean']:>8.4f}  "
            f"{row['accuracy_std']:>6.4f}  {row['macro_f1_mean']:>8.4f}  {row['macro_f1_std']:>6.4f}"
        )


def run_descriptor(
    train: Sequence[Record],
    pool: Sequence[Record],
    scored: Sequence[Record],
    descriptor: str,
    n_values: Sequence[int],
    draws: int,
    *,
    points: int = DEFAULT_POINTS,
    band: int = DEFAULT_BAND,
    scale: float = DEFAULT_SCALE,
) -> dict[str, Any]:
    """Score one descriptor's 1-nearest-neighbour rule as adaptation frames are added.

    Steps:
        1. Prepare the scored frames and the training templates once, and compute the
           scored-by-training distance matrix once. Those distances cannot change with
           N, so recomputing them per cell would only cost time.
        2. For each N and draw, prepare the drawn frames and compute only their
           distance columns.
        3. Join the base columns and the new columns, in template order, and take the
           nearest template's pose. Ties go to the earlier template, exactly as
           `classical.fit` resolves them.
        4. Score the predictions against the confusion matrix and record the draw's
           per-class counts.

    Args:
        train: training frames; the only templates before adaptation.
        pool: frames a draw may be taken from.
        scored: frames to classify.
        descriptor: one of `totbb.baselines.descriptors.DESCRIPTOR_NAMES`.
        n_values: adaptation-set sizes to run.
        draws: number of draws per size.
        points: turning-angle samples, for `turning_dtw`.
        band: Sakoe-Chiba radius, for `turning_dtw`.
        scale: square root of the normalised area, for `aligned_iou`.

    Returns:
        A method entry with the recipe, per-cell runs and the summary.

    Raises:
        ValueError: for an unknown descriptor or a size the pool cannot supply.
    """
    if not train:
        raise ValueError("1-nearest-neighbour needs at least one training frame")
    if descriptor not in DESCRIPTOR_NAMES:
        raise ValueError(f"unknown descriptor {descriptor!r}, expected one of {DESCRIPTOR_NAMES}")

    # 1. The distances to training templates, computed once for the whole sweep.
    queries = prepare(scored, descriptor, points=points, scale=scale)
    templates = prepare(train, descriptor, points=points, scale=scale)
    base_distances = pairwise(queries, templates, descriptor, band=band)
    base_labels = np.array([record.label for record in train], np.int64)

    runs: list[dict[str, Any]] = []
    sizes = list(n_values)
    for n in sizes:
        for draw in draw_seeds(n, draws, len(pool)):
            adaptation = draw_pool(pool, n, draw)
            # 2. Only the new columns are computed. Preparing the drawn frames is
            # bounded by the pool size, not by the training set.
            extra = prepare(adaptation, descriptor, points=points, scale=scale)
            extra_distances = pairwise(queries, extra, descriptor, band=band)

            # 3. Concatenate in template order: training frames first, so an exact
            # distance tie is resolved as `classical.fit` resolves it.
            distances = np.concatenate([base_distances, extra_distances], axis=1)
            labels = np.concatenate([base_labels, np.array([record.label for record in adaptation], np.int64)])
            nearest = np.argmin(distances, axis=1) if len(scored) else np.zeros(0, np.int64)
            predictions = labels[nearest]

            # 4. Score and record.
            runs.append(_run_entry(n, draw, adaptation, _score(predictions, scored)))

    return _method_entry(descriptor, recipe(descriptor, points=points, band=band, scale=scale), runs)


def _run_descriptors(args: argparse.Namespace) -> int:
    """Read the split, run every requested descriptor, write `curve.json`."""
    records = read_manifest(args.manifest)
    result = split_groups(records)
    scored = _scored_frames(result, args.on)
    sizes = _checked_sizes(args.n, len(result.adaptation_pool))
    names = list(DESCRIPTOR_NAMES) if args.descriptor == "all" else [args.descriptor]

    methods = [
        run_descriptor(
            result.train,
            result.adaptation_pool,
            scored,
            name,
            sizes,
            args.draws,
            points=args.points,
            band=args.band,
            scale=args.scale,
        )
        for name in names
    ]
    curve = {
        "settings": {
            "subcommand": "descriptors",
            "manifest": str(args.manifest),
            "on": args.on,
            "pool_frames": len(result.adaptation_pool),
            "scored_frames": len(scored),
            "n_values": sizes,
            "draws": args.draws,
            "descriptors": names,
            "points": args.points,
            "band": args.band,
            "scale": args.scale,
        },
        "base_run": None,
        "methods": methods,
    }
    path = _write_curve(Path(args.out), curve)
    for method in methods:
        _print_summary(method["method"], method["summary"])
    print(f"\ncurve record: {path}")
    return 0


def _checked_sizes(n_values: Sequence[int], pool_size: int) -> list[int]:
    """Deduplicate the sizes, keeping order, and refuse any the pool cannot supply."""
    if not n_values:
        raise ValueError("--n needs at least one size")
    sizes = list(dict.fromkeys(int(n) for n in n_values))
    for n in sizes:
        if n < 0 or n > pool_size:
            raise ValueError(f"--n {n} is outside 0..{pool_size}, the adaptation pool's size")
    return sorted(sizes)


def _set_batch_norm_eval(model: nn.Module) -> None:
    """Hold every batch-norm layer in evaluation mode.

    Batch normalisation has two jobs: normalise the activations inside a training
    step, and carry the running statistics the model is scored with. Adaptation has
    as few as five frames, so a batch mean and variance swing with which frames
    landed in the step, while the score that matters is taken over the whole scored
    set with the running statistics. Freezing both at the base run's values keeps the
    normalisation the trained model expects, and stops a cell's score depending on the
    order of two or three frames. The cost is that a real change in input statistics
    is not absorbed by the normalisation; with binary, already-normalised masks that
    is a small cost, and it is the same choice the base recipe made when it froze the
    early blocks.

    The layers must be put back after every `model.train()`, because that call flips
    them to training mode.

    Steps:
        1. Walk every module.
        2. If it is a batch-norm layer, set it to evaluation mode.

    Args:
        model: the network being adapted.
    """
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()


def _open_tail(model: nn.Module, unfreeze_blocks: int) -> None:
    """Freeze everything, then train the classifier and the last `unfreeze_blocks` blocks.

    Steps:
        1. Reject a depth outside the MobileNetV3-Small block count.
        2. Clear every gradient on the network.
        3. Re-enable the classifier head, which adapts the pose decision first.
        4. Re-enable the requested trailing feature blocks, which adapt the features.

    Args:
        model: a network from `load_model`.
        unfreeze_blocks: trailing feature blocks to open, 0 to 13.

    Raises:
        ValueError: if the depth is outside 0..13.
        TypeError: if the network has no classifier or feature stack to open, which
            means it is not the model `load_model` builds.
    """
    # 1.
    if not 0 <= unfreeze_blocks <= 13:
        raise ValueError(f"unfreeze_blocks must be in 0..13, got {unfreeze_blocks}")
    # 2.
    for parameter in model.parameters():
        parameter.requires_grad = False
    # 3.
    classifier = getattr(model, "classifier", None)
    if not isinstance(classifier, nn.Module):
        raise TypeError("expected a classifier head to adapt")
    for parameter in classifier.parameters():
        parameter.requires_grad = True
    # 4.
    features = getattr(model, "features", None)
    if not isinstance(features, nn.Module):
        raise TypeError("expected a feature stack to open")
    blocks = list(features.children())
    for block in blocks[len(blocks) - unfreeze_blocks :]:
        for parameter in block.parameters():
            parameter.requires_grad = True


def _train_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> None:
    """Run one adaptation epoch over the N drawn frames.

    Steps:
        1. Put the network in training mode for dropout and the head.
        2. Put batch-norm back into evaluation mode, which `train()` just changed.
        3. For each batch: normalise on the device, step the optimiser, keep no
           running metric. With a handful of frames per epoch, a printed accuracy
           would be noise and selection would be tuned on it.

    Args:
        model: the network, already opened to the requested depth.
        loader: batches of single-channel uint8 masks and labels.
        criterion: the cross-entropy loss.
        optimizer: the Adam optimiser built for this cell.
        device: where the batch is normalised and the model computes.
    """
    # 1.
    model.train()
    # 2.
    _set_batch_norm_eval(model)
    # 3.
    for inputs, labels in loader:
        inputs = normalise_batch(inputs, device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()


def score_model(
    model: nn.Module,
    records: Sequence[Record],
    *,
    batch_size: int = 32,
    device: str = "cpu",
    cache: MaskCache | None = None,
) -> dict[str, Any]:
    """Score a model on a set of frames with the training path's exact input.

    The masks go through `MaskDataset` (nearest resize to 224, uint8, no
    augmentation), `_epoch_pass` normalises them on the device, and the confusion
    matrix turns the predictions into accuracy and macro-F1. This is the same path
    the trainer scored its own validation and test halves with, so an N=0 cell and
    the base run's recorded score are measured the same way.

    Args:
        model: the network, scored in evaluation mode.
        records: frames to classify.
        batch_size: frames per forward pass.
        device: compute device string.
        cache: optional decoded-mask cache.

    Returns:
        Accuracy, macro-F1, the confusion matrix and the class order.
    """
    criterion = nn.CrossEntropyLoss()
    dataset = MaskDataset(list(records), cache=cache, raw=True, packed=True)
    loader: DataLoader[Any] = DataLoader(dataset, batch_size=batch_size)
    _, _, predictions, _ = _epoch_pass(model, loader, criterion, None, device)
    return _score(np.array(predictions, np.int64), records)


def _adapt_cell(
    base_run: str | Path,
    adaptation: Sequence[Record],
    scored: Sequence[Record],
    *,
    epochs: int,
    lr: float,
    unfreeze_blocks: int,
    batch_size: int | None,
    seed: int,
    device: str,
    cache: MaskCache | None,
) -> dict[str, Any]:
    """Adapt one fresh copy of the base model on one drawn set, then score it.

    Steps:
        1. Seed Python, NumPy and Torch from the draw, then reload the base weights.
           Reloading is the point: a cell must never continue from the adapted weights
           of the previous cell.
        2. Open the classifier and the requested trailing blocks.
        3. With N above zero, build the adapter dataset with the default augmentation,
           its own seeded generator, and a batch size of min(32, N); run the fixed
           epoch count and keep the last epoch, because there is no validation split
           inside a cell.
        4. Score the adapted model on the untouched scored set.

    Args:
        base_run: directory holding the base run's `run.json` and `model.pt`.
        adaptation: frames drawn for this cell; empty for N=0.
        scored: frames to classify.
        epochs: fine-tuning epochs.
        lr: Adam learning rate.
        unfreeze_blocks: trailing feature blocks to open.
        batch_size: samples per step, or None for min(32, N).
        seed: the cell's seed, equal to the draw.
        device: compute device string.
        cache: optional decoded-mask cache shared across cells.

    Returns:
        The scored set's accuracy, macro-F1, confusion matrix and class order.
    """
    # 1.
    seed_everything(seed)
    model = load_model(base_run).to(device)
    # 2.
    _open_tail(model, unfreeze_blocks)
    # 3.
    if adaptation:
        batch = min(32, len(adaptation)) if batch_size is None else batch_size
        dataset = MaskDataset(list(adaptation), augment=True, seed=seed, cache=cache, raw=True, packed=True)
        loader: DataLoader[Any] = DataLoader(dataset, batch_size=batch, shuffle=True)
        criterion = nn.CrossEntropyLoss()
        optimizer = _make_optimizer(
            [parameter for parameter in model.parameters() if parameter.requires_grad], lr, 0.0, "adam"
        )
        for _ in range(epochs):
            _train_epoch(model, loader, criterion, optimizer, device)
    # 4.
    return score_model(model, scored, device=device, cache=cache)


def run_cnn(
    base_run: str | Path,
    manifest: str | Path,
    scored: Sequence[Record],
    pool: Sequence[Record],
    n_values: Sequence[int],
    draws: int,
    *,
    epochs: int = 10,
    lr: float = 1e-4,
    unfreeze_blocks: int = 8,
    batch_size: int | None = None,
    device: str = "cpu",
    cache: MaskCache | None = None,
) -> dict[str, Any]:
    """Fine-tune the base model on N drawn frames per cell and score it.

    Steps:
        1. Prove the base run was scored on this manifest's held-out groups, with the
           replay viewer's own check. A model from another partition is refused here,
           before a frame is drawn or trained.
        2. For each N and each draw worth running, draw the frames and adapt one fresh
           copy of the base model.
        3. Record each cell's scores, confusion matrix and per-class counts, then
           summarise the sizes over draws.

    Args:
        base_run: directory holding the base run's `run.json` and `model.pt`.
        manifest: the capture manifest the base run was scored on.
        scored: frames to classify.
        pool: frames a draw may be taken from.
        n_values: adaptation-set sizes to run.
        draws: draws per size.
        epochs: fine-tuning epochs inside a cell.
        lr: Adam learning rate.
        unfreeze_blocks: trailing feature blocks opened for adaptation.
        batch_size: samples per step, or None for min(32, N).
        device: compute device string.
        cache: optional decoded-mask cache shared across cells.

    Returns:
        A method entry with the recipe, per-cell runs and the summary.

    Raises:
        HeldOutError: if the base run was not scored on this manifest's group split.
        ValueError: for a bad setting or a size the pool cannot supply.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {epochs}")
    if lr <= 0:
        raise ValueError(f"lr must be positive, got {lr}")
    if batch_size is not None and batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    if not 0 <= unfreeze_blocks <= 13:
        raise ValueError(f"unfreeze_blocks must be in 0..13, got {unfreeze_blocks}")

    # 1.
    verify_held_out(base_run, manifest)

    # 2. and 3.
    runs: list[dict[str, Any]] = []
    for n in n_values:
        for draw in draw_seeds(n, draws, len(pool)):
            adaptation = draw_pool(pool, n, draw)
            scores = _adapt_cell(
                base_run,
                adaptation,
                scored,
                epochs=epochs,
                lr=lr,
                unfreeze_blocks=unfreeze_blocks,
                batch_size=batch_size,
                seed=draw,
                device=device,
                cache=cache,
            )
            runs.append(_run_entry(n, draw, adaptation, scores))

    settings = {
        "optimizer": "adam",
        "epochs": epochs,
        "lr": lr,
        "unfreeze_blocks": unfreeze_blocks,
        "batch_size": "min(32, N)" if batch_size is None else batch_size,
        "augmentation": "default dose, seeded per draw",
        "batch_norm": "evaluation mode",
        "selection": "last epoch",
        "seed": "the draw",
    }
    return _method_entry("cnn", settings, runs)


def _run_cnn(args: argparse.Namespace) -> int:
    """Run the network sweep and write the curve beside the base run's name."""
    records = read_manifest(args.manifest)
    result = split_groups(records)
    scored = _scored_frames(result, args.on)
    sizes = _checked_sizes(args.n, len(result.adaptation_pool))
    method = run_cnn(
        args.base_run,
        args.manifest,
        scored,
        result.adaptation_pool,
        sizes,
        args.draws,
        epochs=args.epochs,
        lr=args.lr,
        unfreeze_blocks=args.unfreeze_blocks,
        batch_size=args.batch_size,
        device=args.device,
        cache=MaskCache(),
    )
    base_record = json.loads((Path(args.base_run) / "run.json").read_text())
    curve = {
        "settings": {
            "subcommand": "cnn",
            "manifest": str(args.manifest),
            "on": args.on,
            "pool_frames": len(result.adaptation_pool),
            "scored_frames": len(scored),
            "n_values": sizes,
            "draws": args.draws,
            "device": args.device,
        },
        "base_run": {
            "dir": str(Path(args.base_run)),
            "recorded_test_accuracy": base_record.get("test", {}).get("accuracy"),
        },
        "methods": [method],
    }
    path = _write_curve(Path(args.out), curve)
    _print_summary("cnn", method["summary"])
    print(f"\ncurve record: {path}")
    return 0


def _parser() -> argparse.ArgumentParser:
    """Build the subcommand parser."""
    parser = argparse.ArgumentParser(
        prog="python -m totbb.training.adapt",
        description="Adaptation-cost sweep: score a model after N frames drawn from the held-out pool.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--manifest", default=DEFAULT_MANIFEST, help="capture manifest")
    common.add_argument("--out", default=None, help="result directory (default: runs/adaptation/<subcommand>)")
    common.add_argument(
        "--n",
        nargs="+",
        type=int,
        default=list(DEFAULT_N_VALUES),
        help="adaptation-set sizes; the last default value is the pool size",
    )
    common.add_argument("--draws", type=int, default=DEFAULT_DRAWS, help="draws per size (seeds 0..draws-1)")
    common.add_argument("--on", choices=SCORED_SETS, default="validation", help="which held-out set to score")

    descriptors = commands.add_parser(
        "descriptors",
        parents=[common],
        help="one-nearest-neighbour curves for the hand-made descriptors",
    )
    descriptors.set_defaults(out=DEFAULT_OUT["descriptors"], handler=_run_descriptors)
    descriptors.add_argument(
        "--descriptor", choices=(*DESCRIPTOR_NAMES, "all"), default="all", help="descriptor to sweep, or all four"
    )
    descriptors.add_argument("--points", type=int, default=DEFAULT_POINTS, help="turning-angle samples")
    descriptors.add_argument("--band", type=int, default=DEFAULT_BAND, help="Sakoe-Chiba radius, in samples")
    descriptors.add_argument("--scale", type=float, default=DEFAULT_SCALE, help="square root of normalised area")

    cnn = commands.add_parser(
        "cnn",
        parents=[common],
        help="fine-tune a saved base run on N drawn frames and score it",
    )
    cnn.set_defaults(out=DEFAULT_OUT["cnn"], handler=_run_cnn)
    cnn.add_argument("--base-run", required=True, help="directory with the base run's run.json and model.pt")
    cnn.add_argument("--unfreeze-blocks", type=int, default=8, help="trailing feature blocks opened for adaptation")
    cnn.add_argument("--epochs", type=int, default=10, help="fine-tuning epochs inside one cell")
    cnn.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate inside one cell")
    cnn.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="samples per step; default min(32, N), the drawn frames at small N",
    )
    cnn.add_argument("--device", default="cpu", help="torch device (the CPU is the intended one)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    The layout check runs before a manifest is read or a model loaded, so a refused
    output path costs nothing.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        require_experiment_folder(args.out)
    except LayoutError as exc:
        parser.error(str(exc))
    if args.draws < 1:
        parser.error(f"--draws must be at least 1, got {args.draws}")
    if getattr(args, "epochs", 1) < 1:
        parser.error(f"--epochs must be at least 1, got {args.epochs}")
    if getattr(args, "lr", 1.0) <= 0:
        parser.error(f"--lr must be positive, got {args.lr}")
    if getattr(args, "batch_size", None) is not None and args.batch_size < 1:
        parser.error(f"--batch-size must be at least 1, got {args.batch_size}")

    # The sweep runs on the CPU, beside whatever else the machine is doing.
    torch.set_num_threads(2)
    try:
        return int(args.handler(args))
    except HeldOutError as error:
        print(f"refusing to adapt: {error}", file=sys.stderr)
        return 1
    except (FileNotFoundError, LayoutError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":  # pragma: no cover - module entry point
    sys.exit(main())
