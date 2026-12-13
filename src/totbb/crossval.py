"""Group k-fold cross-validation, so recipe differences of a point or two are measurable.

Single responsibility: divide the corpus into group-disjoint folds, run a trainer
once per fold, and aggregate the held-out scores.

The single split tests on a few hundred frames, so two runs must differ by about
6.6 points to be told apart, while the seed-to-seed spread of one recipe is about
1.1 points. A regularisation change is expected to move the score by 1-2 points,
which that split cannot see. Cross-validation makes every frame a test frame once,
so the same comparison rests on all of the corpus and the floor shrinks to roughly
2 points per frame.

The folds are by group, never by frame. The `session` column of the public corpus
holds a near-duplicate group id, and a frame's near-twin on the other side of a
boundary turns a test score into a memorisation score. Folds are stratified by
class and fully deterministic, so two recipes are compared on identical folds and
a difference cannot come from a different partition.

Importing this module imports no deep-learning framework: the trainer is passed in
as a callable, and the command line imports it lazily.
"""

from __future__ import annotations

import argparse
import inspect
import typing
import json
import statistics
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audit import accuracy_interval, minimum_detectable_difference
from .dataset import POSES, Record

# How far a fold's test class shares may sit from the corpus's before
# `verify_folds` refuses it. Groups are dealt by frame count, which on the 4,800-frame
# public corpus gives every fold the same class shares to within a fraction of a
# point (measured below), so a tight bound is safe. A plain round-robin on group
# counts sat up to 3.26 points off; one point still catches a broken partition,
# whose error is whole classes and not a point or two.
CLASS_SHARE_TOLERANCE = 0.01


def _describe(
    index: int,
    train: Sequence[Record],
    validation: Sequence[Record],
    test: Sequence[Record],
) -> dict[str, Any]:
    """Return the sizes of one fold's sets, in frames and in groups."""
    test_per_class = Counter(r.pose for r in test)
    return {
        "index": index,
        "train": len(train),
        "validation": len(validation),
        "test": len(test),
        "train_groups": len({r.session for r in train}),
        "validation_groups": len({r.session for r in validation}),
        "test_groups": len({r.session for r in test}),
        "test_per_class": {pose: test_per_class.get(pose, 0) for pose in POSES},
    }


@dataclass(frozen=True)
class Fold:
    """One round of cross-validation: the fold's groups are the test set.

    Has the same `train`, `validation` and `test` attributes as a `Split`, so a
    purge written for one works on the other.

    Attributes:
        index: position of the fold, 0-based.
        train: frames used to fit the model.
        validation: frames used to select a checkpoint. Never scored as a result.
        test: this fold's held-out frames.
    """

    index: int
    train: tuple[Record, ...]
    validation: tuple[Record, ...]
    test: tuple[Record, ...]

    def summary(self) -> dict[str, Any]:
        """Return set sizes in frames and groups, and the test class balance."""
        return _describe(self.index, self.train, self.validation, self.test)


def _groups_by_class(records: Sequence[Record]) -> dict[str, list[str]]:
    """Return each class's sorted group ids.

    Raises:
        ValueError: if a record has no group id, or a group id appears under more
            than one class. Grouping runs inside each class, so the second case
            means the manifest was not written by `public.py`; stratifying on it
            would put one group in two classes' folds.
    """
    owner: dict[str, str] = {}
    for record in records:
        if not record.session:
            raise ValueError(f"{record.path} has no group id in the session column")
        previous = owner.setdefault(record.session, record.pose)
        if previous != record.pose:
            raise ValueError(
                f"group {record.session!r} holds more than one class ({previous!r}, {record.pose!r}); "
                "group ids must be unique to a class"
            )

    by_class: dict[str, list[str]] = {}
    for group, pose in owner.items():
        by_class.setdefault(pose, []).append(group)
    return {pose: sorted(by_class[pose]) for pose in POSES if pose in by_class}


def _stride_pick(count: int, wanted: int) -> list[int]:
    """Return `wanted` indices spread evenly through range(count).

    Evenly strided rather than a fixed step, so the share is the requested one for
    any group count and the picks do not cluster at one end of the id list.
    """
    return [(2 * j + 1) * count // (2 * wanted) for j in range(wanted)]


def group_folds(records: Sequence[Record], k: int = 5, validation_fraction: float = 0.2) -> list[Fold]:
    """Divide records into k group-disjoint, class-stratified folds.

    Within each class, groups are dealt to the k folds largest first, each going to
    the fold that currently holds the fewest frames of that class (ties go to the
    lowest fold index). Dealing by size rather than by position matters: groups hold
    1 to 16 frames, and a plain round-robin balanced the number of groups per fold
    while leaving fold sizes anywhere from 920 to 1,004 frames and a class share up
    to 3.3 points off the corpus. For each fold, `validation_fraction` of the
    remaining groups of each class is chosen by an even stride through the sorted
    ids, and the rest is training. No randomness is involved: the same records
    always give the same folds.

    Args:
        records: every record from the manifest; `session` holds the group id.
        k: number of folds.
        validation_fraction: share of each fold's non-test groups used for
            validation, in (0, 1).

    Returns:
        k folds. Every record is a test frame in exactly one of them.

    Raises:
        ValueError: if k is below 2, `validation_fraction` is outside (0, 1), k
            exceeds the group count of the smallest class, a record has no group
            id or a group spans classes, or any set of any fold would lack a class.
    """
    if k < 2:
        raise ValueError(f"k must be at least 2, got {k}")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError(f"validation_fraction must be in (0, 1), got {validation_fraction}")

    class_groups = _groups_by_class(records)
    smallest_pose, smallest = min(((pose, len(groups)) for pose, groups in class_groups.items()), key=lambda item: item[1])
    if k > smallest:
        raise ValueError(f"k={k} exceeds the smallest class's group count ({smallest}, for {smallest_pose!r})")

    by_group: dict[str, list[Record]] = {}
    for record in records:
        by_group.setdefault(record.session, []).append(record)

    def frames(groups: list[str]) -> tuple[Record, ...]:
        selected = (record for group in groups for record in by_group[group])
        return tuple(sorted(selected, key=lambda r: (POSES.index(r.pose), str(r.path))))

    # Greedy size-balanced dealing, per class. Sorting by (-frames, id) fixes the
    # order completely, so the assignment is deterministic.
    fold_of: dict[str, int] = {}
    for groups in class_groups.values():
        load = [0] * k
        for group in sorted(groups, key=lambda g: (-len(by_group[g]), g)):
            target = min(range(k), key=lambda fold: (load[fold], fold))
            fold_of[group] = target
            load[target] += len(by_group[group])

    folds: list[Fold] = []
    for index in range(k):
        test_groups: list[str] = []
        validation_groups: list[str] = []
        train_groups: list[str] = []
        for groups in class_groups.values():
            test_groups.extend(group for group in groups if fold_of[group] == index)
            remaining = [group for group in groups if fold_of[group] != index]
            # At least one validation group per class, and at least one left to train on.
            wanted = min(max(1, round(len(remaining) * validation_fraction)), len(remaining) - 1)
            picked = set(_stride_pick(len(remaining), wanted))
            validation_groups.extend(group for position, group in enumerate(remaining) if position in picked)
            train_groups.extend(group for position, group in enumerate(remaining) if position not in picked)

        fold = Fold(index, frames(train_groups), frames(validation_groups), frames(test_groups))
        for name in ("train", "validation", "test"):
            missing = [pose for pose in class_groups if pose not in {r.pose for r in getattr(fold, name)}]
            if missing:
                raise ValueError(
                    f"fold {index} {name} set would lack {', '.join(missing)}; "
                    "lower k or add groups"
                )
        folds.append(fold)
    return folds


def verify_folds(
    folds: Sequence[Fold],
    records: Sequence[Record],
    tolerance: float = CLASS_SHARE_TOLERANCE,
) -> dict[str, Any]:
    """Check that folds are a valid cross-validation of `records`.

    Uses explicit raises rather than `assert` statements, so the checks survive
    `python -O`.

    Args:
        folds: folds as returned by `group_folds`.
        records: the records they were built from.
        tolerance: largest allowed gap between a fold's test class share and the
            corpus's, as a fraction.

    Returns:
        A report: fold count, frames, groups, test sizes, and the largest gap
        between any fold's class share and the corpus's.

    Raises:
        AssertionError: if a record is not a test frame in exactly one fold, a
            group appears in two sets of one fold, or a fold's test class share is
            more than `tolerance` from the corpus's.
    """
    tested = Counter(record for fold in folds for record in fold.test)
    if tested != Counter(records):
        raise AssertionError("every record must be a test frame in exactly one fold")

    for fold in folds:
        sets = {"train": fold.train, "validation": fold.validation, "test": fold.test}
        owner: dict[str, str] = {}
        for name, subset in sets.items():
            for group in {r.session for r in subset}:
                if owner.setdefault(group, name) != name:
                    raise AssertionError(
                        f"fold {fold.index}: group {group!r} appears in two sets ({owner[group]} and {name})"
                    )

    corpus = Counter(r.pose for r in records)
    deviation = 0.0
    for fold in folds:
        counts = Counter(r.pose for r in fold.test)
        for pose, total in corpus.items():
            gap = abs(counts.get(pose, 0) / len(fold.test) - total / len(records))
            deviation = max(deviation, gap)
            if gap > tolerance + 1e-12:
                raise AssertionError(
                    f"fold {fold.index}: {pose} share is {gap * 100:.1f} percentage points from the corpus "
                    f"(limit {tolerance * 100:.0f})"
                )

    return {
        "folds": len(folds),
        "frames": len(records),
        "groups": len({r.session for r in records}),
        "test_sizes": [len(fold.test) for fold in folds],
        "max_class_deviation": deviation,
    }


@dataclass(frozen=True)
class CVResult:
    """What a cross-validation measured.

    Attributes:
        k: number of folds.
        seeds: training seeds run on every fold.
        classes: class names, in confusion-matrix order.
        recipe: the keyword options forwarded to `fit`.
        runs: one entry per (fold, seed): fold, seed, accuracy, macro_f1.
        folds: the set sizes of each fold as actually scored, after any purge.
        accuracy_mean: mean over folds of the seed-averaged accuracy.
        accuracy_std: sample standard deviation of that fold accuracy.
        macro_f1_mean: mean over folds of the seed-averaged macro-F1.
        macro_f1_std: sample standard deviation of that fold macro-F1.
        pooled_confusion_matrix: [true][predicted] counts summed over every run.
            With several seeds each frame is counted once per seed.
        pooled_accuracy: correct over scored, from the pooled matrix.
        pooled_interval: Wilson 95% interval on the pooled accuracy.
        frames_tested: distinct frames scored, counted once however many seeds.
        groups_tested: distinct near-duplicate groups among them, the number of
            independent drawings behind the result.
    """

    k: int
    seeds: tuple[int, ...]
    classes: tuple[str, ...]
    recipe: dict[str, Any]
    runs: list[dict[str, Any]]
    folds: list[dict[str, Any]]
    accuracy_mean: float
    accuracy_std: float
    macro_f1_mean: float
    macro_f1_std: float
    pooled_confusion_matrix: tuple[tuple[int, ...], ...]
    pooled_accuracy: float
    pooled_interval: tuple[float, float]
    frames_tested: int
    groups_tested: int

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view, for `cv.json`."""
        return {
            "k": self.k,
            "seeds": list(self.seeds),
            "classes": list(self.classes),
            "recipe": self.recipe,
            "runs": self.runs,
            "folds": self.folds,
            "accuracy_mean": self.accuracy_mean,
            "accuracy_std": self.accuracy_std,
            "macro_f1_mean": self.macro_f1_mean,
            "macro_f1_std": self.macro_f1_std,
            "pooled_confusion_matrix": [list(row) for row in self.pooled_confusion_matrix],
            "pooled_accuracy": self.pooled_accuracy,
            "pooled_interval": list(self.pooled_interval),
            "frames_tested": self.frames_tested,
            "groups_tested": self.groups_tested,
        }


def cross_validate(
    records: Sequence[Record],
    fit: Callable[..., dict[str, Any]],
    k: int = 5,
    seeds: Sequence[int] = (0,),
    out_dir: str | Path | None = None,
    purge: Callable[[Fold], Fold] | None = None,
    **recipe: Any,
) -> CVResult:
    """Train and score once per (fold, seed), then aggregate.

    Runs are made folds-outermost, seeds-innermost. Each fold's seeds are averaged
    first, so the spread reported is between folds and the seed-to-seed spread of
    one recipe does not inflate it.

    The Wilson interval on the pooled accuracy treats the scored frames as
    independent. They are not: frames within a near-duplicate group are
    correlated, so the interval is optimistic, and the honest sample size is
    nearer `groups_tested` than `frames_tested`. Use it to compare, not to claim a
    tight bound.

    Args:
        records: every record from the manifest; `session` holds the group id.
        fit: the trainer, with the call shape of `totbb.train.fine_tune`:
            `fit(train, validation, test, out_dir, seed=..., **recipe)`. It must
            return a run record whose `["test"]` holds `accuracy`, `macro_f1` and
            `confusion_matrix`.
        k: number of folds.
        seeds: training seeds to run on every fold.
        out_dir: where to write `cv.json`; each run gets `fold<i>/seed<s>` beneath
            it. None writes nothing, and `fit` receives a temporary directory that
            is removed afterwards.
        purge: optional hook applied to each fold once, before any seed is fitted.
            It takes the `Fold` (or anything with `train`, `validation` and `test`
            attributes) and returns the same kind of object, for instance with
            test frames that have a near-twin in training removed. What `fit`
            receives, and what the aggregate counts, is the purged fold.
        **recipe: forwarded to `fit` as keyword arguments.

    Returns:
        A `CVResult`.

    Raises:
        ValueError: if `seeds` is empty, the folds cannot be built (see
            `group_folds`), or a run's confusion matrix does not cover exactly the
            frames it was given to score.
        AssertionError: if the folds fail `verify_folds`.
    """
    if not seeds:
        raise ValueError("seeds must name at least one seed")

    folds = group_folds(records, k)
    verify_folds(folds, records)

    runs: list[dict[str, Any]] = []
    scored_folds: list[dict[str, Any]] = []
    pooled: list[list[int]] | None = None
    tested: list[Record] = []

    for fold in folds:
        scored = purge(fold) if purge is not None else fold
        scored_folds.append(_describe(fold.index, scored.train, scored.validation, scored.test))
        tested.extend(scored.test)

        for seed in seeds:
            # A temporary directory keeps fit's checkpoint writes off the repository
            # when the caller wants no output.
            holder = (
                nullcontext(Path(out_dir) / f"fold{fold.index}" / f"seed{seed}")
                if out_dir is not None
                else tempfile.TemporaryDirectory(prefix="totbb-cv-")
            )
            with holder as target:
                record = fit(scored.train, scored.validation, scored.test, Path(target), seed=seed, **recipe)

            result = record["test"]
            matrix = result["confusion_matrix"]
            if sum(sum(row) for row in matrix) != len(scored.test):
                raise ValueError(
                    f"fold {fold.index} seed {seed}: the confusion matrix covers "
                    f"{sum(sum(row) for row in matrix)} frames but {len(scored.test)} were given to score"
                )
            if pooled is None:
                pooled = [[0] * len(row) for row in matrix]
            for true_index, row in enumerate(matrix):
                for predicted_index, count in enumerate(row):
                    pooled[true_index][predicted_index] += count

            runs.append(
                {
                    "fold": fold.index,
                    "seed": seed,
                    "accuracy": result["accuracy"],
                    "macro_f1": result["macro_f1"],
                }
            )

    assert pooled is not None  # k >= 2 and seeds is non-empty, so at least one run happened

    def per_fold(metric: str) -> list[float]:
        """Average a metric over the seeds of each fold, in fold order."""
        return [statistics.fmean(run[metric] for run in runs if run["fold"] == fold.index) for fold in folds]

    accuracy = per_fold("accuracy")
    macro_f1 = per_fold("macro_f1")

    correct = sum(pooled[i][i] for i in range(len(pooled)))
    scored_total = sum(sum(row) for row in pooled)
    pooled_accuracy = correct / scored_total
    # Seeds re-score the same frames and add no independent evidence, so the
    # interval is taken at the distinct frame count, not at frames times seeds.
    frames_tested = len(tested)
    interval = accuracy_interval(round(pooled_accuracy * frames_tested), frames_tested)

    result_record = CVResult(
        k=k,
        seeds=tuple(seeds),
        classes=tuple(POSES),
        recipe=dict(recipe),
        runs=runs,
        folds=scored_folds,
        accuracy_mean=statistics.fmean(accuracy),
        accuracy_std=statistics.stdev(accuracy),
        macro_f1_mean=statistics.fmean(macro_f1),
        macro_f1_std=statistics.stdev(macro_f1),
        pooled_confusion_matrix=tuple(tuple(row) for row in pooled),
        pooled_accuracy=pooled_accuracy,
        pooled_interval=interval,
        frames_tested=frames_tested,
        groups_tested=len({r.session for r in tested}),
    )

    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        # default=str keeps a recipe value that is not JSON (a Path, say) from losing the run.
        (Path(out_dir) / "cv.json").write_text(json.dumps(result_record.as_dict(), indent=2, default=str) + "\n")
    return result_record


def purge_fold(threshold: float = 0.85, drop: str = "heldout") -> Callable[[Fold], Fold]:
    """Build a `purge` hook for `cross_validate` from the near-twin purge.

    A fold has no adaptation pool, so it is wrapped in a split with an empty pool,
    purged, and unwrapped again. Imported lazily so this module stays light.

    Args:
        threshold: nearest-training IoU at or above which a frame is a twin.
        drop: `"heldout"` removes twins from validation and test; `"train"` removes
            them from training instead and keeps the scored frames intact.

    Returns:
        A function mapping a fold to its purged copy.
    """

    def hook(fold: Fold) -> Fold:
        from .dataset import Split
        from .purge import purge_split

        wrapped = Split(train=fold.train, validation=fold.validation, adaptation_pool=(), test=fold.test)
        purged, _ = purge_split(wrapped, threshold=threshold, drop=drop)
        return Fold(fold.index, purged.train, purged.validation, purged.test)

    return hook


def format_folds(folds: Sequence[Fold], records: Sequence[Record]) -> str:
    """Render fold sizes and class balance, for a dry run."""
    corpus = Counter(r.pose for r in records)
    groups = len({r.session for r in records})
    lines = [
        f"corpus: {len(records)} frames, {groups} groups, {len(folds)} folds",
        "corpus class shares: " + "  ".join(f"{pose}={corpus[pose] / len(records):.3f}" for pose in POSES if pose in corpus),
        "",
    ]
    for fold in folds:
        info = fold.summary()
        balance = "  ".join(f"{pose}={info['test_per_class'][pose]}" for pose in POSES)
        lines.append(
            f"fold {fold.index}: train {info['train']:5d} ({info['train_groups']} groups)  "
            f"validation {info['validation']:4d} ({info['validation_groups']})  "
            f"test {info['test']:4d} ({info['test_groups']})  test per class: {balance}"
        )
    lines.append("")
    lines.append(
        f"smallest distinguishable gap between two recipes, p=0.5: {minimum_detectable_difference(len(records)):.3f} "
        f"counting every frame, {minimum_detectable_difference(groups):.3f} counting every group"
    )
    return "\n".join(lines)


def format_result(result: CVResult) -> str:
    """Render a cross-validation result for a terminal."""
    low, high = result.pooled_interval
    return "\n".join(
        [
            f"folds {result.k}  seeds {list(result.seeds)}  frames tested {result.frames_tested}  "
            f"groups tested {result.groups_tested}",
            f"accuracy  {result.accuracy_mean:.4f} +/- {result.accuracy_std:.4f} (mean, sample std over folds)",
            f"macro-F1  {result.macro_f1_mean:.4f} +/- {result.macro_f1_std:.4f}",
            f"pooled accuracy {result.pooled_accuracy:.4f}  Wilson 95% {low:.4f}..{high:.4f} "
            "(optimistic: frames within a group are correlated)",
        ]
    )


def _recipe_parser(fit: Callable[..., Any], reserved: set[str]) -> argparse.ArgumentParser:
    """Build a parser for the options `fit` accepts, read from its signature.

    Only parameters with a bool, int, float or str default become flags, and each
    flag defaults to "not given", so a recipe option reaches `fit` only when the
    user types it and `fit`'s own defaults stay authoritative. A parameter that
    defaults to None (an optional setting such as `head_dropout: float | None`)
    takes its type from the annotation, because its default says nothing; without
    that such an option silently has no flag and a sweep crashes on the first run
    that uses it.
    """
    parser = argparse.ArgumentParser(add_help=False)
    try:
        hints = typing.get_type_hints(fit)
    except Exception:  # an unresolvable annotation must not take the CLI down
        hints = {}
    for name, parameter in inspect.signature(fit).parameters.items():
        if name in reserved or parameter.default is inspect.Parameter.empty:
            continue
        flag = "--" + name.replace("_", "-")
        kind = type(parameter.default)
        if parameter.default is None:
            concrete = [arg for arg in typing.get_args(hints.get(name)) if arg is not type(None)]
            kind = concrete[0] if len(concrete) == 1 else type(None)
        if kind is bool:
            parser.add_argument(flag, dest=name, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
        elif kind in (int, float, str):
            parser.add_argument(flag, dest=name, type=kind, default=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Usage:
        python -m totbb.crossval --manifest captures/manifest.csv --k 5 --seeds 0 \\
            --out runs/cv-<name> --device cuda [--label-smoothing 0.1 ...]
        python -m totbb.crossval --manifest captures/manifest.csv --dry-run

    Recipe options such as `--stage2-epochs` are read from the signature of
    `totbb.train.fine_tune`, so only options it accepts exist, and they are
    forwarded as keyword arguments. They are therefore not listed in `--help`,
    which must not import torch. A dry run never imports the trainer and ignores
    them.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(
        description="Group k-fold cross-validation of the fine-tuning recipe.",
        epilog="Any other option that fine_tune accepts (see its signature) is forwarded to it.",
    )
    parser.add_argument("--manifest", default="captures/manifest.csv", help="capture manifest")
    parser.add_argument("--k", type=int, default=5, help="number of folds")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="training seeds run on every fold")
    parser.add_argument("--out", default=None, help="output directory; required unless --dry-run")
    parser.add_argument("--device", default="cpu", help="torch device string")
    parser.add_argument("--dry-run", action="store_true", help="print fold sizes and class balance, train nothing")
    parser.add_argument("--purge", type=float, default=0.0, help="drop near-twins at or above this IoU (0 = off)")
    parser.add_argument("--purge-drop", choices=("heldout", "train"), default="heldout")
    args, rest = parser.parse_known_args(argv)

    if args.out is None and not args.dry_run:
        parser.error("--out is required unless --dry-run")

    from .dataset import read_manifest

    records = read_manifest(args.manifest)
    folds = group_folds(records, args.k)
    print(format_folds(folds, records))
    print("\nverified:", json.dumps(verify_folds(folds, records)))
    if args.dry_run:
        return 0

    # Imported here and nowhere else, so the rest of the module needs no torch.
    from .train import fine_tune

    reserved = {"train_records", "val_records", "test_records", "out_dir", "seed", "device"}
    recipe_args = _recipe_parser(fine_tune, reserved).parse_args(rest)
    recipe = vars(recipe_args)
    if "device" in inspect.signature(fine_tune).parameters:
        recipe["device"] = args.device

    hook = purge_fold(args.purge, args.purge_drop) if args.purge > 0 else None
    result = cross_validate(
        records, fine_tune, k=args.k, seeds=args.seeds, out_dir=args.out, purge=hook, **recipe
    )
    print()
    print(format_result(result))
    print(f"cv record: {Path(args.out) / 'cv.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
