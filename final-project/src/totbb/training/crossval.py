"""Group k-fold cross-validation, so recipe differences of a point or two are measurable.

Single responsibility: divide the dataset into group-disjoint folds, run a trainer
once per fold, and aggregate the held-out scores.

The single split tests on a few hundred frames, so two runs must differ by about
6.6 points to be told apart, while the seed-to-seed spread of one recipe is about
1.1 points. A regularisation change is expected to move the score by 1-2 points,
which that split cannot see. Cross-validation makes every frame a test frame once,
so the same comparison rests on all of the dataset and the floor shrinks to roughly
2 points per frame.

The folds are by group, never by frame. The `session` column of the public dataset
holds a near-duplicate group id, and a frame's near-twin on the other side of a
boundary turns a test score into a memorisation score. Folds are stratified by
class and fully deterministic, so two recipes are compared on identical folds and
a difference cannot come from a different partition.

Importing this module imports no deep-learning framework: the trainer is passed in
as a callable, and the command line imports it lazily.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import inspect
import json
import os
import statistics
import tempfile
import typing
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...data.audit import accuracy_interval, minimum_detectable_difference
from ...data.dataset import POSES, Record
from .layout import LayoutError, require_experiment_folder

# How far a fold's test class shares may sit from the dataset's before
# `verify_folds` refuses it. Groups are dealt by frame count, which on the 4,800-frame
# public dataset gives every fold the same class shares to within a fraction of a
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
    to 3.3 points off the dataset. For each fold, `validation_fraction` of the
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
    smallest_pose, smallest = min(
        ((pose, len(groups)) for pose, groups in class_groups.items()), key=lambda item: item[1]
    )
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
                raise ValueError(f"fold {index} {name} set would lack {', '.join(missing)}; lower k or add groups")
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
            dataset's, as a fraction.

    Returns:
        A report: fold count, frames, groups, test sizes, and the largest gap
        between any fold's class share and the dataset's.

    Raises:
        AssertionError: if a record is not a test frame in exactly one fold, a
            group appears in two sets of one fold, or a fold's test class share is
            more than `tolerance` from the dataset's.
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

    dataset = Counter(r.pose for r in records)
    deviation = 0.0
    for fold in folds:
        counts = Counter(r.pose for r in fold.test)
        for pose, total in dataset.items():
            gap = abs(counts.get(pose, 0) / len(fold.test) - total / len(records))
            deviation = max(deviation, gap)
            if gap > tolerance + 1e-12:
                raise AssertionError(
                    f"fold {fold.index}: {pose} share is {gap * 100:.1f} percentage points from the dataset "
                    f"(limit {tolerance * 100:.0f})"
                )

    return {
        "folds": len(folds),
        "frames": len(records),
        "groups": len({r.session for r in records}),
        "test_sizes": [len(fold.test) for fold in folds],
        "max_class_deviation": deviation,
    }


def class_share_deviation(test_sets: Sequence[Sequence[Record]], records: Sequence[Record]) -> float:
    """Return the largest gap between any test set's class share and the dataset's.

    Same measure as `verify_folds`, usable on purged test sets. A set with no
    frames counts as a gap of the full dataset share.
    """
    dataset = Counter(r.pose for r in records)
    deviation = 0.0
    for test in test_sets:
        counts = Counter(r.pose for r in test)
        for pose, total in dataset.items():
            share = counts.get(pose, 0) / len(test) if len(test) else 0.0
            deviation = max(deviation, abs(share - total / len(records)))
    return deviation


def verify_purged_fold(original: Any, purged: Any) -> None:
    """Check that a purge hook only removed frames from a verified fold.

    A hook may drop frames. It must never move one between sets or add one, and
    what remains must still be a usable fold, so a purge cannot quietly turn a
    verified partition into an unverified one.

    Args:
        original: the fold as `group_folds` dealt it (has `index`, `train`,
            `validation`, `test`).
        purged: what the hook returned.

    Raises:
        ValueError: naming the fold index and the reason, if a purged set holds a
            record that its same-named original set does not (or more copies of
            it), a record is in two sets, a group id is in two sets, or a class is
            absent from a set.
    """
    index = original.index
    names = ("train", "validation", "test")

    for name in names:
        original_counts = Counter(getattr(original, name))
        for record, count in Counter(getattr(purged, name)).items():
            if count > original_counts.get(record, 0):
                raise ValueError(
                    f"fold {index}: the purge put {record.path} in {name}, which the original {name} set "
                    "does not hold (or holds fewer times); a purge may remove frames, never move or add one"
                )

    owner_of_record: dict[Record, str] = {}
    owner_of_group: dict[str, str] = {}
    for name in names:
        for record in getattr(purged, name):
            if owner_of_record.setdefault(record, name) != name:
                raise ValueError(f"fold {index}: {record.path} is in both {owner_of_record[record]} and {name}")
        for group in {r.session for r in getattr(purged, name)}:
            if owner_of_group.setdefault(group, name) != name:
                raise ValueError(f"fold {index}: group {group!r} is in both {owner_of_group[group]} and {name}")

    for name in names:
        present = {r.pose for r in getattr(purged, name)}
        missing = [pose for pose in POSES if pose not in present]
        if missing:
            raise ValueError(f"fold {index}: the purged {name} set has no frame of {', '.join(missing)}")


def macro_f1(matrix: Sequence[Sequence[int]]) -> float:
    """Return macro-averaged F1 from a confusion matrix (true by predicted).

    Defined exactly as `totbb.training.train.macro_f1`: unweighted over the classes, and a
    class with no true and no predicted frames is skipped. Repeated here so this
    module needs no deep-learning framework, and checked against the trainer's by a test.
    """
    scores = []
    for index in range(len(matrix)):
        true_positive = matrix[index][index]
        predicted = sum(row[index] for row in matrix)
        actual = sum(matrix[index])
        if actual == 0 and predicted == 0:
            continue
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return sum(scores) / len(scores) if scores else 0.0


def _effective_recipe(fit: Callable[..., Any], recipe: dict[str, Any]) -> dict[str, Any]:
    """Return `fit`'s JSON-serialisable parameter defaults, overridden by the explicit recipe.

    `seed` is left out: `cross_validate` supplies it on every run. An unreadable
    signature gives only the explicit recipe.
    """
    defaults: dict[str, Any] = {}
    try:
        parameters = inspect.signature(fit).parameters.items()
    except (TypeError, ValueError):
        parameters = ()
    for name, parameter in parameters:
        if name == "seed" or parameter.default is inspect.Parameter.empty:
            continue
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        try:
            json.dumps(parameter.default)
        except (TypeError, ValueError):
            continue
        defaults[name] = parameter.default
    return {**defaults, **recipe}


FINGERPRINT_FILE = "fingerprint.json"

# The trainer records accuracy and macro-F1 rounded to 4 decimals, so a correct report can sit
# up to 5e-5 from the value recomputed from the confusion matrix. 1e-4 admits that rounding and
# nothing a trainer could get wrong by accident: a real disagreement is a frame or more, which
# is at least 1/960 on a fold.
REPORT_ROUNDING = 1e-4


def _digest(value: Any) -> str:
    """Return the SHA-256 of `value` as canonical JSON (sorted keys, no spaces)."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _run_fingerprint(
    effective_recipe: dict[str, Any],
    seed: int,
    purge_settings: dict[str, Any] | None,
    scored: Any,
    fold_index: int,
) -> dict[str, Any]:
    """Return what a run was made from: an overall digest and one digest per part.

    The parts let a refusal say what differs. The overall digest is over all of
    them: the effective recipe, the seed, the purge settings, the fold index, and
    the ordered path, label and group of every record in the purged fold's train,
    validation and test sets.
    """

    def rows(records: Sequence[Record]) -> list[list[Any]]:
        return [[str(r.path), r.label, r.session] for r in records]

    parts = {
        "recipe": effective_recipe,
        "seed": seed,
        "purge": purge_settings,
        "fold": fold_index,
        "train": rows(scored.train),
        "validation": rows(scored.validation),
        "test": rows(scored.test),
    }
    return {"sha256": _digest(parts), "parts": {name: _digest(value) for name, value in parts.items()}}


def _write_fingerprint(run_dir: Path, fingerprint: dict[str, Any]) -> None:
    """Write `fingerprint.json` atomically: a temporary file, then `os.replace`."""
    run_dir.mkdir(parents=True, exist_ok=True)  # a trainer that wrote nothing leaves no directory
    temporary = run_dir / (FINGERPRINT_FILE + ".tmp")
    temporary.write_text(json.dumps(fingerprint, indent=2) + "\n")
    os.replace(temporary, run_dir / FINGERPRINT_FILE)


def _reusable_record(run_dir: Path, fingerprint: dict[str, Any], fold_index: int, seed: int) -> dict[str, Any] | None:
    """Return the stored run record if it may be reused, None if the run is absent.

    Raises:
        ValueError: naming the fold and seed, if `run.json` exists without a
            fingerprint that matches. Nothing is ever re-run over it or spliced in.
    """
    run_file = run_dir / "run.json"
    if not run_file.exists():
        return None
    where = f"fold {fold_index} seed {seed}: {run_dir}"
    advice = "delete that directory, or run without --resume"
    stored_file = run_dir / FINGERPRINT_FILE
    if not stored_file.exists():
        raise ValueError(f"{where} holds run.json but no {FINGERPRINT_FILE}, so it may be unfinished; {advice}")
    try:
        stored = json.loads(stored_file.read_text())
        stored_parts = stored["parts"]
        matches = stored["sha256"] == fingerprint["sha256"]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{where} has an unreadable {FINGERPRINT_FILE} ({error!r}); {advice}") from None
    if not matches:
        differs = [
            name
            for name, value in fingerprint["parts"].items()
            if not isinstance(stored_parts, dict) or stored_parts.get(name) != value
        ]
        raise ValueError(
            f"{where} was made from different inputs; what differs: "
            f"{', '.join(differs) or 'the fingerprint itself'}; {advice}"
        )
    try:
        record = json.loads(run_file.read_text())
    except ValueError as error:
        raise ValueError(f"{where} has an unreadable run.json ({error}); {advice}") from None
    if not isinstance(record, dict):
        raise ValueError(f"{where} has a run.json that is not a JSON object; {advice}")
    return record


@dataclass(frozen=True)
class CVResult:
    """What a cross-validation measured.

    Attributes:
        k: number of folds.
        seeds: training seeds run on every fold.
        classes: class names, in confusion-matrix order.
        recipe: the keyword options forwarded to `fit`.
        runs: one entry per (fold, seed): fold, seed, accuracy, macro_f1.
        folds: the set sizes of each fold as actually scored, after any purge,
            with `scored_per_class` (train, validation and test frame counts per class).
        accuracy_mean: mean over folds of the seed-averaged accuracy.
        accuracy_std: sample standard deviation of that fold accuracy.
        macro_f1_mean: mean over folds of the seed-averaged macro-F1.
        macro_f1_std: sample standard deviation of that fold macro-F1.
        pooled_confusion_matrix: [true][predicted] counts summed over every run.
            With several seeds each frame is counted once per seed.
        pooled_accuracy: correct over scored, from the pooled matrix.
        pooled_interval: Wilson 95% interval for the seed-averaged accuracy over
            the DISTINCT scored frames. Its sample size is `frames_tested`, and its
            numerator is the expected count correct, round(pooled_accuracy *
            frames_tested), not the pooled count over seeds. Frames within a
            near-duplicate group are correlated, so the interval is optimistic.
        frames_tested: distinct frames scored, counted once however many seeds.
        groups_tested: distinct near-duplicate groups among them, the number of
            independent drawings behind the result.
        purge: the settings of the purge hook that was applied (`threshold`,
            `drop`), or None when there was none or it carries no `settings`.
        effective_recipe: what `fit` actually ran with: its JSON-serialisable
            parameter defaults, overridden by `recipe`. `recipe` alone holds only
            what was passed explicitly.
        reused: [fold, seed] pairs whose stored run was reused by `resume=True` in
            this invocation. Every other pair in `runs` was trained in it.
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
    purge: dict[str, Any] | None
    effective_recipe: dict[str, Any]
    reused: list[list[int]] = field(default_factory=list)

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
            "purge": self.purge,
            "effective_recipe": self.effective_recipe,
            "reused": [list(pair) for pair in self.reused],
        }


def cross_validate(
    records: Sequence[Record],
    fit: Callable[..., dict[str, Any]],
    k: int = 5,
    seeds: Sequence[int] = (0,),
    out_dir: str | Path | None = None,
    purge: Callable[[Fold], Fold] | None = None,
    *,
    resume: bool = False,
    **recipe: Any,
) -> CVResult:
    """Train and score once per (fold, seed), then aggregate.

    Runs are made folds-outermost, seeds-innermost. Each fold's seeds are averaged
    first, so the spread reported is between folds and the seed-to-seed spread of
    one recipe does not inflate it.

    The Wilson interval is for the seed-averaged accuracy over the DISTINCT scored
    frames: its sample size is `frames_tested` however many seeds ran, and its
    numerator is the expected count correct, round(pooled_accuracy *
    frames_tested), not the pooled count over seeds. It treats the frames as
    independent. They are not: frames within a near-duplicate group are
    correlated, so the interval is optimistic, and the honest sample size is
    nearer `groups_tested` than `frames_tested`. Use it to compare, not to claim a
    tight bound.

    Every run's accuracy and macro-F1 are recomputed from its confusion matrix and
    those values are used; a trainer whose own report differs by more than REPORT_ROUNDING
    is refused.

    Args:
        records: every record from the manifest; `session` holds the group id.
        fit: the trainer, with the call shape of `totbb.training.train.fine_tune`:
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
            receives, and what the aggregate counts, is the purged fold. It is
            verified again (`verify_purged_fold`): it may only remove frames. A hook
            with a `settings` dict (as `purge_fold` returns) has it recorded.
        resume: reuse the stored run of any (fold, seed) whose `run.json` sits in
            `out_dir/fold<i>/seed<s>`, but only when its `fingerprint.json` matches
            what this call would run (see `_run_fingerprint`). A directory with
            `run.json` and a missing or different fingerprint is refused, never
            re-run and never spliced in; one with neither file is simply run. A
            reused record is validated exactly like a fresh one. The fingerprint is
            written last, after the run passed validation, on every run that has an
            `out_dir` (resume or not), and an old one is removed before `fit` runs.
            Needs `out_dir`.
        **recipe: forwarded to `fit` as keyword arguments.

    Returns:
        A `CVResult`. Its `reused` lists the [fold, seed] pairs taken from disk.

    Raises:
        ValueError: if `seeds` is empty or repeats a seed, the folds cannot be
            built (see `group_folds`), a purged fold is invalid, a frame is scored
            in two folds, a run's confusion matrix is not square with one side per
            class or does not cover exactly the frames it was given to score, or a
            run's reported accuracy or macro-F1 disagrees with its matrix; or, with
            `resume`, there is no `out_dir` or a stored run is not reusable.
        AssertionError: if the folds fail `verify_folds`.
    """
    if out_dir is not None:
        require_experiment_folder(out_dir)
    if not seeds:
        raise ValueError("seeds must name at least one seed")
    if len(set(seeds)) != len(seeds):
        repeated = sorted(seed for seed, count in Counter(seeds).items() if count > 1)
        raise ValueError(f"seeds contains duplicate seeds {repeated}; a repeated seed is not an independent run")

    if resume and out_dir is None:
        raise ValueError("resume needs an out_dir to look for earlier runs in")

    folds = group_folds(records, k)
    verify_folds(folds, records)

    effective = _effective_recipe(fit, recipe)
    purge_settings = dict(getattr(purge, "settings", None) or {}) or None
    reused: list[list[int]] = []
    runs: list[dict[str, Any]] = []
    scored_folds: list[dict[str, Any]] = []
    pooled: list[list[int]] | None = None
    tested: list[Record] = []
    side: int | None = None

    for fold in folds:
        scored = purge(fold) if purge is not None else fold
        if purge is not None:
            verify_purged_fold(fold, scored)
        info = _describe(fold.index, scored.train, scored.validation, scored.test)
        info["scored_per_class"] = {
            name: {pose: sum(1 for r in getattr(scored, name) if r.pose == pose) for pose in POSES}
            for name in ("train", "validation", "test")
        }
        scored_folds.append(info)
        tested.extend(scored.test)

        for seed in seeds:
            run_dir = Path(out_dir) / f"fold{fold.index}" / f"seed{seed}" if out_dir is not None else None
            fingerprint = _run_fingerprint(effective, seed, purge_settings, scored, fold.index)
            record = (
                _reusable_record(run_dir, fingerprint, fold.index, seed) if resume and run_dir is not None else None
            )
            if record is not None:
                reused.append([fold.index, seed])
            else:
                if run_dir is not None:
                    # fit is about to replace run.json. A fingerprint left from the old run
                    # must not vouch for a half-written new one if this run is killed.
                    (run_dir / FINGERPRINT_FILE).unlink(missing_ok=True)
                # A temporary directory keeps fit's checkpoint writes off the repository
                # when the caller wants no output.
                holder = (
                    nullcontext(run_dir) if run_dir is not None else tempfile.TemporaryDirectory(prefix="totbb-cv-")
                )
                with holder as target:
                    record = fit(scored.train, scored.validation, scored.test, Path(target), seed=seed, **recipe)

            result = record["test"]
            matrix = result["confusion_matrix"]
            if len(matrix) != len(POSES) or any(len(row) != len(POSES) for row in matrix):
                raise ValueError(
                    f"fold {fold.index} seed {seed}: the confusion matrix must be square with one side per class "
                    f"({len(POSES)}), got {len(matrix)} rows of lengths {sorted({len(row) for row in matrix})}"
                )
            if side is None:
                side = len(matrix)
            elif len(matrix) != side:
                raise ValueError(
                    f"fold {fold.index} seed {seed}: the matrix side {len(matrix)} differs from the first run's {side}"
                )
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

            # The headline numbers are recomputed from the matrix that was checked
            # above; the fit's own report may only agree with them.
            accuracy_value = sum(matrix[i][i] for i in range(len(matrix))) / len(scored.test)
            f1_value = macro_f1(matrix)
            for label, key, recomputed in (
                ("accuracy", "accuracy", accuracy_value),
                ("macro-F1", "macro_f1", f1_value),
            ):
                reported = result.get(key)
                if reported is not None and abs(reported - recomputed) > REPORT_ROUNDING:
                    raise ValueError(
                        f"fold {fold.index} seed {seed}: reported {label} {reported!r} but the confusion matrix "
                        f"gives {recomputed!r}"
                    )

            runs.append({"fold": fold.index, "seed": seed, "accuracy": accuracy_value, "macro_f1": f1_value})

            # Last, and only for a run that passed every check above, so a run killed
            # or refused before this point is never mistaken for a finished one.
            if run_dir is not None and [fold.index, seed] not in reused:
                _write_fingerprint(run_dir, fingerprint)

    assert pooled is not None  # k >= 2 and seeds is non-empty, so at least one run happened

    def per_fold(metric: str) -> list[float]:
        """Average a metric over the seeds of each fold, in fold order."""
        return [statistics.fmean(run[metric] for run in runs if run["fold"] == fold.index) for fold in folds]

    accuracy = per_fold("accuracy")
    f1_by_fold = per_fold("macro_f1")

    correct = sum(pooled[i][i] for i in range(len(pooled)))
    scored_total = sum(sum(row) for row in pooled)
    pooled_accuracy = correct / scored_total
    # Seeds re-score the same frames and add no independent evidence, so the
    # interval is taken at the distinct frame count, not at frames times seeds.
    scored_count = Counter(tested)
    twice = [record.path for record, count in scored_count.items() if count > 1]
    if twice:
        raise ValueError(f"{len(twice)} frame(s) are scored in more than one fold, first {twice[0]}")
    frames_tested = len(scored_count)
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
        macro_f1_mean=statistics.fmean(f1_by_fold),
        macro_f1_std=statistics.stdev(f1_by_fold),
        pooled_confusion_matrix=tuple(tuple(row) for row in pooled),
        pooled_accuracy=pooled_accuracy,
        pooled_interval=interval,
        frames_tested=frames_tested,
        groups_tested=len({r.session for r in tested}),
        purge=purge_settings,
        effective_recipe=effective,
        reused=reused,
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
        from ...data.dataset import Split
        from ...data.purge import purge_split

        wrapped = Split(train=fold.train, validation=fold.validation, adaptation_pool=(), test=fold.test)
        purged, _ = purge_split(wrapped, threshold=threshold, drop=drop)
        return Fold(fold.index, purged.train, purged.validation, purged.test)

    # Read by `cross_validate`, so cv.json records what was purged.
    hook.settings = {"threshold": threshold, "drop": drop}  # type: ignore[attr-defined]
    return hook


def format_folds(folds: Sequence[Fold], records: Sequence[Record]) -> str:
    """Render fold sizes and class balance, for a dry run."""
    dataset = Counter(r.pose for r in records)
    groups = len({r.session for r in records})
    lines = [
        f"dataset: {len(records)} frames, {groups} groups, {len(folds)} folds",
        "dataset class shares: "
        + "  ".join(f"{pose}={dataset[pose] / len(records):.3f}" for pose in POSES if pose in dataset),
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
    purge = f"purge {result.purge}" if result.purge else "no purge"
    fold_lines = []
    for info in result.folds:
        balance = "  ".join(f"{pose}={info['scored_per_class']['test'][pose]}" for pose in POSES)
        fold_lines.append(
            f"fold {info['index']}: scored train {info['train']:5d}  validation {info['validation']:4d}  "
            f"test {info['test']:4d}  test per class: {balance}"
        )
    return "\n".join(
        [
            f"folds {result.k}  seeds {list(result.seeds)}  frames tested {result.frames_tested}  "
            f"groups tested {result.groups_tested}  ({purge}; sizes below are as scored, after the purge)",
            *fold_lines,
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
        python -m totbb.training.crossval --manifest captures/manifest.csv --k 5 --seeds 0 \\
            --out runs/<experiment>/cv-<name> --device cuda [--resume] [--label-smoothing 0.1 ...]
        python -m totbb.training.crossval --manifest captures/manifest.csv --dry-run

    Recipe options such as `--stage2-epochs` are read from the signature of
    `totbb.training.train.fine_tune`, so only options it accepts exist, and they are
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
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse finished runs under --out whose fingerprint matches; refuse any that does not match",
    )
    args, rest = parser.parse_known_args(argv)

    if args.out is None and not args.dry_run:
        parser.error("--out is required unless --dry-run")
    if args.out is not None:
        try:
            require_experiment_folder(args.out)
        except LayoutError as exc:
            parser.error(str(exc))
    if not 0.0 <= args.purge <= 1.0:
        parser.error(f"--purge must be between 0 and 1 (0 = off), got {args.purge}")

    from ...data.dataset import read_manifest

    records = read_manifest(args.manifest)
    folds = group_folds(records, args.k)
    print(format_folds(folds, records))
    print("\nverified:", json.dumps(verify_folds(folds, records)))
    if args.purge > 0:
        # The gate above ran on the un-purged folds. The purge removes frames from
        # the held-out sets, so what is scored is smaller and less balanced.
        hook = purge_fold(args.purge, args.purge_drop)
        purged = []
        for fold in folds:
            scored = hook(fold)
            verify_purged_fold(fold, scored)
            purged.append(scored)
        print(f"\nafter purge at IoU >= {args.purge} (drop={args.purge_drop}) - informational, not gated:")
        for original, scored in zip(folds, purged, strict=True):
            balance = "  ".join(f"{pose}={sum(1 for r in scored.test if r.pose == pose)}" for pose in POSES)
            print(
                f"fold {original.index}: train {len(scored.train):5d}  validation {len(scored.validation):4d}  "
                f"test {len(scored.test):4d} (was {len(original.test)})  test per class: {balance}"
            )
        print(
            "after purge max class-share deviation of the test sets "
            f"(informational; expected to exceed the pre-purge gate): "
            f"{class_share_deviation([f.test for f in purged], records):.4f}"
        )
    if args.dry_run:
        return 0
    assert args.out is not None  # parser.error above refuses a missing --out unless --dry-run

    # Imported here and nowhere else, so the rest of the module needs no torch.
    from .train import MaskCache, fine_tune

    # Every fold re-reads the same masks, so one cache serves the whole run. It holds
    # decoded, un-augmented pixels only; augmentation still draws fresh every epoch.
    # Bound with functools.partial so `fit` keeps the call shape `cross_validate` expects,
    # and the cache object stays out of the recorded recipe (it is not JSON).
    fit = functools.partial(fine_tune, mask_cache=MaskCache())

    reserved = {"train_records", "val_records", "test_records", "out_dir", "seed", "device"}
    recipe_args = _recipe_parser(fine_tune, reserved).parse_args(rest)
    recipe = vars(recipe_args)
    if "device" in inspect.signature(fine_tune).parameters:
        recipe["device"] = args.device

    hook = purge_fold(args.purge, args.purge_drop) if args.purge > 0 else None
    result = cross_validate(
        records, fit, k=args.k, seeds=args.seeds, out_dir=args.out, purge=hook, resume=args.resume, **recipe
    )
    for fold_index, seed in result.reused:
        print(f"reused fold {fold_index} seed {seed} from {Path(args.out) / f'fold{fold_index}' / f'seed{seed}'}")
    print()
    print(format_result(result))
    print(f"cv record: {Path(args.out) / 'cv.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
