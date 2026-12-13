"""Tests for group k-fold cross-validation.

Everything here runs on synthetic records and a fake `fit`: no torch, no GPU, no
images. The arithmetic of the aggregate is pinned against a hand-computed example,
because those numbers are what a report will quote.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from totbb.audit import accuracy_interval
from totbb.crossval import Fold, cross_validate, group_folds, verify_folds
from totbb.dataset import POSES, Record


def make_records(groups_per_class: int | dict[str, int] = 10, frames_per_group: int = 1) -> list[Record]:
    """Build records whose `session` is a per-class near-duplicate group id.

    Ids are numbered per class in scan order, as the public corpus numbers them.
    A dict gives each pose its own group count.
    """
    counts = groups_per_class if isinstance(groups_per_class, dict) else {pose: groups_per_class for pose in POSES}
    records: list[Record] = []
    group = 0
    for pose, count in counts.items():
        for _ in range(count):
            for frame in range(frames_per_group):
                records.append(Record(Path(f"{pose}-g{group:06d}-{frame}.png"), "public", f"g{group:06d}", pose, frame))
            group += 1
    return records


def groups_of(records) -> set[str]:
    return {r.session for r in records}


def scripted_fit(wrong_by_call: list[int], f1_by_call: list[float]):
    """Return a fake `fit` that misclassifies a scripted number of test frames.

    Calls are consumed in order, so the script also pins the documented order:
    folds outermost, seeds innermost.
    """
    calls: list[dict] = []

    def fit(train, validation, test, out_dir, seed=0, **recipe):
        call = len(calls)
        calls.append({"train": train, "validation": validation, "test": test, "out_dir": out_dir, "seed": seed, "recipe": recipe})
        matrix = [[0] * len(POSES) for _ in range(len(POSES))]
        for position, record in enumerate(test):
            predicted = (record.label + 1) % len(POSES) if position < wrong_by_call[call] else record.label
            matrix[record.label][predicted] += 1
        correct = sum(matrix[i][i] for i in range(len(POSES)))
        return {"test": {"accuracy": correct / len(test), "macro_f1": f1_by_call[call], "confusion_matrix": matrix}}

    fit.calls = calls
    return fit


# --- group_folds -----------------------------------------------------------------


def test_every_record_is_a_test_frame_exactly_once():
    records = make_records(groups_per_class=10, frames_per_group=3)

    folds = group_folds(records, k=5)

    tested = Counter(r for fold in folds for r in fold.test)
    assert tested == Counter(records)


def test_groups_are_disjoint_within_and_across_folds():
    records = make_records(groups_per_class=10, frames_per_group=3)

    folds = group_folds(records, k=5)

    test_groups = [groups_of(fold.test) for fold in folds]
    assert sum(len(g) for g in test_groups) == len(groups_of(records))
    assert set().union(*test_groups) == groups_of(records)
    for fold in folds:
        sets = [groups_of(fold.train), groups_of(fold.validation), groups_of(fold.test)]
        assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
        assert len(fold.train) + len(fold.validation) + len(fold.test) == len(records)


def test_every_class_contributes_a_fifth_of_its_groups_to_each_test_fold():
    records = make_records(groups_per_class=10)

    folds = group_folds(records, k=5)

    for fold in folds:
        assert Counter(r.pose for r in fold.test) == {pose: 2 for pose in POSES}
        for subset in (fold.train, fold.validation):
            assert set(r.pose for r in subset) == set(POSES)


def test_validation_is_the_requested_share_of_the_remaining_groups():
    records = make_records(groups_per_class=25)

    folds = group_folds(records, k=5, validation_fraction=0.2)

    # 25 groups per class, 5 held out for test, 20 remain, 20% of 20 is 4.
    for fold in folds:
        assert Counter(r.pose for r in fold.validation) == {pose: 4 for pose in POSES}


def test_uneven_classes_stay_proportional():
    records = make_records({"standing": 10, "sitting": 10, "bending": 20, "lying": 20})

    folds = group_folds(records, k=5)

    for fold in folds:
        counts = Counter(r.pose for r in fold.test)
        assert counts["standing"] == counts["sitting"] == 2
        assert counts["bending"] == counts["lying"] == 4


def test_folds_are_deterministic():
    records = make_records(groups_per_class=10, frames_per_group=2)

    assert group_folds(records, k=5) == group_folds(list(reversed(records)), k=5)
    assert group_folds(records, k=5) == group_folds(records, k=5)


def test_fold_index_and_summary():
    records = make_records(groups_per_class=10)

    fold = group_folds(records, k=5)[3]

    assert fold.index == 3
    summary = fold.summary()
    assert summary["index"] == 3
    assert summary["train"] == len(fold.train)
    assert summary["validation"] == len(fold.validation)
    assert summary["test"] == len(fold.test)
    assert summary["test_groups"] == len(groups_of(fold.test))
    assert summary["test_per_class"] == {pose: 2 for pose in POSES}


def test_fold_is_frozen():
    fold = group_folds(make_records(), k=5)[0]

    with pytest.raises(Exception):
        fold.index = 9  # type: ignore[misc]


def test_k_below_two_is_refused():
    with pytest.raises(ValueError, match="k must be at least 2"):
        group_folds(make_records(), k=1)


def test_k_above_the_smallest_class_group_count_is_refused():
    records = make_records({"standing": 10, "sitting": 10, "bending": 10, "lying": 7})

    with pytest.raises(ValueError, match="smallest class"):
        group_folds(records, k=8)


def test_a_set_that_would_lack_a_class_is_refused():
    # Two groups per class and k=2 leaves one group per class outside the test fold,
    # which cannot be split into both a training and a validation set.
    with pytest.raises(ValueError, match="lack"):
        group_folds(make_records(groups_per_class=2), k=2)


def test_a_group_spanning_two_classes_is_refused():
    records = make_records(groups_per_class=10)
    records[0] = replace(records[0], session=records[-1].session)

    with pytest.raises(ValueError, match="more than one class"):
        group_folds(records, k=5)


def test_a_record_without_a_group_id_is_refused():
    records = make_records(groups_per_class=10)
    records[0] = replace(records[0], session="")

    with pytest.raises(ValueError, match="no group id"):
        group_folds(records, k=5)


def test_validation_fraction_outside_the_open_interval_is_refused():
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="validation_fraction"):
            group_folds(make_records(), k=5, validation_fraction=bad)


# --- verify_folds ----------------------------------------------------------------


def test_verify_folds_reports_a_clean_partition():
    records = make_records(groups_per_class=10, frames_per_group=2)

    report = verify_folds(group_folds(records, k=5), records)

    assert report["folds"] == 5
    assert report["frames"] == len(records)
    assert report["groups"] == 40
    assert report["max_class_deviation"] == pytest.approx(0.0)


def test_verify_folds_rejects_a_record_tested_twice():
    records = make_records(groups_per_class=10)
    folds = group_folds(records, k=5)
    bad = [replace(folds[0], test=folds[0].test + folds[1].test[:1])] + folds[1:]

    with pytest.raises(AssertionError, match="exactly one"):
        verify_folds(bad, records)


def test_verify_folds_rejects_a_record_never_tested():
    records = make_records(groups_per_class=10)
    folds = group_folds(records, k=5)
    bad = [replace(folds[0], test=folds[0].test[1:])] + folds[1:]

    with pytest.raises(AssertionError, match="exactly one"):
        verify_folds(bad, records)


def test_verify_folds_rejects_a_group_in_two_sets_of_one_fold():
    records = make_records(groups_per_class=10)
    folds = group_folds(records, k=5)
    leaked = folds[0].train + folds[0].test[:1]
    bad = [replace(folds[0], train=leaked)] + folds[1:]

    with pytest.raises(AssertionError, match="appears in two sets"):
        verify_folds(bad, records)


def test_verify_folds_rejects_a_skewed_class_balance():
    # A valid partition by group, but one fold tests only the upright poses and the
    # other only the low ones, so each fold's class shares sit 25 points off.
    records = make_records(groups_per_class=10)
    upright = tuple(r for r in records if r.pose in POSES[:2])
    low = tuple(r for r in records if r.pose in POSES[2:])
    bad = [Fold(0, low, (), upright), Fold(1, upright, (), low)]

    with pytest.raises(AssertionError, match="percentage points"):
        verify_folds(bad, records)
    # The same partition passes once the gate is wide enough to admit a 25-point gap.
    assert verify_folds(bad, records, tolerance=0.26)["max_class_deviation"] == pytest.approx(0.25)


# --- cross_validate --------------------------------------------------------------


def test_aggregation_matches_a_hand_computed_example():
    # 40 frames, 5 folds of 8 test frames. Wrong counts per fold: 0, 1, 2, 1, 0.
    #   accuracy per fold  1.0, 0.875, 0.75, 0.875, 1.0   -> mean 0.9
    #   squared deviations 0.01, 0.000625, 0.0225, 0.000625, 0.01 = 0.04375
    #   sample variance 0.04375 / 4 = 0.0109375
    #   macro-F1 per fold  0.5, 0.6, 0.7, 0.8, 0.9 -> mean 0.7, sample std sqrt(0.1 / 4)
    records = make_records(groups_per_class=10)
    fit = scripted_fit([0, 1, 2, 1, 0], [0.5, 0.6, 0.7, 0.8, 0.9])

    result = cross_validate(records, fit, k=5)

    assert result.accuracy_mean == pytest.approx(0.9)
    assert result.accuracy_std == pytest.approx(math.sqrt(0.0109375))
    assert result.macro_f1_mean == pytest.approx(0.7)
    assert result.macro_f1_std == pytest.approx(math.sqrt(0.025))
    assert result.pooled_accuracy == pytest.approx(36 / 40)
    assert result.pooled_interval == accuracy_interval(36, 40)
    assert result.groups_tested == 40
    assert result.frames_tested == 40
    assert [run["fold"] for run in result.runs] == [0, 1, 2, 3, 4]
    assert [run["accuracy"] for run in result.runs] == pytest.approx([1.0, 0.875, 0.75, 0.875, 1.0])


def test_seeds_are_averaged_within_a_fold_before_the_spread_is_taken():
    # Two seeds per fold: fold accuracies are the means 0.875 and 0.625 of
    # (1.0, 0.75) and (0.5, 0.75); the sample std is taken over those two, not four.
    records = make_records(groups_per_class=10)
    fit = scripted_fit([0, 2, 4, 2, 0, 0, 0, 0, 0, 0], [0.4] * 10)

    result = cross_validate(records, fit, k=5, seeds=(0, 1))

    fold_means = [1.0 - (0 + 2) / 16, 1.0 - (4 + 2) / 16] + [1.0, 1.0, 1.0]
    mean = sum(fold_means) / 5
    expected_std = math.sqrt(sum((m - mean) ** 2 for m in fold_means) / 4)
    assert result.accuracy_mean == pytest.approx(mean)
    assert result.accuracy_std == pytest.approx(expected_std)
    assert len(result.runs) == 10
    assert [(run["fold"], run["seed"]) for run in result.runs][:4] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    # Re-testing the same frames under a second seed adds no independent frames.
    assert result.frames_tested == 40
    assert sum(sum(row) for row in result.pooled_confusion_matrix) == 80


def test_pooled_confusion_matrix_sums_to_the_frame_count():
    records = make_records(groups_per_class=10, frames_per_group=3)
    fit = scripted_fit([1, 2, 3, 4, 5], [0.5] * 5)

    result = cross_validate(records, fit, k=5)

    matrix = result.pooled_confusion_matrix
    assert sum(sum(row) for row in matrix) == len(records)
    assert [sum(row) for row in matrix] == [30] * 4
    assert sum(matrix[i][i] for i in range(4)) == len(records) - 15
    assert result.pooled_accuracy == pytest.approx((len(records) - 15) / len(records))


def test_fit_is_called_with_the_fine_tune_call_shape():
    records = make_records(groups_per_class=10)
    fit = scripted_fit([0] * 5, [1.0] * 5)
    folds = group_folds(records, k=5)

    cross_validate(records, fit, k=5, seeds=(7,), label_smoothing=0.1, weight_decay=0.01)

    first = fit.calls[0]
    assert first["train"] == folds[0].train
    assert first["validation"] == folds[0].validation
    assert first["test"] == folds[0].test
    assert first["seed"] == 7
    assert first["recipe"] == {"label_smoothing": 0.1, "weight_decay": 0.01}


def test_purge_hook_runs_once_per_fold_and_its_output_is_what_fit_receives():
    records = make_records(groups_per_class=10)
    purged_calls: list[int] = []

    def purge(fold):
        purged_calls.append(fold.index)
        return replace(fold, test=fold.test[:-1])  # drop one frame, as a near-twin purge would

    fit = scripted_fit([0] * 10, [1.0] * 10)
    result = cross_validate(records, fit, k=5, seeds=(0, 1), purge=purge)

    assert purged_calls == [0, 1, 2, 3, 4]  # per fold, not per seed
    assert all(len(call["test"]) == 7 for call in fit.calls)
    # The aggregate counts what was actually scored, not what the fold started with.
    assert result.frames_tested == 35


def test_a_matrix_that_does_not_cover_the_test_frames_is_refused():
    records = make_records(groups_per_class=10)

    def fit(train, validation, test, out_dir, seed=0, **recipe):
        matrix = [[0] * 4 for _ in range(4)]
        matrix[0][0] = len(test) - 1
        return {"test": {"accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix": matrix}}

    with pytest.raises(ValueError, match="confusion matrix"):
        cross_validate(records, fit, k=5)


def test_empty_seeds_are_refused():
    with pytest.raises(ValueError, match="seeds"):
        cross_validate(make_records(), scripted_fit([0], [0.0]), k=5, seeds=())


def test_cv_json_is_written_and_parseable(tmp_path):
    records = make_records(groups_per_class=10)
    fit = scripted_fit([0, 1, 2, 1, 0], [0.5, 0.6, 0.7, 0.8, 0.9])

    result = cross_validate(records, fit, k=5, out_dir=tmp_path / "cv", label_smoothing=0.1)

    stored = json.loads((tmp_path / "cv" / "cv.json").read_text())
    assert stored["accuracy_mean"] == pytest.approx(result.accuracy_mean)
    assert stored["pooled_confusion_matrix"] == [list(row) for row in result.pooled_confusion_matrix]
    assert stored["groups_tested"] == 40
    assert stored["recipe"] == {"label_smoothing": 0.1}
    assert stored["classes"] == list(POSES)
    assert len(stored["runs"]) == 5
    assert len(stored["folds"]) == 5
    # Each fit gets its own directory, so run records and checkpoints cannot collide.
    assert [Path(call["out_dir"]).relative_to(tmp_path / "cv").as_posix() for call in fit.calls] == [
        f"fold{i}/seed0" for i in range(5)
    ]


def test_without_out_dir_fit_still_receives_a_usable_directory(tmp_path):
    records = make_records(groups_per_class=10)
    seen: list[Path] = []

    def fit(train, validation, test, out_dir, seed=0, **recipe):
        seen.append(Path(out_dir))
        assert Path(out_dir).is_dir()
        matrix = [[0] * 4 for _ in range(4)]
        for record in test:
            matrix[record.label][record.label] += 1
        return {"test": {"accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix": matrix}}

    cross_validate(records, fit, k=5)

    assert len(seen) == 5 and not any(path.exists() for path in seen)


# --- import hygiene and CLI --------------------------------------------------------


def test_importing_crossval_does_not_import_torch():
    code = "import sys, totbb.crossval; sys.exit(1 if 'torch' in sys.modules else 0)"

    completed = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)

    assert completed.returncode == 0, completed.stderr


def test_dry_run_prints_fold_sizes_without_training(tmp_path, capsys):
    from totbb.crossval import main

    manifest = tmp_path / "manifest.csv"
    rows = ["participant,session,distance_m,pose,frame_index,path"]
    for record in make_records(groups_per_class=10, frames_per_group=2):
        rows.append(f"public,{record.session},0.0,{record.pose},{record.frame_index},{record.path}")
    manifest.write_text("\n".join(rows) + "\n")

    status = main(["--manifest", str(manifest), "--k", "5", "--dry-run"])

    output = capsys.readouterr().out
    assert status == 0
    assert "fold 0" in output and "fold 4" in output
    assert "standing" in output
    assert "40 groups" in output


def test_folds_are_balanced_by_frame_count_not_group_count():
    """Groups hold 1 to 16 frames, so dealing by position leaves folds uneven.

    Regression for the real corpus: a round-robin gave fold sizes of 920 to 1,004
    frames and a class share 3.3 points off. Dealing by size gives every fold the
    same number of frames per class when the groups allow it.
    """
    records = []
    sizes = [1] * 30 + [2] * 10 + [4] * 5 + [8, 12, 16]
    for pose in POSES:
        for number, size in enumerate(sizes):
            for frame in range(size):
                records.append(Record(Path(f"{pose}-{number}-{frame}.png"), "public", f"g{POSES.index(pose)}{number:03d}", pose, frame))

    folds = group_folds(records, k=5)

    totals = [len(fold.test) for fold in folds]
    assert max(totals) - min(totals) <= 4 * max(sizes)
    per_class = [sum(1 for r in fold.test if r.pose == POSES[0]) for fold in folds]
    assert max(per_class) - min(per_class) <= max(sizes)
    assert verify_folds(folds, records)["max_class_deviation"] <= 0.01


def test_purge_fold_hook_drops_twins_and_keeps_the_fold_shape(tmp_path):
    """The adapter must hand `cross_validate` a Fold, with the twins gone."""
    import cv2
    import numpy as np

    from totbb.crossval import Fold, purge_fold

    def mask(path, bar):
        image = np.zeros((128, 128), np.uint8)
        image[20:108, bar : bar + 12] = 255
        cv2.imwrite(str(path), image)
        return Record(path, "public", path.stem, POSES[0], 0)

    train = (mask(tmp_path / "a.png", 20), mask(tmp_path / "b.png", 90))
    validation = (mask(tmp_path / "c.png", 55),)
    twin = mask(tmp_path / "d.png", 20)  # identical to a training frame
    other = mask(tmp_path / "e.png", 70)
    fold = Fold(0, train, validation, (twin, other))

    purged = purge_fold(0.85, "heldout")(fold)

    assert isinstance(purged, Fold) and purged.index == 0
    assert purged.train == train
    assert twin not in purged.test and other in purged.test


def test_recipe_parser_gives_an_optional_parameter_a_flag():
    """`head_dropout: float | None = None` must become `--head-dropout`, typed float.

    Regression: the parser typed flags from the default, and None has no type, so
    the option silently did not exist and a sweep died on its first use of it.
    """
    from totbb.crossval import _recipe_parser

    def fake_fit(train_records, val_records, test_records, out_dir, *, head_dropout: float | None = None, epochs: int = 3):
        return {}

    parser = _recipe_parser(fake_fit, {"train_records", "val_records", "test_records", "out_dir"})

    assert vars(parser.parse_args(["--head-dropout", "0.5"])) == {"head_dropout": 0.5}
    assert vars(parser.parse_args([])) == {}
    assert vars(parser.parse_args(["--epochs", "9"])) == {"epochs": 9}
