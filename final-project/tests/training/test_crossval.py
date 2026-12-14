# pyright: reportFunctionMemberAccess=false
# The fake trainers and hooks below record their calls as attributes on plain functions
# (`fit.calls`, `hook.settings`), which pyright cannot type. The list identity and the
# clear and empty checks on those attributes are part of what the tests assert, so the
# fakes are left as they are and the rule is switched off for this file only.
"""Tests for group k-fold cross-validation.

Everything here runs on synthetic records and a fake `fit`: no torch, no GPU, no
images. The arithmetic of the aggregate is pinned against a hand-computed example,
because those numbers are what a report will quote.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import statistics
import subprocess
import sys
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from totbb.data.audit import accuracy_interval
from totbb.training.crossval import CVResult, Fold, cross_validate, group_folds, verify_folds
from totbb.data.dataset import POSES, Record


def make_records(groups_per_class: int | dict[str, int] = 10, frames_per_group: int = 1) -> list[Record]:
    """Build records whose `session` is a per-class near-duplicate group id.

    Ids are numbered per class in scan order, as the public dataset numbers them.
    A dict gives each pose its own group count.
    """
    counts = groups_per_class if isinstance(groups_per_class, dict) else dict.fromkeys(POSES, groups_per_class)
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


def reference_macro_f1(matrix) -> float:
    """Macro-F1 written independently of the code under test: classes with no frames at all are skipped."""
    scores = []
    for c in range(len(matrix)):
        tp = matrix[c][c]
        fp = sum(matrix[r][c] for r in range(len(matrix))) - tp
        fn = sum(matrix[c]) - tp
        if tp + fp + fn == 0:
            continue
        scores.append(2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores) if scores else 0.0


def scripted_matrix(test, wrong: int) -> list[list[int]]:
    """Confusion matrix in which the first `wrong` test frames are predicted as the next class."""
    matrix = [[0] * len(POSES) for _ in range(len(POSES))]
    for position, record in enumerate(test):
        predicted = (record.label + 1) % len(POSES) if position < wrong else record.label
        matrix[record.label][predicted] += 1
    return matrix


def scripted_fit(wrong_by_call: list[int]):
    """Return a fake `fit` that misclassifies a scripted number of test frames.

    It reports the accuracy and macro-F1 its own matrix implies, as an honest trainer
    does, because `cross_validate` recomputes both from the matrix and refuses a
    disagreement. Calls are consumed in order, so the script also pins the documented
    order: folds outermost, seeds innermost.
    """
    calls: list[dict] = []

    def fit(train, validation, test, out_dir, seed=0, **recipe):
        call = len(calls)
        calls.append(
            {"train": train, "validation": validation, "test": test, "out_dir": out_dir, "seed": seed, "recipe": recipe}
        )
        matrix = scripted_matrix(test, wrong_by_call[call])
        correct = sum(matrix[i][i] for i in range(len(POSES)))
        return {
            "test": {
                "accuracy": correct / len(test),
                "macro_f1": reference_macro_f1(matrix),
                "confusion_matrix": matrix,
            }
        }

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
        assert Counter(r.pose for r in fold.test) == dict.fromkeys(POSES, 2)
        for subset in (fold.train, fold.validation):
            assert {r.pose for r in subset} == set(POSES)


def test_validation_is_the_requested_share_of_the_remaining_groups():
    records = make_records(groups_per_class=25)

    folds = group_folds(records, k=5, validation_fraction=0.2)

    # 25 groups per class, 5 held out for test, 20 remain, 20% of 20 is 4.
    for fold in folds:
        assert Counter(r.pose for r in fold.validation) == dict.fromkeys(POSES, 4)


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
    assert summary["test_per_class"] == dict.fromkeys(POSES, 2)


def test_fold_is_frozen():
    fold = group_folds(make_records(), k=5)[0]

    with pytest.raises(FrozenInstanceError):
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
    bad = [replace(folds[0], test=(*folds[0].test, *folds[1].test[:1])), *folds[1:]]
    assert isinstance(bad[0].test, tuple)

    with pytest.raises(AssertionError, match="exactly one"):
        verify_folds(bad, records)


def test_verify_folds_rejects_a_record_never_tested():
    records = make_records(groups_per_class=10)
    folds = group_folds(records, k=5)
    bad = [replace(folds[0], test=folds[0].test[1:]), *folds[1:]]

    with pytest.raises(AssertionError, match="exactly one"):
        verify_folds(bad, records)


def test_verify_folds_rejects_a_group_in_two_sets_of_one_fold():
    records = make_records(groups_per_class=10)
    folds = group_folds(records, k=5)
    leaked = (*folds[0].train, *folds[0].test[:1])
    bad = [replace(folds[0], train=leaked), *folds[1:]]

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
    # Macro-F1 is recomputed from each matrix, so the expectation is built from the
    # same scripted matrices by the independent reference above.
    records = make_records(groups_per_class=10)
    fit = scripted_fit([0, 1, 2, 1, 0])
    folds = group_folds(records, 5)
    f1 = [
        reference_macro_f1(scripted_matrix(fold.test, wrong))
        for fold, wrong in zip(folds, [0, 1, 2, 1, 0], strict=True)
    ]

    result = cross_validate(records, fit, k=5)

    assert result.accuracy_mean == pytest.approx(0.9)
    assert result.accuracy_std == pytest.approx(math.sqrt(0.0109375))
    assert result.macro_f1_mean == pytest.approx(sum(f1) / 5)
    assert result.macro_f1_std == pytest.approx(statistics.stdev(f1))
    assert result.pooled_accuracy == pytest.approx(36 / 40)
    assert result.pooled_interval == accuracy_interval(36, 40)
    assert result.groups_tested == 40
    assert result.frames_tested == 40
    assert [run["fold"] for run in result.runs] == [0, 1, 2, 3, 4]
    assert [run["accuracy"] for run in result.runs] == pytest.approx([1.0, 0.875, 0.75, 0.875, 1.0])
    assert [run["macro_f1"] for run in result.runs] == pytest.approx(f1)


def test_seeds_are_averaged_within_a_fold_before_the_spread_is_taken():
    # Two seeds per fold: fold accuracies are the means 0.875 and 0.625 of
    # (1.0, 0.75) and (0.5, 0.75); the sample std is taken over those two, not four.
    records = make_records(groups_per_class=10)
    fit = scripted_fit([0, 2, 4, 2, 0, 0, 0, 0, 0, 0])

    result = cross_validate(records, fit, k=5, seeds=(0, 1))

    fold_means = [1.0 - (0 + 2) / 16, 1.0 - (4 + 2) / 16, 1.0, 1.0, 1.0]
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
    fit = scripted_fit([1, 2, 3, 4, 5])

    result = cross_validate(records, fit, k=5)

    matrix = result.pooled_confusion_matrix
    assert sum(sum(row) for row in matrix) == len(records)
    assert [sum(row) for row in matrix] == [30] * 4
    assert sum(matrix[i][i] for i in range(4)) == len(records) - 15
    assert result.pooled_accuracy == pytest.approx((len(records) - 15) / len(records))


def test_fit_is_called_with_the_fine_tune_call_shape():
    records = make_records(groups_per_class=10)
    fit = scripted_fit([0] * 5)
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

    fit = scripted_fit([0] * 10)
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
        cross_validate(make_records(), scripted_fit([0]), k=5, seeds=())


def test_cv_json_is_written_and_parseable(tmp_path):
    records = make_records(groups_per_class=10)
    fit = scripted_fit([0, 1, 2, 1, 0])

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
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2] / 'src')!r}); "
        "import totbb.training.crossval; sys.exit(1 if 'torch' in sys.modules else 0)"
    )

    completed = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)

    assert completed.returncode == 0, completed.stderr


def test_dry_run_prints_fold_sizes_without_training(tmp_path, capsys):
    from totbb.training.crossval import main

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

    Regression for the real dataset: a round-robin gave fold sizes of 920 to 1,004
    frames and a class share 3.3 points off. Dealing by size gives every fold the
    same number of frames per class when the groups allow it.
    """
    records = []
    sizes = [1] * 30 + [2] * 10 + [4] * 5 + [8, 12, 16]
    for pose in POSES:
        for number, size in enumerate(sizes):
            for frame in range(size):
                records.append(
                    Record(
                        Path(f"{pose}-{number}-{frame}.png"), "public", f"g{POSES.index(pose)}{number:03d}", pose, frame
                    )
                )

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

    from totbb.training.crossval import Fold, purge_fold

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
    from totbb.training.crossval import _recipe_parser

    def fake_fit(
        train_records, val_records, test_records, out_dir, *, head_dropout: float | None = None, epochs: int = 3
    ):
        return {}

    parser = _recipe_parser(fake_fit, {"train_records", "val_records", "test_records", "out_dir"})

    assert vars(parser.parse_args(["--head-dropout", "0.5"])) == {"head_dropout": 0.5}
    assert vars(parser.parse_args([])) == {}
    assert vars(parser.parse_args(["--epochs", "9"])) == {"epochs": 9}


def test_recipe_parser_exposes_the_optimizer_axis():
    """`--optimizer` must reach `fine_tune`, or the grid cannot vary it from the CLI."""
    from totbb.training.crossval import _recipe_parser
    from totbb.training.train import fine_tune

    parser = _recipe_parser(fine_tune, {"train_records", "val_records", "test_records", "out_dir"})
    assert vars(parser.parse_args(["--optimizer", "sgd"])) == {"optimizer": "sgd"}
    assert "--optimizer" in parser.format_help()
    assert vars(parser.parse_args([])) == {}, "every recipe flag stays optional"


def test_recipe_parser_turns_a_bool_into_a_no_flag():
    """`augment: bool = True` must be switchable off, not only on.

    `type=bool` would parse every string, including "false", as True, so an
    augmentation-ablation row would silently run with augmentation on.
    """
    from totbb.training.crossval import _recipe_parser
    from totbb.training.train import fine_tune

    parser = _recipe_parser(fine_tune, {"train_records", "val_records", "test_records", "out_dir"})
    assert vars(parser.parse_args(["--no-augment"])) == {"augment": False}
    assert vars(parser.parse_args(["--augment"])) == {"augment": True}


# --- reviewer findings F1, F2, F6, F7, F8, F10, F11 ---------------------------------


def perfect_fit(train, validation, test, out_dir, seed=0, **recipe):
    matrix = [[0] * 4 for _ in range(4)]
    for record in test:
        matrix[record.label][record.label] += 1
    return {"test": {"accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix": matrix}}


def _alien() -> Record:
    return Record(Path("alien.png"), "public", "g999999", POSES[0], 0)


@pytest.mark.parametrize(
    "tamper",
    [
        pytest.param(lambda f: replace(f, test=(*f.test, f.train[0])), id="moves-a-train-frame-into-test"),
        pytest.param(lambda f: replace(f, test=(*f.test, _alien())), id="adds-an-unknown-frame"),
        pytest.param(lambda f: replace(f, test=(*f.test, f.test[0])), id="duplicates-a-frame"),
        pytest.param(
            lambda f: replace(f, validation=(*f.validation, f.test[0])), id="moves-a-test-frame-into-validation"
        ),
        pytest.param(
            lambda f: replace(f, test=tuple(r for r in f.test if r.pose != POSES[1])), id="empties-a-class-of-test"
        ),
        pytest.param(
            lambda f: replace(f, train=tuple(r for r in f.train if r.pose != POSES[2])), id="empties-a-class-of-train"
        ),
        pytest.param(
            lambda f: replace(f, validation=tuple(r for r in f.validation if r.pose != POSES[3])),
            id="empties-a-class-of-validation",
        ),
    ],
)
def test_a_purge_hook_that_moves_adds_or_empties_is_refused_with_the_fold_index(tamper):
    """F1: the purged fold is verified again; a hook may only remove frames."""
    records = make_records(groups_per_class=10)
    fit = scripted_fit([0] * 5)

    with pytest.raises(ValueError, match=r"fold 0\b"):
        cross_validate(records, fit, k=5, purge=tamper)

    assert fit.calls == []  # refused before anything was fitted


def test_verify_purged_fold_refuses_a_group_in_two_sets():
    from totbb.training.crossval import verify_purged_fold

    shared = Record(Path("a.png"), "public", "g1", POSES[0], 0)
    other = Record(Path("b.png"), "public", "g1", POSES[0], 1)
    fold = Fold(0, (shared,), (), (other,))  # one group on both sides of the boundary

    with pytest.raises(ValueError, match=r"fold 0.*group"):
        verify_purged_fold(fold, fold)


def test_a_hook_that_only_removes_frames_is_accepted_and_the_scored_counts_are_stored():
    records = make_records(groups_per_class=10)

    def purge(fold):
        return replace(fold, test=fold.test[1:], train=fold.train[2:])

    result = cross_validate(records, scripted_fit([0] * 5), k=5, purge=purge)

    for info, fold in zip(result.folds, group_folds(records, 5), strict=True):
        scored = info["scored_per_class"]
        assert set(scored) == {"train", "validation", "test"}
        assert sum(scored["test"].values()) == len(fold.test) - 1 == info["test"]
        assert sum(scored["train"].values()) == len(fold.train) - 2 == info["train"]
        assert scored["test"][fold.test[0].pose] == info["test_per_class"][fold.test[0].pose]
        assert scored["test"][fold.test[0].pose] == 1  # 2 per class, the first frame removed
    assert result.as_dict()["folds"][0]["scored_per_class"]["test"] == result.folds[0]["scored_per_class"]["test"]


def test_format_result_prints_scored_sizes_and_post_purge_test_counts_per_class():
    from totbb.training.crossval import format_result

    records = make_records(groups_per_class=10)
    result = cross_validate(records, scripted_fit([0] * 5), k=5, purge=lambda f: replace(f, test=f.test[1:]))

    text = format_result(result)

    first = next(line for line in text.splitlines() if line.startswith("fold 0"))
    assert re.search(r"test\s+7\b", first)
    assert f"{POSES[0]}=1" in first and f"{POSES[1]}=2" in first
    assert text.count("\nfold ") == 5


def test_dry_run_with_purge_prints_post_purge_sizes_and_deviation_as_informational(tmp_path, capsys, monkeypatch):
    from totbb.training import crossval

    manifest = tmp_path / "manifest.csv"
    rows = ["participant,session,distance_m,pose,frame_index,path"]
    for record in make_records(groups_per_class=10, frames_per_group=2):
        rows.append(f"public,{record.session},0.0,{record.pose},{record.frame_index},{record.path}")
    manifest.write_text("\n".join(rows) + "\n")
    # 4 test frames per class per fold; each fold loses its first, so one class falls to 3 of 15.
    monkeypatch.setattr(crossval, "purge_fold", lambda threshold, drop: lambda fold: replace(fold, test=fold.test[1:]))

    status = crossval.main(["--manifest", str(manifest), "--k", "5", "--dry-run", "--purge", "0.85"])

    output = capsys.readouterr().out
    assert status == 0
    assert "informational" in output.lower()
    assert "after purge" in output.lower()
    assert "0.0500" in output  # |3/15 - 1/4|, the post-purge maximum class-share deviation
    assert '"max_class_deviation": 0.0' in output  # the pre-purge gate line is unchanged


def test_a_negative_purge_is_refused_by_the_crossval_cli(tmp_path):
    from totbb.training import crossval

    with pytest.raises(SystemExit):
        crossval.main(["--manifest", str(tmp_path / "none.csv"), "--dry-run", "--purge=-0.5"])


def test_the_reported_accuracy_must_match_the_matrix():
    records = make_records(groups_per_class=10)

    def fit(train, validation, test, out_dir, seed=0, **recipe):
        result = perfect_fit(train, validation, test, out_dir)
        result["test"]["accuracy"] = 0.5
        return result

    with pytest.raises(ValueError, match=r"fold 0.*seed 3.*0\.5.*1\.0"):
        cross_validate(records, fit, k=5, seeds=(3,))


def test_the_reported_macro_f1_must_match_the_matrix():
    records = make_records(groups_per_class=10)

    def fit(train, validation, test, out_dir, seed=0, **recipe):
        result = perfect_fit(train, validation, test, out_dir)
        result["test"]["macro_f1"] = 0.9
        return result

    with pytest.raises(ValueError, match=r"fold 0.*seed 0.*macro.*0\.9.*1\.0"):
        cross_validate(records, fit, k=5)


def test_headline_numbers_come_from_the_matrix_and_a_missing_report_is_allowed():
    records = make_records(groups_per_class=10)

    def fit(train, validation, test, out_dir, seed=0, **recipe):
        matrix = scripted_matrix(test, 2)
        return {"test": {"confusion_matrix": matrix, "accuracy": (len(test) - 2) / len(test) + 5e-10}}

    result = cross_validate(records, fit, k=5)

    assert result.accuracy_mean == pytest.approx(0.75, abs=1e-12)
    expected = reference_macro_f1(scripted_matrix(group_folds(records, 5)[0].test, 2))
    assert result.runs[0]["macro_f1"] == pytest.approx(expected)
    assert result.runs[0]["accuracy"] == 0.75  # the recomputed value, not the 5e-10 off report


@pytest.mark.parametrize(
    "matrix_of",
    [
        pytest.param(lambda n: [[n, 0, 0], [0, 0, 0], [0, 0, 0]], id="three-by-three"),
        pytest.param(lambda n: [[n, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], id="not-square"),
        pytest.param(lambda n: [[n, 0, 0, 0, 0]] + [[0] * 5 for _ in range(4)], id="five-by-five"),
    ],
)
def test_a_matrix_that_is_not_square_with_one_side_per_class_is_refused(matrix_of):
    records = make_records(groups_per_class=10)

    def fit(train, validation, test, out_dir, seed=0, **recipe):
        return {"test": {"confusion_matrix": matrix_of(len(test))}}

    with pytest.raises(ValueError, match=r"fold 0.*(square|classes)"):
        cross_validate(records, fit, k=5)


def test_duplicate_seeds_are_refused_before_any_run():
    fit = scripted_fit([0] * 10)

    with pytest.raises(ValueError, match=r"duplicate.*seed|seed.*duplicate"):
        cross_validate(make_records(), fit, k=5, seeds=(0, 1, 0))

    assert fit.calls == []


def test_a_frame_scored_in_two_folds_is_refused(monkeypatch):
    """F8: frames_tested counts distinct frames, so overlap between folds is an error, not a count."""
    from totbb.training import crossval

    records = make_records(groups_per_class=10)
    folds = group_folds(records, 5)
    bad = list(folds)
    bad[1] = replace(folds[1], test=(*folds[1].test, folds[0].test[0]))
    monkeypatch.setattr(crossval, "group_folds", lambda records, k: bad)
    monkeypatch.setattr(crossval, "verify_folds", lambda folds, records: {})

    with pytest.raises(ValueError, match="more than one fold"):
        cross_validate(records, scripted_fit([0] * 10), k=5)


def test_macro_f1_agrees_with_the_trainer_on_random_matrices():
    pytest.importorskip("torch")
    import random

    from totbb.training.crossval import macro_f1
    from totbb.training.train import macro_f1 as trainer_macro_f1

    rng = random.Random(0)
    for _ in range(200):
        matrix = [[rng.choice([0, 0, rng.randint(0, 30)]) for _ in range(4)] for _ in range(4)]
        assert macro_f1(matrix) == pytest.approx(trainer_macro_f1(matrix), abs=1e-12)
        assert macro_f1(matrix) == pytest.approx(reference_macro_f1(matrix), abs=1e-12)
    assert macro_f1([[0] * 4 for _ in range(4)]) == 0.0


def test_the_wilson_numerator_is_the_expected_count_correct_over_the_distinct_frames():
    """F6: two seeds, 4 wrong of 80 scored => pooled accuracy 0.95; the interval is for 38 of 40."""
    records = make_records(groups_per_class=10)
    fit = scripted_fit([0, 2, 2, 0, 0, 0, 0, 0, 0, 0])

    result = cross_validate(records, fit, k=5, seeds=(0, 1))

    assert result.pooled_accuracy == pytest.approx(0.95)
    assert result.frames_tested == 40
    assert result.pooled_interval == accuracy_interval(38, 40)
    assert result.pooled_interval != accuracy_interval(76, 80)
    for text in (cross_validate.__doc__, CVResult.__doc__):
        assert text is not None
        assert "expected count" in text and "seed-averaged" in text and "correlated" in text


def test_purge_fold_hook_carries_its_settings():
    from totbb.training.crossval import purge_fold

    assert purge_fold(0.9, "train").settings == {"threshold": 0.9, "drop": "train"}
    assert purge_fold().settings == {"threshold": 0.85, "drop": "heldout"}


# A default that is not JSON-serialisable: the effective recipe must leave it out.
NON_JSON_DEFAULT = object()


def test_cv_json_records_the_purge_setting_and_the_effective_recipe(tmp_path):
    from totbb.training.crossval import purge_fold

    def fit(
        train,
        validation,
        test,
        out_dir,
        seed=0,
        label_smoothing=0.0,
        head_dropout=None,
        schedule="constant",
        device=NON_JSON_DEFAULT,
        *,
        flag=True,
        **extra,
    ):
        return perfect_fit(train, validation, test, out_dir)

    records = make_records(groups_per_class=10)
    hook = purge_fold(0.9, "train")

    # The hook is applied to real masks elsewhere; here it only has to be recorded, so wrap it.
    def wrapped(fold):
        return fold

    wrapped.settings = hook.settings

    result = cross_validate(records, fit, k=5, out_dir=tmp_path / "cv", purge=wrapped, label_smoothing=0.1)

    stored = json.loads((tmp_path / "cv" / "cv.json").read_text())
    assert result.purge == {"threshold": 0.9, "drop": "train"} == stored["purge"]
    assert stored["recipe"] == {"label_smoothing": 0.1}
    # Defaults from the signature, JSON-safe ones only (no `seed`, no `device=object()`), explicit values win.
    assert stored["effective_recipe"] == {
        "label_smoothing": 0.1,
        "head_dropout": None,
        "schedule": "constant",
        "flag": True,
    }
    assert result.effective_recipe == stored["effective_recipe"]


def test_without_a_purge_hook_the_purge_setting_is_null(tmp_path):
    cross_validate(make_records(groups_per_class=10), perfect_fit, k=5, out_dir=tmp_path / "cv")

    stored = json.loads((tmp_path / "cv" / "cv.json").read_text())
    assert stored["purge"] is None
    assert stored["effective_recipe"] == {}


# --- resume ----------------------------------------------------------------------


def resumable_fit(wrong_by_call: list[int] | None = None):
    """Fake `fit` that writes `run.json` into its out_dir, as the real trainer does."""
    inner = scripted_fit(wrong_by_call or [0, 1, 2, 1, 0] * 4)

    def fit(train, validation, test, out_dir, seed=0, label_smoothing=0.0, **recipe):
        record = inner(train, validation, test, out_dir, seed=seed, label_smoothing=label_smoothing, **recipe)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "run.json").write_text(json.dumps(record))
        return record

    fit.calls = inner.calls
    return fit


def test_resume_with_nothing_on_disk_runs_everything(tmp_path):
    fit = resumable_fit()

    result = cross_validate(make_records(), fit, k=5, out_dir=tmp_path, resume=True)

    assert len(fit.calls) == 5
    assert result.reused == []
    assert all((tmp_path / f"fold{i}" / "seed0" / "fingerprint.json").exists() for i in range(5))


def test_second_resume_reuses_every_run_and_gives_identical_numbers(tmp_path):
    records = make_records()
    fit = resumable_fit()
    first = cross_validate(records, fit, k=5, seeds=(0, 1), out_dir=tmp_path, resume=True)
    fit.calls.clear()

    second = cross_validate(records, fit, k=5, seeds=(0, 1), out_dir=tmp_path, resume=True)

    assert fit.calls == []
    assert second.reused == [[i, s] for i in range(5) for s in (0, 1)]
    assert second.runs == first.runs
    assert second.pooled_confusion_matrix == first.pooled_confusion_matrix
    assert (second.accuracy_mean, second.macro_f1_std) == (first.accuracy_mean, first.macro_f1_std)


def test_missing_fingerprint_is_refused_naming_the_fold_and_a_missing_directory_reruns_only_that_fold(tmp_path):
    records = make_records()
    fit = resumable_fit()
    cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True)
    fit.calls.clear()

    (tmp_path / "fold2" / "seed0" / "fingerprint.json").unlink()
    with pytest.raises(
        ValueError, match=r"fold 2 seed 0.*no fingerprint\.json.*delete that directory, or run without --resume"
    ):
        cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True)
    assert fit.calls == []  # never re-run over it

    shutil.rmtree(tmp_path / "fold2")
    result = cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True)
    assert [call["out_dir"].parent.name for call in fit.calls] == ["fold2"]
    assert result.reused == [[0, 0], [1, 0], [3, 0], [4, 0]]


def test_a_changed_recipe_is_refused_on_the_first_stale_run(tmp_path):
    records = make_records()
    fit = resumable_fit()
    cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True, label_smoothing=0.0)
    fit.calls.clear()

    with pytest.raises(ValueError, match=r"fold 0 seed 0.*differs: recipe"):
        cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True, label_smoothing=0.1)
    assert fit.calls == []


def test_a_changed_purge_setting_is_refused(tmp_path):
    records = make_records()
    fit = resumable_fit()

    def hook(settings):
        def purge(fold):
            return fold

        purge.settings = settings
        return purge

    cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True, purge=hook({"threshold": 0.85, "drop": "heldout"}))
    with pytest.raises(ValueError, match=r"fold 0 seed 0.*differs: purge"):
        cross_validate(
            records, fit, k=5, out_dir=tmp_path, resume=True, purge=hook({"threshold": 0.9, "drop": "heldout"})
        )
    with pytest.raises(ValueError, match=r"differs: purge"):
        cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True)


def test_different_fold_membership_is_refused(tmp_path):
    records = make_records(groups_per_class=10)
    fit = resumable_fit()
    cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True)

    with pytest.raises(ValueError, match=r"fold 0 seed 0.*differs:.*(train|validation|test)"):
        cross_validate(records, fit, k=2, out_dir=tmp_path, resume=True)
    with pytest.raises(ValueError, match=r"differs:.*(train|validation|test)"):
        cross_validate(make_records(groups_per_class=15), fit, k=5, out_dir=tmp_path, resume=True)


def test_the_fingerprint_is_written_last(tmp_path):
    records = make_records()
    inner = resumable_fit()
    calls = []

    def dying_fit(train, validation, test, out_dir, seed=0, **recipe):
        inner(train, validation, test, out_dir, seed=seed, **recipe)  # run.json is now on disk
        calls.append(out_dir)
        raise RuntimeError("killed")

    with pytest.raises(RuntimeError):
        cross_validate(records, dying_fit, k=5, out_dir=tmp_path, resume=True)

    assert (calls[0] / "run.json").exists()
    assert not (calls[0] / "fingerprint.json").exists()
    assert not list(calls[0].glob("*.tmp"))
    # ...so the next resume refuses it rather than trusting it.
    with pytest.raises(ValueError, match=r"fold 0 seed 0.*no fingerprint"):
        cross_validate(records, inner, k=5, out_dir=tmp_path, resume=True)


def test_a_stale_fingerprint_is_removed_before_a_rerun_without_resume(tmp_path):
    records = make_records()
    inner = resumable_fit()
    cross_validate(records, inner, k=5, out_dir=tmp_path)
    seen = []

    def dying_fit(train, validation, test, out_dir, seed=0, **recipe):
        seen.append((out_dir / "fingerprint.json").exists())
        raise RuntimeError("killed")

    with pytest.raises(RuntimeError):
        cross_validate(records, dying_fit, k=5, out_dir=tmp_path)
    assert seen == [False]


def test_a_tampered_run_is_refused_even_when_the_fingerprint_matches(tmp_path):
    records = make_records()
    fit = resumable_fit()
    cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True)
    run_file = tmp_path / "fold1" / "seed0" / "run.json"
    stored = json.loads(run_file.read_text())

    stored["test"]["accuracy"] = 0.123  # disagrees with its own matrix
    run_file.write_text(json.dumps(stored))
    with pytest.raises(ValueError, match=r"fold 1 seed 0: reported accuracy"):
        cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True)

    stored["test"]["accuracy"] = None
    stored["test"]["confusion_matrix"][0][0] += 1  # covers a frame too many
    run_file.write_text(json.dumps(stored))
    with pytest.raises(ValueError, match=r"fold 1 seed 0: the confusion matrix covers"):
        cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True)

    stored["test"]["confusion_matrix"] = [[1]]
    run_file.write_text(json.dumps(stored))
    with pytest.raises(ValueError, match=r"must be square"):
        cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True)


def test_without_resume_old_runs_are_rerun_and_overwritten_as_before(tmp_path):
    records = make_records()
    fit = resumable_fit()
    cross_validate(records, fit, k=5, out_dir=tmp_path)
    fit.calls.clear()

    result = cross_validate(records, fit, k=5, out_dir=tmp_path, label_smoothing=0.1)  # a different recipe: no refusal

    assert len(fit.calls) == 5
    assert result.reused == []


def test_resume_needs_an_out_dir():
    with pytest.raises(ValueError, match="out_dir"):
        cross_validate(make_records(), scripted_fit([0] * 5), k=5, resume=True)


def test_cv_json_records_which_runs_were_reused(tmp_path):
    records = make_records()
    fit = resumable_fit()
    cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True)
    assert json.loads((tmp_path / "cv.json").read_text())["reused"] == []

    shutil.rmtree(tmp_path / "fold4")
    cross_validate(records, fit, k=5, out_dir=tmp_path, resume=True)
    assert json.loads((tmp_path / "cv.json").read_text())["reused"] == [[0, 0], [1, 0], [2, 0], [3, 0]]


def test_the_crossval_cli_has_a_resume_flag_that_prints_reused_runs(tmp_path, monkeypatch, capsys):
    import totbb.training.crossval as crossval
    import totbb.training.train as train  # imports torch lazily inside functions only if needed

    records = make_records()
    fit = resumable_fit()
    monkeypatch.setattr(train, "fine_tune", fit)
    monkeypatch.setattr("totbb.data.dataset.read_manifest", lambda path: records)
    argv = ["--manifest", "x.csv", "--out", str(tmp_path), "--resume"]

    assert crossval.main(argv) == 0
    assert "reused fold" not in capsys.readouterr().out
    assert crossval.main(argv) == 0
    out = capsys.readouterr().out
    assert [line for line in out.splitlines() if line.startswith("reused fold")] == [
        f"reused fold {i} seed 0 from {tmp_path / f'fold{i}' / 'seed0'}" for i in range(5)
    ]


def test_a_trainer_that_rounds_its_report_to_four_decimals_is_accepted():
    """The real trainer records accuracy and macro-F1 rounded to 4 decimals.

    Regression: the cross-check against the matrix used a 1e-9 tolerance, so a correct
    run reported as 0.9294 (matrix gives 0.92944...) was refused on the first real fold.
    The fakes reported exact floats, so no test could see it.
    """
    records = make_records(groups_per_class=10, frames_per_group=3)

    def rounding_fit(train, validation, test, out_dir, seed=0, **recipe):
        matrix = scripted_matrix(test, 7)  # 7 wrong frames out of the fold: not a round fraction
        correct = sum(matrix[i][i] for i in range(len(POSES)))
        return {
            "test": {
                "accuracy": round(correct / len(test), 4),
                "macro_f1": round(reference_macro_f1(matrix), 4),
                "confusion_matrix": matrix,
            }
        }

    result = cross_validate(records, rounding_fit, k=5, seeds=(0,))

    assert len(result.runs) == 5


def test_a_discrepancy_larger_than_rounding_is_still_refused():
    """The tolerance is for 4-decimal rounding, not for a trainer that disagrees with itself."""
    records = make_records(groups_per_class=10, frames_per_group=3)

    def off_by_a_thousandth(train, validation, test, out_dir, seed=0, **recipe):
        result = perfect_fit(train, validation, test, out_dir)
        result["test"]["accuracy"] = 0.999
        return result

    with pytest.raises(ValueError, match="reported accuracy"):
        cross_validate(records, off_by_a_thousandth, k=5, seeds=(0,))
