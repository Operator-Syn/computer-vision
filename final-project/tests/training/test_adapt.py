"""Tests for the adaptation sweep: the draw, the two curves, and the record.

The sweep asks one question — how many labelled frames from the held-out groups does a
model need — and everything here protects the honesty of the answer: the draw must be
reproducible and nested, adaptation frames must come only from the pool, a base model
scored on another partition must be refused, and a cell must start from the base
weights rather than from the previous cell's adapted ones.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch

import totbb.training.adapt as adapt_module
from totbb.training.adapt import (
    DEFAULT_N_VALUES,
    class_counts,
    draw_pool,
    draw_seeds,
    main,
    run_cnn,
    run_descriptor,
    score_model,
    summarise_runs,
)
from totbb.data.dataset import POSES, Record, Split, read_manifest, split_groups
from totbb.inference.demo import HeldOutError
from totbb.baselines.descriptors import DESCRIPTOR_NAMES, pairwise, prepare
from totbb.inference.predict import load_model
from totbb.training.train import fine_tune, synthetic_records

MANIFEST = Path("captures/manifest.csv")


def _records(count: int, seed: int = 0) -> list[Record]:
    """Cheap records that point nowhere; the draw never opens a mask."""
    return [
        Record(
            path=Path(f"masks/{seed}-{index:04d}.png"),
            participant="test",
            session=f"g{index // 4:03d}",
            pose=POSES[index % len(POSES)],
            frame_index=index,
        )
        for index in range(count)
    ]


@pytest.fixture(scope="module")
def pool() -> tuple[Record, ...]:
    return tuple(_records(23))


@pytest.fixture(scope="module")
def real_split() -> Split:
    if not MANIFEST.is_file():
        pytest.skip(f"no manifest at {MANIFEST}")
    return split_groups(read_manifest(MANIFEST))


# --------------------------------------------------------------------------- draw


def test_the_draw_repeats_from_its_seed(pool):
    """One seed must give one set of the requested size, or two cells cannot be compared."""
    first = draw_pool(pool, 10, 3)

    assert len(first) == 10
    assert first == draw_pool(pool, 10, 3)


def test_adaptation_sets_are_nested(pool):
    """The N=10 set is inside the N=20 set, which is why the curve is read as one process."""
    small = set(draw_pool(pool, 10, 0))
    large = set(draw_pool(pool, 20, 0))

    assert small < large


def test_different_draws_differ(pool):
    """Seeds 0 to 9 must be ten different samples, not one sample ten times."""
    first = set(draw_pool(pool, 10, 0))
    second = set(draw_pool(pool, 10, 1))

    assert first != second


def test_a_full_size_draw_is_a_permutation_of_the_pool(pool):
    """At N equal to the pool, the draw still is the seeded shuffle, not path order."""
    ordered = tuple(sorted(pool, key=lambda record: str(record.path)))
    full = draw_pool(pool, len(pool), 0)

    assert sorted(full, key=lambda record: str(record.path)) == list(ordered)
    assert full != ordered


def test_the_draw_never_leaves_the_pool(real_split):
    """No train, validation or test frame may enter an adaptation set."""
    for n in (5, 40, 320):
        for draw in (0, 4):
            chosen = set(draw_pool(real_split.adaptation_pool, n, draw))
            assert len(chosen) == n
            assert chosen <= set(real_split.adaptation_pool)
            assert not chosen & set(real_split.train)
            assert not chosen & set(real_split.validation)
            assert not chosen & set(real_split.test)


def test_a_draw_larger_than_the_pool_is_refused(pool):
    """Asking for more frames than the pool holds is a caller error, not a silent clamp."""
    with pytest.raises(ValueError, match="pool"):
        draw_pool(pool, len(pool) + 1, 0)
    with pytest.raises(ValueError, match="pool"):
        draw_pool(pool, -1, 0)


def test_zero_and_full_size_each_run_once():
    """N=0 is the base model and N=pool size is the whole pool, so both need one cell."""
    assert draw_seeds(0, 10, 527) == (0,)
    assert draw_seeds(527, 10, 527) == (0,)
    assert draw_seeds(20, 10, 527) == tuple(range(10))
    assert draw_seeds(0, 1, 527) == (0,)


def test_class_counts_match_the_draw(real_split):
    """The counts written into the record describe the frames actually drawn."""
    drawn = draw_pool(real_split.adaptation_pool, 40, 2)
    counts = class_counts(drawn)

    assert list(counts) == list(POSES)
    assert sum(counts.values()) == 40
    assert counts == {pose: Counter(r.pose for r in drawn).get(pose, 0) for pose in POSES}


# ------------------------------------------------------------------ summary of runs


def test_summary_reports_mean_and_sample_standard_deviation():
    """The curve is read from the mean and its spread, not from one lucky draw."""
    runs = [
        {"n": 10, "accuracy": 0.5, "macro_f1": 0.4},
        {"n": 10, "accuracy": 0.7, "macro_f1": 0.6},
        {"n": 10, "accuracy": 0.9, "macro_f1": 0.8},
        {"n": 20, "accuracy": 0.9, "macro_f1": 0.9},
    ]

    summary = {row["n"]: row for row in summarise_runs(runs)}

    assert summary[10]["draws"] == 3
    assert summary[10]["accuracy_mean"] == pytest.approx(0.7)
    assert summary[10]["accuracy_std"] == pytest.approx(statistics.stdev([0.5, 0.7, 0.9]))
    assert summary[10]["macro_f1_mean"] == pytest.approx(0.6)
    assert summary[20]["draws"] == 1
    assert summary[20]["accuracy_std"] == 0.0


# ---------------------------------------------------------------------- layout rule


def test_a_result_directory_directly_in_runs_is_refused(tmp_path):
    """`runs/<name>` was the flat folder the layout rule exists to prevent."""
    with pytest.raises(SystemExit) as raised:
        main(["descriptors", "--out", str(tmp_path / "runs" / "curve")])

    assert raised.value.code == 2
    assert not (tmp_path / "runs" / "curve").exists()


def test_default_n_values_follow_the_brief():
    """The defaults are an option, but they must not drift silently."""
    assert DEFAULT_N_VALUES == (0, 5, 10, 20, 40, 80, 160, 320, 527)


# --------------------------------------------------------------------- descriptors


def _write_shapes(root: Path, groups: int) -> list[Record]:
    """Write one small mask per frame and give every frame a group id."""
    root.mkdir(parents=True, exist_ok=True)
    records: list[Record] = []
    for group in range(groups):
        for member in range(2):
            pose_index = group % len(POSES)
            canvas = np.zeros((128, 128), np.uint8)
            if pose_index == 0:
                cv2.rectangle(canvas, (58, 20), (70, 108), 255, -1)
            elif pose_index == 1:
                cv2.rectangle(canvas, (58, 20), (70, 108), 255, -1)
                cv2.rectangle(canvas, (10, 44), (118, 56), 255, -1)
            elif pose_index == 2:
                cv2.rectangle(canvas, (58, 20), (70, 100), 255, -1)
                cv2.rectangle(canvas, (30, 8), (98, 20), 255, -1)
            else:
                cv2.rectangle(canvas, (34, 60), (94, 108), 255, -1)
            path = root / f"g{group:02d}-{member}.png"
            cv2.imwrite(str(path), canvas)
            records.append(
                Record(
                    path=path,
                    participant="test",
                    session=f"g{group:02d}",
                    pose=POSES[pose_index],
                    frame_index=member,
                )
            )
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
def manifest_with_groups(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[Record]]:
    root = tmp_path_factory.mktemp("adapt-masks")
    records = _write_shapes(root, groups=12)
    manifest = root / "manifest.csv"
    _write_manifest(manifest, records)
    return manifest, records


def _tiny_split(tmp_path: Path) -> tuple[list[Record], list[Record], list[Record]]:
    """Three training frames, a four-frame pool and three scored frames."""
    records = _write_shapes(tmp_path / "masks", groups=5)
    return records[:3], records[3:7], records[7:10]


def test_a_descriptor_sweep_matches_brute_force_one_nearest_neighbour(tmp_path):
    """Adding N templates must equal a plain 1-NN over the concatenated template list."""
    train, pool, scored = _tiny_split(tmp_path)
    curve = run_descriptor(train, pool, scored, "raw_iou", (2,), draws=3)
    queries = prepare(scored, "raw_iou")

    for run in curve["runs"]:
        combined = list(train) + list(draw_pool(pool, 2, int(run["draw"])))
        distances = pairwise(queries, prepare(combined, "raw_iou"), "raw_iou")
        expected = np.zeros((len(POSES), len(POSES)), np.int64)
        for index, nearest in enumerate(np.argmin(distances, axis=1)):
            expected[scored[index].label, combined[int(nearest)].label] += 1
        assert run["confusion_matrix"] == expected.tolist(), run["draw"]
        assert run["accuracy"] == pytest.approx(np.trace(expected) / len(scored))
        assert run["adaptation_frames"] == 2
        assert run["class_counts"] == class_counts(draw_pool(pool, 2, int(run["draw"])))


def test_distances_to_the_training_frames_are_computed_once(tmp_path, monkeypatch):
    """Only the added columns may be recomputed per cell; the training block is fixed."""
    train, pool, scored = _tiny_split(tmp_path)
    calls: list[int] = []
    real_pairwise = pairwise

    def spy(queries, references, descriptor, *, band=1):
        calls.append(len(references))
        return real_pairwise(queries, references, descriptor, band=band)

    monkeypatch.setattr("totbb.training.adapt.pairwise", spy)
    run_descriptor(train, pool, scored, "raw_iou", (1, 2), draws=3)

    assert calls.count(len(train)) == 1, calls
    assert calls.count(1) == 3, calls
    assert calls.count(2) == 3, calls


def test_the_curve_record_lists_every_draw_and_the_pool_size_once(tmp_path):
    """N=0 and N=pool each run one cell; every other size runs every draw."""
    train, pool, scored = _tiny_split(tmp_path)
    curve = run_descriptor(train, pool, scored, "raw_iou", (0, 2, 4), draws=4)
    by_size = {row["n"]: row for row in curve["summary"]}

    assert by_size[0]["draws"] == 1
    assert by_size[2]["draws"] == 4
    assert by_size[4]["draws"] == 1
    assert [(run["n"], run["draw"]) for run in curve["runs"]].count((0, 0)) == 1
    assert [(run["n"], run["draw"]) for run in curve["runs"]].count((4, 0)) == 1
    assert all(run["class_counts"] == class_counts(draw_pool(pool, run["n"], run["draw"])) for run in curve["runs"])


def test_the_descriptor_command_writes_a_curve_accounting_for_every_draw(manifest_with_groups, tmp_path):
    """The command writes one method per descriptor, with counts and a summary."""
    manifest, _ = manifest_with_groups
    out = tmp_path / "runs" / "adaptation" / "descriptors"

    code = main(
        [
            "descriptors",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--n",
            "1",
            "2",
            "--draws",
            "2",
        ]
    )

    assert code == 0
    curve = json.loads((out / "curve.json").read_text())
    assert curve["base_run"] is None
    assert curve["settings"]["subcommand"] == "descriptors"
    assert curve["settings"]["on"] == "validation"
    assert curve["settings"]["n_values"] == [1, 2]
    assert [method["method"] for method in curve["methods"]] == list(DESCRIPTOR_NAMES)
    for method in curve["methods"]:
        assert method["recipe"]["descriptor"] == method["method"]
        assert {run["n"] for run in method["runs"]} == {1, 2}
        assert [row["n"] for row in method["summary"]] == [1, 2]
        for run in method["runs"]:
            assert set(run) >= {
                "n",
                "draw",
                "adaptation_frames",
                "class_counts",
                "accuracy",
                "macro_f1",
                "confusion_matrix",
            }
            assert sum(sum(row) for row in run["confusion_matrix"]) == curve["settings"]["scored_frames"]


# ----------------------------------------------------------------------------- CNN

GROUPS_PER_POSE = 6
FRAMES_PER_GROUP = 4


@dataclass(frozen=True)
class AdaptationSet:
    """A group split rebuilt from a synthetic manifest, and two saved runs over it."""

    manifest: Path
    split: Split
    base_run: Path
    other_split_run: Path


def _group_records(root: Path) -> list[Record]:
    """Give every synthetic frame a group id, six groups per pose, four frames each."""
    records: list[Record] = []
    for record in synthetic_records(per_class=GROUPS_PER_POSE * FRAMES_PER_GROUP, root=root):
        pose_index = POSES.index(record.pose)
        group = pose_index * GROUPS_PER_POSE + record.frame_index // FRAMES_PER_GROUP
        records.append(replace(record, session=f"g{group:02d}", frame_index=record.frame_index % FRAMES_PER_GROUP))
    return records


@pytest.fixture(scope="module")
def adaptation_set(tmp_path_factory: pytest.TempPathFactory) -> AdaptationSet:
    """One base run scored on its own group split, and one scored on four frames."""
    torch.set_num_threads(2)
    root = tmp_path_factory.mktemp("adapt-cnn")
    records = _group_records(root)
    manifest = root / "manifest.csv"
    _write_manifest(manifest, records)
    split = split_groups(records)

    base = root / "base"
    fine_tune(
        split.train,
        split.validation,
        split.test,
        base,
        seed=0,
        unfreeze_blocks=1,
        stage1_epochs=1,
        stage2_epochs=1,
        device="cpu",
        pretrained=False,
    )
    other = root / "other-split"
    fine_tune(
        split.train,
        split.validation,
        split.train[:4],
        other,
        seed=0,
        unfreeze_blocks=1,
        stage1_epochs=1,
        stage2_epochs=1,
        device="cpu",
        pretrained=False,
    )
    return AdaptationSet(manifest=manifest, split=split, base_run=base, other_split_run=other)


def _cnn_sweep(
    adaptation_set: AdaptationSet,
    n_values: tuple[int, ...] = (0, 4),
    draws: int = 2,
    **options,
) -> dict[str, Any]:
    options.setdefault("epochs", 1)
    options.setdefault("lr", 1e-4)
    options.setdefault("unfreeze_blocks", 1)
    return run_cnn(
        adaptation_set.base_run,
        adaptation_set.manifest,
        adaptation_set.split.validation,
        adaptation_set.split.adaptation_pool,
        n_values,
        draws,
        **options,
    )


def test_the_zero_cell_equals_the_rescored_base_model(adaptation_set):
    """N=0 must be the saved model itself, not a model that trained on nothing."""
    expected = score_model(load_model(adaptation_set.base_run), adaptation_set.split.validation)
    method = _cnn_sweep(adaptation_set, n_values=(0,), draws=1)
    run = method["runs"][0]

    assert run["n"] == 0
    assert run["adaptation_frames"] == 0
    assert run["class_counts"] == dict.fromkeys(POSES, 0)
    assert run["accuracy"] == pytest.approx(expected["accuracy"])
    assert run["confusion_matrix"] == expected["confusion_matrix"]
    record = json.loads((adaptation_set.base_run / "run.json").read_text())
    assert run["accuracy"] == pytest.approx(record["selection"]["best_val_accuracy"], abs=1e-4)


def test_every_cell_reloads_the_base_weights(adaptation_set, monkeypatch):
    """A cell must start from the saved model, never from the previous cell's adaptation."""
    loaded: list[dict[str, torch.Tensor]] = []
    scored_models: list[int] = []
    real_load = adapt_module.load_model
    real_score = adapt_module.score_model

    def load_spy(run_dir):
        model = real_load(run_dir)
        loaded.append({name: value.detach().clone() for name, value in model.state_dict().items()})
        return model

    def score_spy(model, records, **options):
        scored_models.append(id(model))
        return real_score(model, records, **options)

    monkeypatch.setattr(adapt_module, "load_model", load_spy)
    monkeypatch.setattr(adapt_module, "score_model", score_spy)
    _cnn_sweep(adaptation_set)

    assert len(loaded) == 3, "one load per cell"
    assert len(scored_models) == 3, "one scored model per cell"
    assert len(set(scored_models)) == 3, "a cell scored a model object another cell had already adapted"
    base_state = real_load(adaptation_set.base_run).state_dict()
    for state in loaded:
        assert set(state) == set(base_state)
        assert all(torch.equal(state[name], base_state[name]) for name in state), "a cell did not start from the base"


def test_a_base_run_scored_on_another_split_is_refused_before_training(adaptation_set, monkeypatch):
    """The replay viewer's held-out check runs first, so a mismatched base never trains."""

    def boom(*args, **kwargs):
        raise AssertionError("training started before the held-out check")

    monkeypatch.setattr(adapt_module, "_adapt_cell", boom)
    with pytest.raises(HeldOutError):
        run_cnn(
            adaptation_set.other_split_run,
            adaptation_set.manifest,
            adaptation_set.split.validation,
            adaptation_set.split.adaptation_pool,
            (4,),
            1,
            epochs=1,
            lr=1e-4,
            unfreeze_blocks=1,
        )


def test_the_cnn_command_writes_the_base_run_and_the_curve(adaptation_set, tmp_path):
    """The command writes one cnn method, the base run it used, and the summary."""
    out = tmp_path / "runs" / "adaptation" / "cnn"

    code = main(
        [
            "cnn",
            "--base-run",
            str(adaptation_set.base_run),
            "--manifest",
            str(adaptation_set.manifest),
            "--out",
            str(out),
            "--n",
            "0",
            "4",
            "--draws",
            "2",
            "--epochs",
            "1",
            "--unfreeze-blocks",
            "1",
        ]
    )

    assert code == 0
    curve = json.loads((out / "curve.json").read_text())
    assert curve["settings"]["subcommand"] == "cnn"
    assert curve["settings"]["on"] == "validation"
    assert curve["settings"]["n_values"] == [0, 4]
    assert curve["base_run"]["dir"] == str(adaptation_set.base_run)
    method = curve["methods"][0]
    assert method["method"] == "cnn"
    assert method["recipe"]["epochs"] == 1
    assert method["recipe"]["unfreeze_blocks"] == 1
    assert [row["n"] for row in method["summary"]] == [0, 4]
    assert {row["n"]: row["draws"] for row in method["summary"]} == {0: 1, 4: 2}
    for run in method["runs"]:
        assert set(run) >= {
            "n",
            "draw",
            "adaptation_frames",
            "class_counts",
            "accuracy",
            "macro_f1",
            "confusion_matrix",
        }


def test_the_cnn_command_refuses_another_split_and_writes_nothing(adaptation_set, tmp_path):
    """A refused base run exits non-zero and leaves no curve behind."""
    out = tmp_path / "runs" / "adaptation" / "refused"

    code = main(
        [
            "cnn",
            "--base-run",
            str(adaptation_set.other_split_run),
            "--manifest",
            str(adaptation_set.manifest),
            "--out",
            str(out),
            "--n",
            "0",
        ]
    )

    assert code == 1
    assert not (out / "curve.json").exists()


# ------------------------------------------------- which frames, and which weights, a command uses


def _paths(records) -> frozenset[Path]:
    return frozenset(record.path for record in records)


@pytest.mark.parametrize("half", ["validation", "test"])
def test_the_descriptor_command_scores_the_half_it_was_asked_for_and_draws_from_the_pool(
    manifest_with_groups, tmp_path, monkeypatch, half
):
    """`--on validation` is how every setting is chosen, so it must never score the test half.

    The sizes of the two halves can coincide, so the check compares the frames themselves. The same
    spy checks that the templates are the training frames and the draws come from the pool, which a
    count in the record cannot show: the record would say 'pool' whichever set was passed.
    """
    manifest, _ = manifest_with_groups
    split = split_groups(read_manifest(manifest))
    seen: dict[str, frozenset[Path]] = {}
    real = adapt_module.run_descriptor

    def spy(train, pool, scored, *args, **kwargs):
        seen.update(train=_paths(train), pool=_paths(pool), scored=_paths(scored))
        return real(train, pool, scored, *args, **kwargs)

    monkeypatch.setattr(adapt_module, "run_descriptor", spy)

    code = main(
        [
            "descriptors",
            "--manifest",
            str(manifest),
            "--out",
            str(tmp_path / "runs" / "adaptation" / "descriptors"),
            "--descriptor",
            "raw_iou",
            "--on",
            half,
            "--n",
            "1",
            "--draws",
            "1",
        ]
    )

    assert code == 0
    assert seen["scored"] == _paths(split.validation if half == "validation" else split.test)
    assert seen["pool"] == _paths(split.adaptation_pool)
    assert seen["train"] == _paths(split.train)
    assert seen["scored"].isdisjoint(seen["pool"] | seen["train"])


@pytest.mark.parametrize("half", ["validation", "test"])
def test_the_cnn_command_scores_the_half_it_was_asked_for_and_draws_from_the_pool(
    adaptation_set, tmp_path, monkeypatch, half
):
    """The network path takes its scored set and its pool from the split, whichever half is asked for."""
    seen: dict[str, frozenset[Path]] = {}
    real = adapt_module.run_cnn

    def spy(base_run, manifest, scored, pool, *args, **kwargs):
        seen.update(scored=_paths(scored), pool=_paths(pool))
        return real(base_run, manifest, scored, pool, *args, **kwargs)

    monkeypatch.setattr(adapt_module, "run_cnn", spy)

    code = main(
        [
            "cnn",
            "--base-run",
            str(adaptation_set.base_run),
            "--manifest",
            str(adaptation_set.manifest),
            "--out",
            str(tmp_path / "runs" / "adaptation" / "cnn"),
            "--on",
            half,
            "--n",
            "4",
            "--draws",
            "1",
            "--epochs",
            "1",
            "--unfreeze-blocks",
            "1",
        ]
    )

    split = adaptation_set.split
    assert code == 0
    assert seen["scored"] == _paths(split.validation if half == "validation" else split.test)
    assert seen["pool"] == _paths(split.adaptation_pool)
    assert seen["scored"].isdisjoint(seen["pool"])


def test_a_cell_after_an_adapted_one_starts_from_the_base_not_from_the_adapted_weights(adaptation_set, monkeypatch):
    """Reload at the start is not enough: what the next cell scores must be untouched base weights at N=0.

    The sweep runs an adapted cell first and the N=0 cell second. If any state carried over, the
    N=0 model would differ from the base, because the first cell did change weights.
    """
    base = {name: value.detach().clone() for name, value in load_model(adaptation_set.base_run).state_dict().items()}
    scored: list[dict[str, torch.Tensor]] = []
    real = adapt_module.score_model

    def spy(model, records, **options):
        scored.append({name: value.detach().clone() for name, value in model.state_dict().items()})
        return real(model, records, **options)

    monkeypatch.setattr(adapt_module, "score_model", spy)
    _cnn_sweep(adaptation_set, n_values=(4, 0), draws=1)

    adapted, untouched = scored
    assert any(not torch.equal(adapted[name], base[name]) for name in base), "the adapted cell did not change"
    assert all(torch.equal(untouched[name], base[name]) for name in base), "the N=0 cell did not start from the base"


def test_batch_norm_statistics_stay_at_the_base_values_during_adaptation(adaptation_set, monkeypatch):
    """Batch statistics from a handful of frames must not leak into the running statistics.

    A normalisation layer updates its running mean and variance on every forward pass in training
    mode, whether or not its weights are open. The base values must survive a whole cell.
    """
    base = load_model(adaptation_set.base_run).state_dict()
    scored: list[dict[str, torch.Tensor]] = []
    real = adapt_module.score_model

    def spy(model, records, **options):
        scored.append({name: value.detach().clone() for name, value in model.state_dict().items()})
        return real(model, records, **options)

    monkeypatch.setattr(adapt_module, "score_model", spy)
    _cnn_sweep(adaptation_set, n_values=(4,), draws=1)

    running = [name for name in base if name.endswith(("running_mean", "running_var"))]
    assert running, "the model has no batch-norm statistics to check"
    for name in running:
        assert torch.equal(scored[0][name], base[name]), f"{name} moved during adaptation"
