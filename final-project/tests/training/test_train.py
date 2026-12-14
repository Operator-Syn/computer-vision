"""Tests for the two-stage trainer.

The trainer is the part that turns the lesson into code, so these tests pin the
things that would silently change what the recipe means: which parameters are
frozen at each stage, how the metrics are computed, and that a run leaves a
record behind.
"""

from __future__ import annotations

import itertools
import json

import pytest

torch = pytest.importorskip("torch", reason="training tests need the train dependency group")

from totbb.data.dataset import POSES, split  # noqa: E402
from totbb.training.train import (  # noqa: E402
    STAGE1_LR,
    STAGE2_LR,
    MaskCache,
    MaskDataset,
    _make_optimizer,
    _make_stage2_scheduler,
    _regularisation_diagnostics,
    build_model,
    confusion_matrix,
    fine_tune,
    macro_f1,
    set_head_dropout,
    synthetic_records,
    trainable_parameters,
)


def test_stage_one_freezes_the_backbone():
    """A stage-1 model must have gradients in the head only."""
    model = build_model(unfreeze_blocks=0, pretrained=False)

    backbone = [p for name, p in model.named_parameters() if not name.startswith("classifier")]
    head = [p for name, p in model.named_parameters() if name.startswith("classifier")]

    assert not any(p.requires_grad for p in backbone)
    assert all(p.requires_grad for p in head)
    assert trainable_parameters(model) == sum(p.numel() for p in head)


def test_full_unfreeze_trains_everything():
    """Thirteen blocks is the whole backbone, so every parameter is trainable."""
    model = build_model(unfreeze_blocks=13, pretrained=False)

    total = sum(p.numel() for p in model.parameters())

    assert trainable_parameters(model) == total


def test_deeper_unfreeze_trains_more():
    """Unfreeze depth has to be monotone, or the ablation means nothing."""
    counts = [trainable_parameters(build_model(n, pretrained=False)) for n in (0, 2, 4, 8)]

    assert counts == sorted(counts)
    assert counts[0] < counts[-1]


def test_unfreeze_depth_out_of_range():
    """A negative or oversized depth is a caller bug, not a silent clamp."""
    with pytest.raises(ValueError):
        build_model(unfreeze_blocks=-1, pretrained=False)
    with pytest.raises(ValueError):
        build_model(unfreeze_blocks=14, pretrained=False)


def test_head_width_matches_the_class_count():
    """The classifier must emit one logit per pose, in POSES order."""
    model = build_model(unfreeze_blocks=0, pretrained=False)
    logits = model(torch.zeros(2, 3, 224, 224))

    assert logits.shape == (2, len(POSES))


def test_confusion_matrix_indexes_true_by_predicted():
    """The matrix is [true][predicted]; swapping the axes hides a class collapse."""
    matrix = confusion_matrix([0, 1, 1], [0, 0, 1], num_classes=2)

    assert matrix == [[1, 1], [0, 1]]
    assert matrix[1][0] == 0, "true class 1 was never predicted as 0"


def test_macro_f1_perfect_is_one():
    """A clean run scores 1.0, so the metric is not quietly capped."""
    matrix = [[5, 0], [0, 5]]

    assert macro_f1(matrix) == pytest.approx(1.0)


def test_macro_f1_collapse_is_harsher_than_accuracy():
    """Predicting one class everywhere scores 0.25 on accuracy and 0.10 on macro-F1.

    That gap is the reason both are reported: accuracy alone makes a total
    collapse look like a quarter-decent model.
    """
    matrix = [[5, 0, 0, 0], [5, 0, 0, 0], [5, 0, 0, 0], [5, 0, 0, 0]]

    assert macro_f1(matrix) == pytest.approx(0.1)


def test_synthetic_records_are_two_sessions_of_four_classes():
    """The smoke set must be splittable, or it cannot stand in for a capture."""
    records = synthetic_records(per_class=6)

    assert len(records) == 24
    assert {r.pose for r in records} == set(POSES)
    assert len({r.session for r in records}) == 2
    assert all(r.path.exists() for r in records)


def test_fine_tune_warns_when_the_set_is_too_small(tmp_path):
    """A run this small must say so in its own record, not just in the docs."""
    records = synthetic_records(per_class=10)
    result = split(records)

    record = fine_tune(
        result.train,
        result.validation,
        result.test,
        tmp_path,
        seed=0,
        unfreeze_blocks=1,
        stage1_epochs=1,
        stage2_epochs=1,
        pretrained=False,
    )

    assert any("too small" in note or "below a few hundred" in note for note in record["diagnostics"])


def test_fine_tune_writes_a_record(tmp_path):
    """One abbreviated run must produce the artifact the report reads from."""
    records = synthetic_records(per_class=8)
    result = split(records)

    record = fine_tune(
        result.train,
        result.validation,
        result.test,
        tmp_path,
        seed=0,
        unfreeze_blocks=1,
        stage1_epochs=1,
        stage2_epochs=1,
        pretrained=False,
    )

    saved = json.loads((tmp_path / "run.json").read_text())

    assert (tmp_path / "model.pt").exists()
    assert 0.0 <= record["test"]["accuracy"] <= 1.0
    assert sum(sum(row) for row in record["test"]["confusion_matrix"]) == len(result.test)
    assert record["recipe"]["early_stopping"] is False
    assert saved["selection"]["on"] == "validation accuracy"
    assert len(saved["history"]) == 2
    assert {epoch["stage"] for epoch in saved["history"]} == {1, 2}


def _run(out_dir, **options):
    """Run the abbreviated recipe the regression tests share.

    These tests compare two runs for exact equality, so they ask for deterministic kernels.
    A run left at the default is free to vary, and one test below says so.
    """
    options.setdefault("deterministic", True)
    result = split(synthetic_records(per_class=12))
    return fine_tune(
        result.train,
        result.validation,
        result.test,
        out_dir,
        seed=0,
        unfreeze_blocks=1,
        stage1_epochs=1,
        stage2_epochs=1,
        device="cpu",
        pretrained=False,
        **options,
    )


def _comparable(record):
    """Return the parts of a record that must reproduce, without wall-clock time."""
    history = [{k: v for k, v in epoch.items() if k != "seconds"} for epoch in record["history"]]
    return history, record["test"], record["selection"]


def test_a_deterministic_run_repeats_exactly(tmp_path):
    """Two runs with one seed and deterministic kernels agree on everything but the clock."""
    first = _run(tmp_path / "a")
    second = _run(tmp_path / "b")

    assert _comparable(first) == _comparable(second)
    assert first["test"]["confusion_matrix"] == second["test"]["confusion_matrix"]


def test_explicit_defaults_equal_omitted_arguments(tmp_path):
    """Spelling out the new defaults must not change a single metric."""
    omitted = _run(tmp_path / "a")
    explicit = _run(
        tmp_path / "b", label_smoothing=0.0, weight_decay=0.0, head_dropout=None, stage2_schedule="constant"
    )

    assert _comparable(omitted) == _comparable(explicit)


def test_label_smoothing_changes_the_loss(tmp_path):
    """Smoothed targets give a different loss from hard targets on the same weights."""
    plain = _run(tmp_path / "a")
    smoothed = _run(tmp_path / "b", label_smoothing=0.1)

    assert smoothed["history"][0]["train_loss"] != plain["history"][0]["train_loss"]
    assert smoothed["history"][0]["val_loss"] != plain["history"][0]["val_loss"]
    assert smoothed["recipe"]["label_smoothing"] == 0.1


def test_adamw_is_used_only_when_weight_decay_is_positive(tmp_path, monkeypatch):
    """Weight decay switches both stages to AdamW; zero keeps plain Adam."""
    params = [torch.nn.Parameter(torch.zeros(1))]

    assert type(_make_optimizer(params, 1e-3, 0.0)) is torch.optim.Adam
    decayed = _make_optimizer(params, 1e-3, 0.01)
    assert type(decayed) is torch.optim.AdamW
    assert decayed.param_groups[0]["weight_decay"] == 0.01

    built = []

    class Spy(torch.optim.AdamW):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(torch.optim, "AdamW", Spy)
    record = _run(tmp_path, weight_decay=0.05)

    assert next(o.param_groups[0]["lr"] for o in built) == STAGE1_LR
    assert len(built) == 2, "one optimizer per stage"
    assert all(o.param_groups[0]["weight_decay"] == 0.05 for o in built)
    assert record["recipe"]["weight_decay"] == 0.05


def test_optimizer_axis_selects_the_torch_class():
    """The optimiser is an axis of the trial grid, not a fixed choice."""
    params = [torch.nn.Parameter(torch.zeros(1))]

    assert type(_make_optimizer(params, 1e-3, 0.0, "adam")) is torch.optim.Adam
    assert type(_make_optimizer(params, 1e-3, 0.0, "adamw")) is torch.optim.AdamW
    sgd = _make_optimizer(params, 1e-3, 0.0, "sgd")
    assert type(sgd) is torch.optim.SGD
    assert sgd.param_groups[0]["momentum"] == 0.9
    assert type(_make_optimizer(params, 1e-3, 0.0, "rmsprop")) is torch.optim.RMSprop
    with pytest.raises(ValueError, match="optimizer must be one of"):
        _make_optimizer(params, 1e-3, 0.0, "lamb")


def test_current_generation_optimizers_are_wired():
    """The option set must not stop at the 2014 optimisers.

    NAdam is wired with decoupled weight decay, because plain NAdam's weight decay is the
    coupled form the AdamW argument rules out, and NAdamW is the family current benchmark
    suites use as their baseline.
    """
    params = [torch.nn.Parameter(torch.zeros(1))]

    nadam = _make_optimizer(params, 1e-3, 0.01, "nadam")
    assert type(nadam) is torch.optim.NAdam
    assert nadam.defaults["decoupled_weight_decay"] is True
    assert nadam.defaults["weight_decay"] == 0.01

    assert type(_make_optimizer(params, 1e-3, 0.0, "radam")) is torch.optim.RAdam
    assert type(_make_optimizer(params, 1e-3, 0.0, "adafactor")) is torch.optim.Adafactor


def test_optimizer_reaches_the_recorded_run(tmp_path):
    """A record says which optimiser trained it, so the grid row is readable later."""
    record = _run(tmp_path, optimizer="sgd")

    assert record["recipe"]["optimizer"] == "sgd"
    assert record["recipe"]["stage2"]["lr"] == STAGE2_LR


def test_optimizer_default_stays_adam(tmp_path):
    """The default must not move, or every earlier run stops reproducing."""
    assert _run(tmp_path)["recipe"]["optimizer"] == "adam"


def test_augmentation_strength_reaches_the_dataset(tmp_path):
    """The ranges must be settable per run, not frozen in the augmentation module.

    Same seed, same frames, so the random draws match and the only difference is the
    strength. If the setting were ignored the two datasets would agree everywhere.
    """
    result = split(synthetic_records(per_class=12, root=tmp_path / "masks"))
    weak = MaskDataset(
        result.train,
        augment=True,
        seed=0,
        raw=True,
        packed=True,
        aug_rotation_deg=0.0,
        aug_zoom=0.0,
        aug_shift=0.0,
    )
    strong = MaskDataset(
        result.train,
        augment=True,
        seed=0,
        raw=True,
        packed=True,
        aug_rotation_deg=45.0,
        aug_zoom=0.5,
        aug_shift=0.3,
    )

    pairs = [(weak[i][0], strong[i][0]) for i in range(len(weak))]
    assert any(not torch.equal(a, b) for a, b in pairs), "the strength setting changed nothing"


def test_augmentation_off_is_the_clean_mask(tmp_path):
    """`augment=False` hands back the stored mask untouched, so ablating it is meaningful."""
    result = split(synthetic_records(per_class=12, root=tmp_path / "masks"))
    off = MaskDataset(result.train, augment=False, raw=True, packed=True)

    for index, record in enumerate(result.train):
        clean = MaskCache._load(str(record.path), off.size)
        assert torch.equal(off[index][0], torch.from_numpy(clean).unsqueeze(0)), record.path


def test_augmentation_settings_are_recorded(tmp_path):
    """A run says how much augmentation trained it, or the grid row cannot be re-read."""
    record = _run(tmp_path, aug_rotation_deg=12.0)

    assert record["recipe"]["augment"]["on"] is True
    assert record["recipe"]["augment"]["rotation_deg"] == 12.0


def test_head_dropout_sets_p_and_default_leaves_it():
    """The existing Dropout layer takes the requested p; None leaves the library value."""
    model = build_model(0, pretrained=False)
    dropout = next(m for m in model.classifier if isinstance(m, torch.nn.Dropout))
    library_default = dropout.p

    set_head_dropout(model, 0.5)

    assert dropout.p == 0.5
    assert library_default == 0.2


def test_head_dropout_reaches_the_recorded_run(tmp_path):
    """A different dropout changes training, and the record states the setting."""
    default = _run(tmp_path / "a")
    none_dropout = _run(tmp_path / "b", head_dropout=0.0)

    assert default["recipe"]["head_dropout"] is None
    assert none_dropout["recipe"]["head_dropout"] == 0.0
    assert none_dropout["history"][0]["train_loss"] != default["history"][0]["train_loss"]


def test_cosine_decays_stage_two_rate_and_constant_does_not():
    """Cosine lowers the rate each epoch; constant holds it."""

    def rates(schedule):
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=STAGE2_LR)
        scheduler = _make_stage2_scheduler(optimizer, schedule, epochs=4)
        seen = [optimizer.param_groups[0]["lr"]]
        for _ in range(4):
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            seen.append(optimizer.param_groups[0]["lr"])
        return seen

    cosine = rates("cosine")
    constant = rates("constant")

    assert cosine[0] == STAGE2_LR
    assert all(later < earlier for earlier, later in itertools.pairwise(cosine))
    assert cosine[-1] == pytest.approx(0.0, abs=1e-12)
    assert constant == [STAGE2_LR] * 5


def test_invalid_settings_raise_value_error(tmp_path):
    """Bad regularisation settings fail before any training starts."""
    with pytest.raises(ValueError):
        _run(tmp_path, stage2_schedule="linear")
    with pytest.raises(ValueError):
        _run(tmp_path, head_dropout=1.0)
    with pytest.raises(ValueError):
        _run(tmp_path, head_dropout=-0.1)
    with pytest.raises(ValueError):
        _run(tmp_path, weight_decay=-0.01)
    with pytest.raises(ValueError):
        _run(tmp_path, label_smoothing=1.0)
    with pytest.raises(ValueError):
        set_head_dropout(build_model(0, pretrained=False), 1.5)
    assert not (tmp_path / "run.json").exists()


def test_clean_diagnostic_gap_is_train_minus_validation(tmp_path):
    """The clean train and validation scores are recorded, and the gap is in points."""
    record = _run(tmp_path)
    clean = record["diagnostics_clean"]

    assert set(clean) == {"train_accuracy", "val_accuracy", "gap_points"}
    assert clean["gap_points"] == pytest.approx(100 * (clean["train_accuracy"] - clean["val_accuracy"]), abs=0.02)
    # Eval mode on the selected checkpoint reproduces the selection score exactly.
    assert clean["val_accuracy"] == pytest.approx(record["selection"]["best_val_accuracy"])


def test_regularisation_diagnostics_fire_on_their_own_thresholds():
    """Overfitting and still-improving are separate warnings with separate triggers."""
    flat = [0.9, 0.8, 0.85]
    falling = [0.9, 0.8, 0.7]

    assert _regularisation_diagnostics(8.0, flat) == []
    assert _regularisation_diagnostics(8.01, flat)[0].startswith("overfitting:")
    still = _regularisation_diagnostics(0.0, falling)
    assert len(still) == 1 and "still improving" in still[0]
    assert len(_regularisation_diagnostics(9.0, falling)) == 2
    assert _regularisation_diagnostics(0.0, [0.5]) == [], "one epoch has no trend"


@pytest.mark.parametrize("value", ["-0.5", "-0.0001", "1.5", "2"])
def test_a_purge_outside_zero_to_one_is_refused_before_any_work(value, tmp_path):
    """F13: a negative --purge used to read as 'off' and silently disable purging."""
    from totbb.training.train import main

    with pytest.raises(SystemExit) as raised:
        main(["--smoke", f"--purge={value}", "--out", str(tmp_path / "run")])

    assert raised.value.code == 2
    assert not (tmp_path / "run").exists()


def test_a_default_run_does_not_pin_the_kernels_and_says_so_in_its_record(tmp_path):
    """Runs vary slightly by default, so the record must show the kernels were left free.

    This does not claim two default runs differ: on a CPU with this tiny model they may
    agree. It pins the switch, so a rerun on a GPU is allowed to differ and the record
    says which mode produced a number.
    """
    import torch

    free = _run(tmp_path / "free", deterministic=False)
    assert free["recipe"]["deterministic"] is False
    assert torch.are_deterministic_algorithms_enabled() is False

    pinned = _run(tmp_path / "pinned", deterministic=True)
    assert pinned["recipe"]["deterministic"] is True
    assert torch.are_deterministic_algorithms_enabled() is True

    # the switch is process-wide, so the next run in the same process must set it again
    again = _run(tmp_path / "again", deterministic=False)
    assert again["recipe"]["deterministic"] is False
    assert torch.are_deterministic_algorithms_enabled() is False


def test_the_single_run_command_exposes_the_switch_and_defaults_it_off(monkeypatch, tmp_path):
    import totbb.training.train as train

    seen = {}

    def fake_fine_tune(*args, **kwargs):
        seen.update(kwargs)
        return {"test": {"accuracy": 0.0, "macro_f1": 0.0}, "selection": {}, "history": [], "recipe": {}}

    monkeypatch.setattr(train, "fine_tune", fake_fine_tune)
    train.main(["--smoke", "--out", str(tmp_path / "x" / "a")])
    assert seen["deterministic"] is False

    train.main(["--smoke", "--deterministic", "--out", str(tmp_path / "x" / "b")])
    assert seen["deterministic"] is True
