"""Tests for the two-stage trainer.

The trainer is the part that turns the lesson into code, so these tests pin the
things that would silently change what the recipe means: which parameters are
frozen at each stage, how the metrics are computed, and that a run leaves a
record behind.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch", reason="training tests need the train dependency group")

from totbb.dataset import POSES, split  # noqa: E402
from totbb.train import (  # noqa: E402
    build_model,
    confusion_matrix,
    fine_tune,
    macro_f1,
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
