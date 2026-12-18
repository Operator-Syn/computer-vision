"""Tests for loading a saved run and preprocessing one frame for it.

These pin the two things that would otherwise mislabel every frame without an
error: the tensor handed to the network has to be the tensor training built, and
the loaded network has to be the one that was saved.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="predictor tests need the train dependency group")

from totbb.data.dataset import POSES, split  # noqa: E402
from totbb.inference.predict import Smoother, load_model, predict, preprocess  # noqa: E402
from totbb.training.train import (  # noqa: E402
    MaskDataset,
    build_model,
    fine_tune,
    normalise_batch,
    synthetic_records,
)


def _mask(path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert mask is not None
    return mask


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory):
    """A saved run on synthetic shapes, with one raw mask to score."""
    torch.set_num_threads(2)
    root = tmp_path_factory.mktemp("masks")
    records = synthetic_records(per_class=8, root=root)
    result = split(records)
    run_dir = tmp_path_factory.mktemp("run") / "model"
    fine_tune(
        result.train,
        result.validation,
        result.test,
        run_dir,
        seed=0,
        unfreeze_blocks=1,
        stage1_epochs=1,
        stage2_epochs=1,
        device="cpu",
        pretrained=False,
    )
    record = json.loads((run_dir / "run.json").read_text())
    return run_dir, record, _mask(result.test[0].path)


def test_preprocess_builds_the_tensor_training_built(tmp_path):
    """One mask through the predictor must equal the training dataset's own tensor.

    The stored mask is 128x128 and the network eats 224x224, so a predictor that
    forgets the nearest-neighbour resize, or normalises with different constants,
    differs here instead of quietly mislabelling a demo.
    """
    record = synthetic_records(per_class=2, root=tmp_path / "masks")[0]
    mask = _mask(record.path)
    assert mask.shape == (128, 128)

    stored, _ = MaskDataset([record], raw=True, packed=True)[0]
    training = normalise_batch(stored.unsqueeze(0))[0]

    tensor = preprocess(mask)

    assert tensor.dtype == torch.float32
    assert tensor.shape == training.shape
    assert torch.equal(tensor, training)


def test_preprocess_refuses_a_mask_that_is_not_uint8_grey():
    """A colour or float frame is a caller bug, not something to guess at."""
    with pytest.raises(ValueError):
        preprocess(torch.zeros(128, 128, 3, dtype=torch.uint8).numpy())


def test_loader_reproduces_the_saved_logits(trained_run):
    """The rebuilt network and the saved state dictionary give identical outputs."""
    run_dir, record, mask = trained_run

    model = load_model(run_dir)

    rebuilt = build_model(record["recipe"]["unfreeze_blocks"], pretrained=False)
    rebuilt.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
    rebuilt.eval()

    inputs = preprocess(mask).unsqueeze(0)
    with torch.inference_mode():
        assert torch.equal(model(inputs), rebuilt(inputs))
    assert model.training is False
    assert {parameter.device.type for parameter in model.parameters()} == {"cpu"}


def test_predict_returns_four_probabilities_that_sum_to_one(trained_run):
    """A prediction is a distribution in POSES order, and its pose is the peak."""
    _, _, mask = trained_run
    model = load_model(trained_run[0])

    prediction = predict(model, mask)

    assert len(prediction.probabilities) == len(POSES)
    assert sum(prediction.probabilities) == pytest.approx(1.0, abs=1e-6)
    peak = max(range(len(POSES)), key=lambda index: prediction.probabilities[index])
    assert prediction.pose == POSES[peak]
    assert prediction.probability == pytest.approx(prediction.probabilities[peak])
    assert all(0.0 <= value <= 1.0 for value in prediction.probabilities)


def test_smoother_averages_the_last_k_probability_vectors():
    """A hand-made sequence pins the rule: the mean of a fixed-length window."""
    smoother = Smoother(window=3)

    first = smoother.update((0.7, 0.1, 0.1, 0.1))
    assert first.pose == "standing"
    assert first.probabilities == pytest.approx((0.7, 0.1, 0.1, 0.1))

    second = smoother.update((0.1, 0.6, 0.2, 0.1))
    assert second.pose == "standing"
    assert second.probabilities == pytest.approx((0.4, 0.35, 0.15, 0.1))

    third = smoother.update((0.1, 0.7, 0.1, 0.1))
    assert third.pose == "sitting"
    assert third.probabilities == pytest.approx((0.3, 1.4 / 3, 0.4 / 3, 0.1))

    fourth = smoother.update((0.6, 0.2, 0.1, 0.1))
    assert fourth.pose == "sitting"
    assert fourth.probabilities == pytest.approx((0.8 / 3, 1.5 / 3, 0.4 / 3, 0.1))

    smoother.reset()
    assert smoother.update((0.0, 0.0, 1.0, 0.0)).pose == "bending"


def test_smoother_rejects_an_impossible_window_or_vector():
    """Silent clamping would make the documented K untrue."""
    with pytest.raises(ValueError):
        Smoother(window=0)
    with pytest.raises(ValueError):
        Smoother(window=3).update((0.5, 0.5))


def test_loader_attaches_temperature_and_predict_applies_it(trained_run):
    """A loaded run carries a temperature; predict scales the logits before softmax."""
    run_dir, _, mask = trained_run
    model = load_model(run_dir)

    assert model.temperature == 1.0
    before = predict(model, mask)
    raw = model(preprocess(mask).unsqueeze(0))[0]
    assert before.probabilities == tuple(torch.softmax(raw, dim=0).tolist())

    setattr(model, "temperature", 2.0)  # noqa: B010 - loaded nn.Module has no declared temperature attribute
    after = predict(model, mask)
    expected = torch.softmax(raw / 2.0, dim=0).tolist()
    assert after.pose == before.pose
    assert after.probabilities == pytest.approx(tuple(float(value) for value in expected))


def test_loader_says_which_recipe_key_is_missing(tmp_path):
    """A record that cannot rebuild the network must name what it lacks."""
    (tmp_path / "run.json").write_text(json.dumps({"recipe": {}, "test": {"classes": list(POSES)}}))
    (tmp_path / "model.pt").write_bytes(b"")

    with pytest.raises(ValueError, match="unfreeze_blocks"):
        load_model(tmp_path)
