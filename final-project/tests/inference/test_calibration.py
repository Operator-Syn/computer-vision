"""Tests for single-temperature calibration, its record block, and its use in inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="calibration inference tests need the train dependency group")

from torch import Tensor, nn  # noqa: E402

from totbb.data.dataset import POSES  # noqa: E402
from totbb.inference.predict import load_model, predict  # noqa: E402


def _nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    scaled = logits / temperature
    peak = scaled.max(axis=1, keepdims=True)
    log_normaliser = peak + np.log(np.exp(scaled - peak).sum(axis=1, keepdims=True))
    log_probabilities = scaled - log_normaliser
    return float(-np.mean(log_probabilities[np.arange(len(labels)), labels]))


class FixedLogitsModel(nn.Module):
    """A stand-in network that returns the same logits for every frame."""

    temperature: float = 1.0

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.logits = torch.tensor(logits, dtype=torch.float32)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.logits.repeat(inputs.shape[0], 1)


def _write_run(run_dir: Path, calibration: object, model: nn.Module) -> None:
    record: dict[str, object] = {"recipe": {"unfreeze_blocks": 0}, "test": {"classes": list(POSES)}}
    if calibration is not None:
        record["calibration"] = calibration
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    torch.save(model.state_dict(), run_dir / "model.pt")


def test_fit_temperature_recovers_a_known_temperature_and_lowers_nll() -> None:
    from totbb.inference.calibration import fit_temperature

    target = 2.0
    x = target * np.log(3.0)
    logits = np.array([[x, 0.0, 0.0, 0.0]] * 4, dtype=np.float64)
    labels = np.array([0, 0, 1, 1], dtype=np.int64)

    fitted = fit_temperature(logits, labels)

    assert fitted == pytest.approx(target, rel=1e-9)
    assert _nll(logits, labels, fitted) < _nll(logits, labels, 1.0)


@pytest.mark.parametrize("target", [0.5, 1.0, 2.0, 5.0])
def test_every_fitted_temperature_is_positive(target: float) -> None:
    from totbb.inference.calibration import fit_temperature

    rng = np.random.default_rng(3)
    logits = rng.normal(0.0, target, size=(200, 4))
    labels = rng.integers(0, 4, size=200)

    fitted = fit_temperature(logits, labels)

    assert fitted > 0.0
    assert np.isfinite(fitted)


def test_fit_temperature_refuses_empty_mismatched_or_out_of_range_input() -> None:
    from totbb.inference.calibration import fit_temperature

    logits = np.zeros((3, 4), dtype=np.float64)

    with pytest.raises(ValueError):
        fit_temperature(np.zeros((0, 4), dtype=np.float64), np.zeros(0, dtype=np.int64))
    with pytest.raises(ValueError):
        fit_temperature(logits, np.array([0, 1], dtype=np.int64))
    with pytest.raises(ValueError):
        fit_temperature(logits, np.array([0, 1, 4], dtype=np.int64))
    with pytest.raises(ValueError):
        fit_temperature(logits, np.array([0, 1, -1], dtype=np.int64))


@pytest.mark.parametrize("record", [{}, {"calibration": None}])
def test_temperature_of_defaults_to_one_when_absent(record: dict[str, object]) -> None:
    from totbb.inference.calibration import temperature_of

    assert temperature_of(record) == 1.0


def test_temperature_of_reads_a_valid_block() -> None:
    from totbb.inference.calibration import temperature_of

    record = {"calibration": {"method": "temperature", "temperature": 1.595}}
    assert temperature_of(record) == 1.595


@pytest.mark.parametrize(
    "block",
    [
        [],
        {"method": "platt", "temperature": 1.0},
        {"temperature": 1.0},
        {"method": "temperature"},
        {"method": "temperature", "temperature": 0},
        {"method": "temperature", "temperature": -1.5},
        {"method": "temperature", "temperature": float("nan")},
        {"method": "temperature", "temperature": float("inf")},
        {"method": "temperature", "temperature": "1.5"},
        {"method": "temperature", "temperature": True},
    ],
)
def test_temperature_of_refuses_a_malformed_block(block: object) -> None:
    from totbb.inference.calibration import temperature_of

    with pytest.raises(ValueError, match="calibration"):
        temperature_of({"calibration": block})


def test_predict_scales_logits_by_model_temperature() -> None:
    model = FixedLogitsModel([2.0, 0.0, 0.0, 0.0])
    mask = np.zeros((128, 128), dtype=np.uint8)

    model.temperature = 1.0
    at_one = predict(model, mask)
    model.temperature = 2.0
    at_two = predict(model, mask)

    logits = torch.tensor([2.0, 0.0, 0.0, 0.0])
    assert at_one.probabilities == tuple(torch.softmax(logits, dim=0).tolist())
    expected = torch.softmax(logits / 2.0, dim=0).tolist()
    assert at_two.probabilities == pytest.approx(tuple(float(value) for value in expected))
    assert at_two.pose == at_one.pose == POSES[0]
    assert at_two.probability < at_one.probability


def test_load_model_attaches_the_record_temperature_and_defaults_to_one(tmp_path: Path) -> None:
    from totbb.training.train import build_model

    model = build_model(0, num_classes=len(POSES), pretrained=False)
    calibrated = tmp_path / "calibrated"
    plain = tmp_path / "plain"
    _write_run(calibrated, {"method": "temperature", "temperature": 2.5}, model)
    _write_run(plain, None, model)

    assert load_model(calibrated).temperature == 2.5
    assert load_model(plain).temperature == 1.0
