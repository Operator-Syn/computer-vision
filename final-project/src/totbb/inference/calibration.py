"""Single-temperature calibration of a classifier's confidences.

A temperature `T` rescales the logits before the softmax: `softmax(logits / T)`.
It leaves the argmax prediction unchanged and only changes how confident the
probabilities look. `fit_temperature` finds the `T > 0` that minimises the mean
negative log-likelihood on a validation sample; `temperature_of` reads the
calibration block a run record stores, defaulting to 1.0 so older runs without
one keep working unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real
from typing import cast

import numpy as np

from ..data.dataset import POSES


def _validate(logits: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert and check the inputs, naming the first problem found."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] != len(POSES):
        raise ValueError(f"logits must be a non-empty (n, {len(POSES)}) array, got shape {z.shape}")
    if y.ndim != 1 or y.shape[0] != z.shape[0]:
        raise ValueError(f"labels must hold one value per logit row: got {y.shape} for {z.shape[0]} rows")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"labels must be integers, got dtype {y.dtype}")
    if np.any((y < 0) | (y >= len(POSES))):
        raise ValueError(f"labels must be in 0..{len(POSES) - 1}, got {y.tolist()}")
    return z, y.astype(np.int64)


def _mean_nll(z: np.ndarray, y: np.ndarray, beta: float) -> float:
    """Mean negative log-likelihood of `softmax(beta * z)` against `y`."""
    scaled = beta * z
    peak = scaled.max(axis=1, keepdims=True)
    log_normaliser = peak + np.log(np.exp(scaled - peak).sum(axis=1, keepdims=True))
    rows = np.arange(z.shape[0])
    return float(np.mean(log_normaliser[:, 0] - scaled[rows, y]))


def _slope(z: np.ndarray, y: np.ndarray, beta: float) -> float:
    """Derivative of the mean NLL with respect to `beta = 1 / T`."""
    scaled = beta * z
    peak = scaled.max(axis=1, keepdims=True)
    weights = np.exp(scaled - peak)
    probabilities = weights / weights.sum(axis=1, keepdims=True)
    expected = (probabilities * z).sum(axis=1)
    rows = np.arange(z.shape[0])
    return float(np.mean(expected - z[rows, y]))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Return the positive temperature that minimises mean NLL.

    The NLL as a function of `beta = 1 / T` is convex, so its derivative is
    non-decreasing. The derivative is bracketed from `beta = 0` upwards and the
    root is found by deterministic bisection. No external optimiser is needed.

    Args:
        logits: an `(n, len(POSES))` array of raw logits.
        labels: an `(n,)` integer array of class indices in `0..3`.

    Returns:
        The fitted temperature `T > 0`.

    Raises:
        ValueError: if the input is empty, the lengths disagree, or a label is
            outside `0..3`.
    """
    z, y = _validate(logits, labels)
    if _slope(z, y, 0.0) >= 0.0:
        return 1.0
    low = 0.0
    high = 1.0
    while _slope(z, y, high) <= 0.0:
        high *= 2.0
        if high > 1e6:
            return 1.0 / high
    for _ in range(200):
        middle = 0.5 * (low + high)
        if _slope(z, y, middle) < 0.0:
            low = middle
        else:
            high = middle
    return 1.0 / (0.5 * (low + high))


def temperature_of(record: Mapping[str, object]) -> float:
    """Read the temperature stored in a run record, or 1.0 when it has none.

    Args:
        record: a parsed `run.json` mapping.

    Returns:
        The stored temperature, or 1.0 when the record has no calibration block
        (or its value is None).

    Raises:
        ValueError: if a calibration block is present but not a mapping with
            `"method": "temperature"` and a positive finite numeric
            `"temperature"`.
    """
    block = record.get("calibration")
    if block is None:
        return 1.0
    if not isinstance(block, Mapping):
        raise ValueError(f"record calibration must be a mapping, got {type(block).__name__}")
    mapping = cast(Mapping[str, object], block)
    method = mapping.get("method")
    if method != "temperature":
        raise ValueError(f"record calibration method must be 'temperature', got {method!r}")
    value = mapping.get("temperature")
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"record calibration temperature must be a positive finite number, got {value!r}")
    temperature = float(value)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"record calibration temperature must be a positive finite number, got {value!r}")
    return temperature
