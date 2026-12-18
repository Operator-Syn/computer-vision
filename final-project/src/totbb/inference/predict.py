"""Load a saved run and score one silhouette frame with it.

The demo and the tests both need the same three things: the network that produced a
`model.pt`, the exact tensor training fed it, and a label that does not flicker. This
module holds those and nothing else.

`run.json` records the recipe the network was built from (`pretrained`,
`unfreeze_blocks`), the class order the head was trained for, and, when a run has
been calibrated, the temperature its logits are divided by before the softmax.
It does not record the split the run was scored on; `demo.py` rebuilds that and
proves it before showing a frame.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from ..data.dataset import POSES
from ..training.train import INPUT_SIZE, build_model, normalise_batch
from .calibration import temperature_of


@dataclass(frozen=True)
class Prediction:
    """One frame's label.

    Attributes:
        pose: the most likely pose name, from `POSES`.
        probability: the probability of `pose`.
        probabilities: all four probabilities, in `POSES` order.
    """

    pose: str
    probability: float
    probabilities: tuple[float, ...]


def preprocess(mask: np.ndarray, size: int = INPUT_SIZE) -> torch.Tensor:
    """Turn one uint8 grey mask into the tensor training fed the network.

    `MaskDataset` decodes a stored mask, resizes it to 224 with nearest-neighbour
    sampling when it is stored at 128, maps the bytes to float32 through the same
    0..1 table, repeats the channel three times and applies ImageNet
    normalisation. `normalise_batch` performs the last three steps, so this
    function only has to do the resize and hand it a uint8 tensor.

    Args:
        mask: a 2-D uint8 mask, normally 128x128 with values 0 and 255.
        size: the input side length the network expects.

    Returns:
        A (3, size, size) float32 tensor, bit-identical to the tensor
        `MaskDataset` produces for a stored copy of this mask.

    Raises:
        ValueError: if the array is not 2-D uint8.
    """
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("mask must be a 2-D uint8 array")
    if mask.shape[:2] != (size, size):
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    pixels = torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0).unsqueeze(0)
    return normalise_batch(pixels)[0]


def load_model(run_dir: str | Path) -> nn.Module:
    """Rebuild the network a run saved and load its weights, on the CPU.

    Args:
        run_dir: directory holding `run.json` and `model.pt`.

    Returns:
        The network in evaluation mode, on the CPU, with the run record's
        calibration temperature attached as `model.temperature` (1.0 when the
        record has no calibration block). `pretrained` is always false here:
        the run's own weights are loaded, so no download is needed and the
        result is exactly the saved checkpoint.

    Raises:
        FileNotFoundError: if either file is absent.
        ValueError: if the record lacks `recipe.unfreeze_blocks`, its class
            order differs from this module's `POSES`, in which case a loaded
            head's columns would mean different poses, or its `calibration`
            block is malformed.
    """
    run_path = Path(run_dir) / "run.json"
    weights_path = Path(run_dir) / "model.pt"
    if not run_path.is_file():
        raise FileNotFoundError(f"no run record at {run_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"no saved weights at {weights_path}")

    record = json.loads(run_path.read_text())
    recipe = record.get("recipe") or {}
    if "unfreeze_blocks" not in recipe:
        raise ValueError(
            f"{run_path} has no recipe.unfreeze_blocks, so the network cannot be rebuilt at the depth it was saved with"
        )
    classes = record.get("test", {}).get("classes")
    if classes is not None and list(classes) != list(POSES):
        raise ValueError(f"{run_path} was trained on classes {classes}, not {list(POSES)}")
    temperature = temperature_of(record)

    model = build_model(int(recipe["unfreeze_blocks"]), num_classes=len(POSES), pretrained=False)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    setattr(model, "temperature", temperature)  # noqa: B010 - nn.Module has no declared temperature attribute
    return model


def _prediction(probabilities: Sequence[float]) -> Prediction:
    """Name the peak of one probability vector, in `POSES` order."""
    values = tuple(float(value) for value in probabilities)
    index = max(range(len(values)), key=values.__getitem__)
    return Prediction(POSES[index], values[index], values)


def predict(model: nn.Module, mask: np.ndarray) -> Prediction:
    """Classify one mask.

    The model is expected in evaluation mode, which `load_model` sets; no
    gradients are recorded here. When the model carries a calibration
    temperature (set by `load_model`), the logits are divided by it before the
    softmax; a temperature of 1.0 leaves the probabilities bit-for-bit unchanged.
    The pose is always the argmax of the raw logits, which a positive
    temperature does not change.

    Args:
        model: a network from `load_model`.
        mask: a 2-D uint8 mask.

    Returns:
        The pose name, its probability and all four probabilities.

    Raises:
        ValueError: if the network does not emit one logit per pose.
    """
    with torch.inference_mode():
        logits = model(preprocess(mask).unsqueeze(0))
    if logits.shape[-1] != len(POSES):
        raise ValueError(f"model emits {logits.shape[-1]} outputs, expected {len(POSES)}")
    temperature = float(getattr(model, "temperature", 1.0))
    if temperature != 1.0:
        logits = logits / temperature
    return _prediction(torch.softmax(logits, dim=1)[0].tolist())


class Smoother:
    """Average the last `window` probability vectors, so a label stops flickering.

    The rule is the plain mean of the vectors still in the window, in arrival
    order, with no weighting. At the demo's three frames per second a window of
    five covers about 1.7 seconds: long enough to outlast a single bad frame and
    short enough that a real pose change is shown within two frames. The mean of
    distributions is itself a distribution, so the smoothed confidence can still
    be read as one.

    Attributes:
        window: how many recent vectors are averaged.
    """

    def __init__(self, window: int = 5):
        if window < 1:
            raise ValueError(f"window must be at least 1, got {window}")
        self.window = window
        self._history: deque[tuple[float, ...]] = deque(maxlen=window)

    def update(self, probabilities: Sequence[float]) -> Prediction:
        """Add one vector and return the mean of the window, including it.

        Raises:
            ValueError: if the vector does not hold one value per pose.
        """
        vector = tuple(float(value) for value in probabilities)
        if len(vector) != len(POSES):
            raise ValueError(f"expected {len(POSES)} probabilities, got {len(vector)}")
        self._history.append(vector)
        count = len(self._history)
        mean = tuple(sum(column) / count for column in zip(*self._history, strict=True))
        return _prediction(mean)

    def reset(self) -> None:
        """Forget the window, so pauses or a new sequence do not carry labels over."""
        self._history.clear()
