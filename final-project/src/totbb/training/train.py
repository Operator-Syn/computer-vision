"""Two-stage transfer fine-tuning for a small silhouette dataset.

The recipe follows from the size of the data, and the reasons are written here because
the numbers alone do not explain them. `docs/method/05-training-process.md`, section 6,
has the full list.

**Stage 1 before stage 2.** The backbone starts frozen and only the new head is trained,
at a normal learning rate. The head starts from random weights, so training it through a
moving backbone sends large, mostly wrong gradients into features that were already good.
Training the head alone first lets it settle. In the recorded runs it reaches about 0.72
validation accuracy on its own, and stage 2 then takes it to about 0.91.

**Open only the tail.** The early blocks learn generic edges and textures, and only the last
few are specific to the task. With a few thousand training frames, opening more blocks adds
trainable parameters, and so room to memorise, without adding information, and it costs
time. The depth of 4 of 13 blocks is a judgement: it has not been swept here.

**The optimiser is an axis, not a decision to skip — and the options in it expire.** Adam is the
default. The choice is available as `--optimizer` (`adam`, `adamw`, `sgd`, `rmsprop`, `nadam`,
`radam`, `adafactor`) and belongs in a trial grid with the unfreeze depth and the learning rate,
because a fine-tuning procedure that never varies the optimiser has not checked the axis it
inherited. The list is the current PyTorch set, not the 2014 one: `nadam` is NAdam with decoupled
weight decay (the NAdamW that 2026 benchmark suites use as their baseline), `radam` rectifies the
first steps, `adafactor` trades a little accuracy for row/column statistics instead of two full
buffers. Two rivals are deliberately absent: Muon orthogonalises 2-D matrices only, so it needs a
hybrid with AdamW for the rest of the parameters, and published fine-tuning comparisons put AdamW
ahead of it once the pretrained model has seen a lot of data; Lion wants a learning rate 3-10
times smaller and degrades at small batch. One caveat on reading any of it: a test set of a few
hundred frames can only resolve a difference of several points (447 frames resolve 6.6), so an
optimiser gap will usually sit inside the noise and cannot be ranked.

Two traps. Early stopping on a small fixed epoch budget can fire on an ordinary dip and cut
the only training that will happen, so the full budget runs and the best checkpoint is kept.
And validation and test can rank two close runs in opposite orders (here seed 2 had the best
validation score and seed 0 the best test score), so this trainer selects on validation,
reports test once, and states the gap below which two runs cannot be told apart.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import random
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ...data.audit import audit_split, format_audit
from .augment import MAX_ROTATION_DEG, MAX_SHIFT, MAX_ZOOM, MORPH_CHANCE, augment_mask
from ...data.dataset import POSES, Record, read_manifest, split, split_groups
from .layout import LayoutError, require_experiment_folder

if TYPE_CHECKING:
    from torchvision.models import MobileNetV3

# Input side length. Masks are stored at 128; the pretrained backbone was trained
# on 224, so the mask is upsampled rather than the network being starved of
# receptive field. Upsampling a binary mask costs nothing but time.
INPUT_SIZE = 224

# Default unfreeze depth, in feature blocks. MobileNetV3-Small has 13. Four is a
# judgement and not a tuned value: the early blocks are generic, so opening more adds
# room to memorise more than it adds information, and it keeps each epoch cheap.
DEFAULT_UNFREEZE_BLOCKS = 4

# Stage 1: head only, at a rate that is safe because the backbone is not moving.
STAGE1_LR = 1e-3
STAGE1_EPOCHS = 5

# Stage 2: a small slice of the backbone, at a rate low enough not to destroy
# pretrained features on a few hundred images.
STAGE2_LR = 7e-5
STAGE2_EPOCHS = 10

STAGE2_SCHEDULES = ("constant", "cosine")

# A clean train-validation gap above this many points is reported as overfitting.
# The clean figure is used, not the logged one, because the logged training
# accuracy is measured with augmentation and dropout active and understates it.
OVERFIT_GAP_POINTS = 8.0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed every generator the run touches, and say whether the kernels may vary.

    The seed fixes the starting weights of the new layers, the shuffle order and the
    augmentation draws. With `deterministic` off, which is the default, the GPU kernels
    are left free to vary, so two runs with the same seed and the same recipe finish
    with slightly different accuracies, as an ordinary training run does. That spread
    is real, and the procedure measures it by repeating each recipe and reporting the
    mean and the range rather than one number. With `deterministic` on, Torch is asked
    for deterministic kernels and a rerun repeats exactly; the tests that compare two
    code paths bit for bit need that.

    Both branches set the Torch switches explicitly, because they are process-wide and
    would otherwise carry over from an earlier run in the same process.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    torch.backends.cudnn.deterministic = deterministic


DEFAULT_CACHE_BYTES = 512 * 1024 * 1024


class MaskCache:
    """A bounded, process-level cache of decoded and resized uint8 masks.

    Keyed by (absolute path string, size). Stores the array exactly as the
    dataset used to build it: `cv2.imread` grayscale, then a nearest-neighbour
    resize when the stored size differs. Only un-augmented pixels are ever
    cached; augmentation runs on the dataset side, per sample.

    Entries are read-only, so no caller can mutate a cached mask. Once `max_bytes`
    is reached the cache stops adding and later misses fall through to reading
    the file, so it cannot exhaust memory.

    The cache lives in one process. A DataLoader with `num_workers > 0` forks or
    spawns workers that each hold their own copy and never share hits with the
    parent; this project's loaders use `num_workers=0`. A lock guards the
    bookkeeping so threads in one process can share an instance.

    Attributes:
        max_bytes: upper bound on the bytes held.
        hits: lookups served from memory.
        misses: lookups that read the file (stored or not).
    """

    def __init__(self, max_bytes: int = DEFAULT_CACHE_BYTES):
        self.max_bytes = max_bytes
        self.hits = 0
        self.misses = 0
        self._nbytes = 0
        self._items: dict[tuple[str, int], np.ndarray] = {}
        self._lock = threading.Lock()

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def __len__(self) -> int:
        return len(self._items)

    @staticmethod
    def _load(path: str, size: int) -> np.ndarray:
        import cv2

        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"unreadable mask: {path}")
        if mask.shape[:2] != (size, size):
            mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
        return mask

    def get(self, path: str | os.PathLike, size: int) -> np.ndarray:
        """Return the decoded, resized uint8 mask; read-only when it came from or went into the cache.

        Raises:
            FileNotFoundError: if the file cannot be read. Failures are not cached.
        """
        key = (os.path.abspath(str(path)), size)
        with self._lock:
            cached = self._items.get(key)
            if cached is not None:
                self.hits += 1
                return cached
            self.misses += 1
        mask = self._load(key[0], size)
        with self._lock:
            if key not in self._items and self._nbytes + mask.nbytes <= self.max_bytes:
                mask = np.ascontiguousarray(mask)
                mask.setflags(write=False)
                self._items[key] = mask
                self._nbytes += mask.nbytes
        return mask


_UNIT_TABLES: dict[str, torch.Tensor] = {}


def _unit_table(device: torch.device) -> torch.Tensor:
    """256 float32 values, `level / 255` as numpy computes them, on `device`.

    A table and not `x.float() / 255.0` on the device: PyTorch's CUDA division by a CPU
    scalar may multiply by the reciprocal, which can differ in the last bit from the
    division the CPU path performed. Indexing a table built by numpy's own division is
    exact by construction, on any device.
    """
    key = str(device)
    table = _UNIT_TABLES.get(key)
    if table is None:
        table = torch.from_numpy(np.arange(256, dtype=np.float32) / 255.0).to(device)
        _UNIT_TABLES[key] = table
    return table


def normalise_batch(batch: torch.Tensor, device: str | torch.device = "cpu") -> torch.Tensor:
    """Repeat a (N,1,H,W) [0,1] batch to three channels and apply ImageNet normalisation.

    The arithmetic matches the per-sample path exactly: `(x - mean) / std` in
    float32 on channels repeated three times. On CPU the result is bit-identical
    to the old per-sample tensor.
    """
    batch = batch.to(device)
    if batch.dtype == torch.uint8:
        # Packed items travel as uint8 (a quarter of the bytes) and become the same float32
        # values the per-sample path produced, by table lookup.
        batch = _unit_table(batch.device)[batch.long()]
    mean = torch.tensor(IMAGENET_MEAN, device=batch.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=batch.device).view(1, 3, 1, 1)
    return (batch.repeat(1, 3, 1, 1) - mean) / std


class MaskDataset(Dataset[tuple[torch.Tensor, int]]):
    """A split of canonical masks as tensors.

    Attributes:
        records: the frames this dataset serves.
        size: side length the mask is resampled to.
        augment: whether to apply the mask-safe augmentation on load.
        rng: generator the augmentation draws from. Seeded by the caller so a run
            reproduces its own augmentations; shared across the dataset, so the
            generator is advanced once per sample.
        cache: optional `MaskCache` for decoded masks; None reads every time.
        raw: when False (default) items are 3-channel normalised tensors. When
            True they are single-channel (1,H,W) float32 in [0,1], to be passed
            through `normalise_batch` on the compute device.
    """

    def __init__(
        self,
        records: tuple[Record, ...] | list[Record],
        size: int = INPUT_SIZE,
        augment: bool = False,
        seed: int = 0,
        cache: MaskCache | None = None,
        raw: bool = False,
        packed: bool = False,
        aug_rotation_deg: float = MAX_ROTATION_DEG,
        aug_zoom: float = MAX_ZOOM,
        aug_shift: float = MAX_SHIFT,
        aug_morph_chance: float = MORPH_CHANCE,
    ):
        if packed and not raw:
            raise ValueError("packed items are single-channel and need raw=True")
        self.records = list(records)
        self.size = size
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.cache = cache
        self.raw = raw
        self.packed = packed
        self.aug_rotation_deg = aug_rotation_deg
        self.aug_zoom = aug_zoom
        self.aug_shift = aug_shift
        self.aug_morph_chance = aug_morph_chance

    def _augment(self, pixels: np.ndarray) -> np.ndarray:
        return augment_mask(
            pixels,
            self.rng,
            max_rotation_deg=self.aug_rotation_deg,
            max_zoom=self.aug_zoom,
            max_shift=self.aug_shift,
            morph_chance=self.aug_morph_chance,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]

        if self.packed:
            # uint8 all the way to the device: no float32 copies on the CPU. The old path ran
            # the mask through float32 and back before augmenting; that round trip is the
            # identity for every grey level (pinned by a test), so it is skipped, and
            # `normalise_batch` restores the float values exactly on the device.
            if self.cache is not None:
                pixels = self.cache.get(record.path, self.size)
            else:
                pixels = MaskCache._load(str(record.path), self.size)
            if self.augment:
                pixels = self._augment(pixels)
            elif not pixels.flags.writeable:
                pixels = pixels.copy()  # a cached mask is read-only; a tensor may not alias it
            return torch.from_numpy(np.ascontiguousarray(pixels)).unsqueeze(0), record.label

        if self.cache is not None:
            mask = self.cache.get(record.path, self.size)
        else:
            mask = MaskCache._load(str(record.path), self.size)

        image = mask.astype(np.float32) / 255.0
        if self.augment:
            # A generator drawn from per sample, not per epoch, so the model sees a
            # different variant of each mask on every pass. The augmentation keeps
            # the mask binary and the class unchanged.
            pixels = (image * 255.0).astype(np.uint8)
            image = self._augment(pixels).astype(np.float32) / 255.0

        tensor = torch.from_numpy(image).unsqueeze(0)
        if self.raw:
            return tensor, record.label
        tensor = tensor.repeat(3, 1, 1)
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        return (tensor - mean) / std, record.label


def build_model(unfreeze_blocks: int, num_classes: int = len(POSES), pretrained: bool = True) -> MobileNetV3:
    """Build MobileNetV3-Small with a fresh head and a partly unfrozen backbone.

    Args:
        unfreeze_blocks: how many trailing feature blocks keep gradients. Zero
            leaves the backbone entirely frozen, which is stage 1.
        num_classes: output width.
        pretrained: load ImageNet weights. False is for tests and for a clean
            from-scratch ablation.

    Returns:
        The model, with the requested parameters trainable.

    Raises:
        ValueError: if unfreeze_blocks is outside 0..13.
    """
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    if not 0 <= unfreeze_blocks <= 13:
        raise ValueError(f"unfreeze_blocks must be in 0..13, got {unfreeze_blocks}")

    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    head = model.classifier[-1]
    if not isinstance(head, nn.Linear):
        raise TypeError(f"expected a linear head, got {type(head).__name__}")
    model.classifier[-1] = nn.Linear(head.in_features, num_classes)

    for parameter in model.parameters():
        parameter.requires_grad = False

    # The head is always trained: without it the model has nothing to learn first.
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    blocks = list(model.features.children())
    for block in blocks[len(blocks) - unfreeze_blocks :]:
        for parameter in block.parameters():
            parameter.requires_grad = True

    return model


def set_head_dropout(model: MobileNetV3, p: float) -> None:
    """Set the dropout probability of the classifier's existing Dropout layer.

    Args:
        model: a model from `build_model`.
        p: probability of zeroing a head activation during training.

    Raises:
        ValueError: if p is outside [0, 1), or the classifier has no Dropout layer.
    """
    if not 0.0 <= p < 1.0:
        raise ValueError(f"head_dropout must be in [0, 1), got {p}")
    layers = [m for m in model.classifier if isinstance(m, nn.Dropout)]
    if not layers:
        raise ValueError("the classifier has no Dropout layer to configure")
    for layer in layers:
        layer.p = p


OPTIMIZERS = ("adam", "adamw", "sgd", "rmsprop", "nadam", "radam", "adafactor")


def _make_optimizer(parameters, lr: float, weight_decay: float, name: str = "adam") -> torch.optim.Optimizer:
    """Return the optimiser named, at the learning rate given.

    ``adam`` is the default and returns exactly what this module always returned, so
    existing runs reproduce. ``adamw`` is used instead when a weight decay is requested,
    because Adam folds the decay into the gradient where the adaptive scaling distorts it;
    AdamW applies it to the weights directly. ``sgd`` carries momentum 0.9 and ``rmsprop``
    the PyTorch defaults.

    The rest exist because an inherited option set goes stale. ``nadam`` is NAdam with
    *decoupled* weight decay, which is the NAdamW that current benchmark suites use as
    their baseline family; ``radam`` rectifies the first steps; ``adafactor`` keeps only
    row and column statistics instead of two full buffers. Muon (2-D matrices only, needs a
    hybrid with AdamW for the rest of the parameters) and Lion (needs a learning rate 3-10
    times smaller and is noisy at small batch) are deliberately left out of this list; the
    skill records why.
    """
    if name == "adam":
        if weight_decay > 0:
            return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
        return torch.optim.Adam(parameters, lr=lr)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(parameters, lr=lr, weight_decay=weight_decay)
    if name == "nadam":
        return torch.optim.NAdam(parameters, lr=lr, weight_decay=weight_decay, decoupled_weight_decay=True)
    if name == "radam":
        return torch.optim.RAdam(parameters, lr=lr, weight_decay=weight_decay)
    if name == "adafactor":
        return torch.optim.Adafactor(parameters, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {name!r}")


def _make_stage2_scheduler(optimizer: torch.optim.Optimizer, schedule: str, epochs: int):
    """Return the stage-2 learning-rate scheduler, or None for a constant rate.

    Args:
        optimizer: the stage-2 optimizer.
        schedule: 'constant' or 'cosine'.
        epochs: stage-2 epochs, which is the cosine period; it is stepped once per
            epoch, so the rate reaches zero at the end of the last one.

    Raises:
        ValueError: for any other schedule.
    """
    if schedule == "constant":
        return None
    if schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    raise ValueError(f"stage2_schedule must be one of {STAGE2_SCHEDULES}, got {schedule!r}")


def _regularisation_diagnostics(gap_points: float, stage2_val_losses: list[float]) -> list[str]:
    """Return the overfitting and still-improving warnings for a finished run.

    Args:
        gap_points: clean train accuracy minus clean validation accuracy, in points.
        stage2_val_losses: validation loss at each stage-2 epoch, in order.

    Returns:
        Zero, one or two warnings. 'Still improving' needs the minimum at the last
        epoch, which already puts the final loss within 1% of the minimum, and at
        least two epochs, because a single epoch has no trend.
    """
    notes: list[str] = []
    if gap_points > OVERFIT_GAP_POINTS:
        notes.append(
            f"overfitting: clean train accuracy exceeds validation accuracy by {gap_points:.1f} points "
            f"(threshold {OVERFIT_GAP_POINTS:.0f}). Consider label smoothing, weight decay or head dropout."
        )
    if len(stage2_val_losses) >= 2 and stage2_val_losses[-1] <= min(stage2_val_losses):
        notes.append("still improving: validation loss was lowest at the final stage-2 epoch; consider more epochs.")
    return notes


def trainable_parameters(model: nn.Module) -> int:
    """Return the number of parameters that will receive a gradient."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def confusion_matrix(predictions: list[int], targets: list[int], num_classes: int = len(POSES)) -> list[list[int]]:
    """Return counts indexed as [true][predicted]."""
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for target, prediction in zip(targets, predictions, strict=True):
        matrix[target][prediction] += 1
    return matrix


def macro_f1(matrix: list[list[int]]) -> float:
    """Return macro-averaged F1 from a confusion matrix.

    Averaged over the classes present, unweighted, because a per-class score is
    the only one that shows a model collapsing onto one class.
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


@dataclass
class Epoch:
    """One epoch's numbers, as written to the run record.

    Attributes:
        stage: 1 or 2.
        epoch: index within the stage, 1-based.
        train_loss: mean training loss.
        train_accuracy: training accuracy, which saturates early on a small set
            and is logged to show that, not to select on.
        val_loss: validation loss, the honest progress signal.
        val_accuracy: validation accuracy.
        seconds: wall-clock time for the epoch.
    """

    stage: int
    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float
    seconds: float


# Tags on what the prefetch producer hands over, so a normal end and a source
# error stay distinct from a yielded item whatever the item is.
_PREFETCH_ITEM, _PREFETCH_END, _PREFETCH_ERROR = 0, 1, 2

# Seconds a stopped producer is given to finish the item it is inside.
PREFETCH_JOIN_SECONDS = 2.0

# How often a producer blocked on a full queue re-checks its stop flag.
_PREFETCH_POLL_SECONDS = 0.05


def prefetch(iterable, depth: int = 2):
    """Yield `iterable`'s items in order, produced ahead by one background thread.

    The source is consumed by exactly one daemon thread, sequentially, so any
    random draw the source makes happens in the same order as without the thread.
    The source iterator is created on the consuming thread, when iteration starts,
    so draws made at iterator creation (a DataLoader's base seed) also keep their
    place. An exception in the source is re-raised in the consumer at the position
    it occurred, with its traceback. If the consumer stops early, the producer is
    signalled and joined within `PREFETCH_JOIN_SECONDS`.

    Args:
        iterable: anything iterable. Its items are passed through unchanged.
        depth: how many items may be produced ahead. Zero returns `iterable` as is
            and starts no thread.

    Raises:
        ValueError: if depth is negative.
    """
    if depth < 0:
        raise ValueError(f"prefetch depth must be >= 0, got {depth}")
    if depth == 0:
        return iterable
    return _prefetch_items(iterable, depth)


def _prefetch_items(iterable, depth: int):
    # A generator body runs on first next(), so the source is created on the
    # consuming thread and the producer starts only once iteration has begun.
    source = iter(iterable)
    buffer = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def hand_over(message) -> bool:
        # put with a timeout in a loop, so a producer waiting on a full queue
        # notices a stop request instead of blocking forever.
        while not stop.is_set():
            try:
                buffer.put(message, timeout=_PREFETCH_POLL_SECONDS)
                return True
            except queue.Full:
                continue
        return False

    def produce() -> None:
        try:
            for item in source:
                if not hand_over((_PREFETCH_ITEM, item)):
                    return
            hand_over((_PREFETCH_END, None))
        except BaseException as exc:  # re-raised by the consumer at this position
            hand_over((_PREFETCH_ERROR, exc))

    worker = threading.Thread(target=produce, name="prefetch", daemon=True)
    worker.start()
    try:
        while True:
            tag, payload = buffer.get()
            if tag == _PREFETCH_ITEM:
                yield payload
            elif tag == _PREFETCH_END:
                return
            else:
                raise payload
    finally:
        stop.set()
        worker.join(PREFETCH_JOIN_SECONDS)


def _epoch_pass(
    model, loader, criterion, optimizer=None, device="cpu", prefetch_depth: int = 0
) -> tuple[float, float, list[int], list[int]]:
    """Run one epoch of training (optimizer given) or evaluation (None).

    Args:
        prefetch_depth: batches the loader may produce ahead of the step, in a
            background thread. Zero runs the loader inline, as before. The thread
            only builds CPU tensors; the device transfer stays on this thread.

    Returns:
        (mean loss, accuracy, predictions, targets)
    """
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    seen = 0
    predictions: list[int] = []
    targets: list[int] = []

    # Raw datasets yield (N,1,H,W) in [0,1]; the channel repeat and normalisation
    # are done here, on the compute device.
    raw_inputs = getattr(loader.dataset, "raw", False)

    for inputs, labels in prefetch(loader, prefetch_depth):
        inputs = normalise_batch(inputs, device) if raw_inputs else inputs.to(device)
        labels = labels.to(device)

        with torch.set_grad_enabled(training):
            logits = model(inputs)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        predicted = logits.argmax(dim=1)
        total_loss += loss.item() * labels.size(0)
        correct += int((predicted == labels).sum())
        seen += labels.size(0)
        predictions.extend(predicted.tolist())
        targets.extend(labels.tolist())

    return total_loss / max(seen, 1), correct / max(seen, 1), predictions, targets


def fine_tune(
    train_records,
    val_records,
    test_records,
    out_dir: Path,
    seed: int = 0,
    unfreeze_blocks: int = DEFAULT_UNFREEZE_BLOCKS,
    stage1_epochs: int = STAGE1_EPOCHS,
    stage2_epochs: int = STAGE2_EPOCHS,
    stage2_lr: float = STAGE2_LR,
    optimizer: str = "adam",
    augment: bool = True,
    aug_rotation_deg: float = MAX_ROTATION_DEG,
    aug_zoom: float = MAX_ZOOM,
    aug_shift: float = MAX_SHIFT,
    batch_size: int = 32,
    device: str = "cpu",
    pretrained: bool = True,
    *,
    deterministic: bool = False,
    label_smoothing: float = 0.0,
    weight_decay: float = 0.0,
    head_dropout: float | None = None,
    stage2_schedule: str = "constant",
    cache_masks: bool = True,
    mask_cache: MaskCache | None = None,
    prefetch: int = 2,
) -> dict[str, Any]:
    """Run the two-stage recipe and return the run record.

    Checkpoint selection is on validation accuracy, within and across stages. The
    test set is scored once, after every setting is fixed, and the record states
    the gap below which two runs on this test set cannot be told apart.

    Args:
        train_records: training frames.
        val_records: validation frames, used for selection only.
        test_records: held-out frames, scored once.
        out_dir: run directory; created if absent.
        seed: seeds Python, NumPy and Torch.
        deterministic: request deterministic kernels so a rerun repeats exactly. Off by
            default: runs then differ slightly from one another, which is the spread the
            procedure reports. Needed only to compare two code paths bit for bit.
        unfreeze_blocks: trailing feature blocks unfrozen for stage 2.
        stage1_epochs: head-only epochs.
        stage2_epochs: fine-tuning epochs.
        stage2_lr: learning rate for stage 2.
        optimizer: torch optimiser for both stages: adam (the default), adamw, sgd
            with momentum 0.9, rmsprop, nadam (decoupled weight decay), radam, or
            adafactor. Varying it is part of a trial grid.
        batch_size: samples per step.
        device: torch device string.
        pretrained: whether to start from ImageNet weights.
        label_smoothing: smoothing for the cross-entropy loss, in [0, 1).
        weight_decay: when above zero, both stages use AdamW with this decay;
            zero keeps Adam.
        head_dropout: dropout probability for the classifier's Dropout layer, in
            [0, 1); None keeps the library default.
        stage2_schedule: 'constant' or 'cosine' (annealed to zero over the
            stage-2 epochs, stepped once per epoch).
        cache_masks: keep decoded masks in memory across the train, validation,
            test and clean-diagnostic datasets. Changes speed only, never a
            number. False disables caching even when `mask_cache` is given.
        mask_cache: a cache to use instead of a fresh per-call one, so a caller
            that runs many fine-tunes in one process (cross-validation folds)
            reads each mask once. Its hit and miss counts are cumulative over
            everything that used it.
        prefetch: batches each loader may produce ahead of the training step, in
            one background thread. Changes speed only, never a number; zero runs
            the loaders inline.

    Returns:
        The run record, also written to `out_dir/run.json`. `diagnostics_clean`
        holds train and validation accuracy of the selected checkpoint in eval
        mode without augmentation, and their gap in points.

    Raises:
        ValueError: if a regularisation setting is out of range, before any
            training or file is written.
    """
    # Validate first so a bad setting fails before a run directory exists.
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    if weight_decay < 0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
    if head_dropout is not None and not 0.0 <= head_dropout < 1.0:
        raise ValueError(f"head_dropout must be in [0, 1), got {head_dropout}")
    if stage2_schedule not in STAGE2_SCHEDULES:
        raise ValueError(f"stage2_schedule must be one of {STAGE2_SCHEDULES}, got {stage2_schedule!r}")
    if prefetch < 0:
        raise ValueError(f"prefetch must be >= 0, got {prefetch}")
    if aug_rotation_deg < 0:
        raise ValueError(f"aug_rotation_deg must be >= 0, got {aug_rotation_deg}")
    if not 0.0 <= aug_zoom < 1.0:
        raise ValueError(f"aug_zoom must be in [0, 1), got {aug_zoom}")
    if not 0.0 <= aug_shift <= 0.5:
        raise ValueError(f"aug_shift must be in [0, 0.5], got {aug_shift}")

    require_experiment_folder(out_dir)
    seed_everything(seed, deterministic)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache: MaskCache | None = None
    if cache_masks:
        cache = mask_cache if mask_cache is not None else MaskCache()

    train_dataset = MaskDataset(
        train_records,
        augment=augment,
        seed=seed,
        cache=cache,
        raw=True,
        packed=True,
        aug_rotation_deg=aug_rotation_deg,
        aug_zoom=aug_zoom,
        aug_shift=aug_shift,
    )
    val_dataset = MaskDataset(val_records, cache=cache, raw=True, packed=True)
    test_dataset = MaskDataset(test_records, cache=cache, raw=True, packed=True)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    history: list[Epoch] = []

    # Stage 1: head only. The backbone stays exactly as pretrained, so a large
    # learning rate is safe and the head converges in a handful of epochs.
    model = build_model(0, pretrained=pretrained).to(device)
    if head_dropout is not None:
        set_head_dropout(model, head_dropout)
    stage1_optimizer = _make_optimizer(
        [p for p in model.parameters() if p.requires_grad], STAGE1_LR, weight_decay, optimizer
    )

    best_accuracy = -1.0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, stage1_epochs + 1):
        started = time.perf_counter()
        train_loss, train_accuracy, _, _ = _epoch_pass(
            model, train_loader, criterion, stage1_optimizer, device, prefetch_depth=prefetch
        )
        val_loss, val_accuracy, _, _ = _epoch_pass(model, val_loader, criterion, None, device, prefetch_depth=prefetch)
        history.append(
            Epoch(1, epoch, train_loss, train_accuracy, val_loss, val_accuracy, time.perf_counter() - started)
        )
        print(
            f"stage 1 epoch {epoch}/{stage1_epochs}  train {train_accuracy:.3f}  "
            f"val {val_accuracy:.3f}  val_loss {val_loss:.3f}"
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Stage 2: unfreeze the tail of the backbone and continue at a much lower
    # rate. The best stage-1 weights are the starting point, not the last epoch.
    model.load_state_dict(best_state)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
    blocks = list(model.features.children())
    for block in blocks[len(blocks) - unfreeze_blocks :]:
        for parameter in block.parameters():
            parameter.requires_grad = True

    stage2_optimizer = _make_optimizer(
        [p for p in model.parameters() if p.requires_grad], stage2_lr, weight_decay, optimizer
    )
    stage2_scheduler = _make_stage2_scheduler(stage2_optimizer, stage2_schedule, stage2_epochs)

    for epoch in range(1, stage2_epochs + 1):
        started = time.perf_counter()
        train_loss, train_accuracy, _, _ = _epoch_pass(
            model, train_loader, criterion, stage2_optimizer, device, prefetch_depth=prefetch
        )
        val_loss, val_accuracy, _, _ = _epoch_pass(model, val_loader, criterion, None, device, prefetch_depth=prefetch)
        history.append(
            Epoch(2, epoch, train_loss, train_accuracy, val_loss, val_accuracy, time.perf_counter() - started)
        )
        print(
            f"stage 2 epoch {epoch}/{stage2_epochs}  train {train_accuracy:.3f}  "
            f"val {val_accuracy:.3f}  val_loss {val_loss:.3f}"
        )
        if stage2_scheduler is not None:
            stage2_scheduler.step()
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    # The logged training accuracy is measured with augmentation and dropout on,
    # so it understates how well the model fits the training set. Re-score the
    # selected checkpoint on clean inputs. Test is not touched here.
    clean_train_accuracy = _epoch_pass(
        model,
        DataLoader(MaskDataset(train_records, cache=cache, raw=True, packed=True), batch_size=batch_size),
        criterion,
        None,
        device,
        prefetch_depth=prefetch,
    )[1]
    clean_val_accuracy = _epoch_pass(model, val_loader, criterion, None, device, prefetch_depth=prefetch)[1]
    gap_points = (clean_train_accuracy - clean_val_accuracy) * 100

    # Score the selected checkpoint on the held-out set, once.
    test_loss, test_accuracy, test_predictions, test_targets = _epoch_pass(
        model, test_loader, criterion, None, device, prefetch_depth=prefetch
    )
    matrix = confusion_matrix(test_predictions, test_targets)

    # The signature of a run that memorised instead of learning: training
    # saturated while validation sits at chance. It is worth its own warning
    # because the test number that follows looks like a working pipeline.
    diagnostics: list[str] = []
    final_train = history[-1].train_accuracy
    chance = 1.0 / len(POSES)
    if final_train >= 0.99 and best_accuracy <= chance + 0.05:
        diagnostics.append(
            f"train accuracy reached {final_train:.3f} while validation never passed "
            f"{best_accuracy:.3f} (chance is {chance:.2f}): the model memorised the "
            "training frames. Do not report this run as a result — check the dataset "
            "size, the split, and whether the frozen features suit the inputs."
        )
    if len(train_records) < 8 * len(POSES):
        diagnostics.append(
            f"only {len(train_records)} training frames for {len(POSES)} classes: "
            "below a few hundred the two-stage recipe has nothing to generalise from."
        )

    diagnostics.extend(_regularisation_diagnostics(gap_points, [e.val_loss for e in history if e.stage == 2]))

    torch.save(model.state_dict(), out_dir / "model.pt")

    record = {
        "recipe": {
            "backbone": "mobilenet_v3_small",
            "pretrained": pretrained,
            "unfreeze_blocks": unfreeze_blocks,
            "optimizer": optimizer,
            "deterministic": deterministic,
            "augment": {
                "on": augment,
                "rotation_deg": aug_rotation_deg,
                "zoom": aug_zoom,
                "shift": aug_shift,
            },
            "label_smoothing": label_smoothing,
            "weight_decay": weight_decay,
            "head_dropout": head_dropout,
            "stage2_schedule": stage2_schedule,
            "stage1": {"lr": STAGE1_LR, "epochs": stage1_epochs, "trainable": None},
            "stage2": {"lr": stage2_lr, "epochs": stage2_epochs, "trainable": trainable_parameters(model)},
            "batch_size": batch_size,
            "seed": seed,
            "early_stopping": False,
            "input_size": INPUT_SIZE,
            "torch": torch.__version__,
        },
        "selection": {"on": "validation accuracy", "best_val_accuracy": round(best_accuracy, 4)},
        "test": {
            "loss": round(test_loss, 4),
            "accuracy": round(test_accuracy, 4),
            "macro_f1": round(macro_f1(matrix), 4),
            "confusion_matrix": matrix,
            "classes": list(POSES),
        },
        "history": [asdict(epoch) for epoch in history],
        "diagnostics_clean": {
            "train_accuracy": round(clean_train_accuracy, 4),
            "val_accuracy": round(clean_val_accuracy, 4),
            "gap_points": round(gap_points, 2),
        },
        "diagnostics": diagnostics,
        "pipeline": {
            "cache_masks": cache is not None,
            "cache_hits": cache.hits if cache is not None else 0,
            "cache_misses": cache.misses if cache is not None else 0,
            "prefetch": prefetch,
        },
    }

    (out_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"\ntest accuracy {test_accuracy:.3f}  macro-F1 {macro_f1(matrix):.3f}")
    for diagnostic in diagnostics:
        print(f"WARNING: {diagnostic}")
    print(f"run record: {out_dir / 'run.json'}")
    return record


def synthetic_records(per_class: int = 20, seed: int = 0, root: Path | None = None) -> list[Record]:
    """Build a tiny labelled set of distinct shapes, so the trainer runs before any capture.

    Each pose gets a different synthetic silhouette, which is enough to prove the
    loops, the selection and the reporting work. It is not a model of the real
    task and its accuracy means nothing about the real task.

    Args:
        per_class: frames per class.
        seed: noise seed.
        root: where to write the PNGs. A temporary directory when None.

    Returns:
        Records pointing at the written masks.
    """
    import tempfile

    import cv2

    rng = np.random.default_rng(seed)
    base = Path(root) if root else Path(tempfile.mkdtemp(prefix="totbb-smoke-"))
    base.mkdir(parents=True, exist_ok=True)
    records: list[Record] = []

    for pose_index, pose in enumerate(POSES):
        for index in range(per_class):
            canvas = np.zeros((128, 128), dtype=np.uint8)
            # One distinguishing shape per class: a vertical bar, two side arms, a
            # top bar, and a low wide blob.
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
            jitter = rng.integers(-3, 4, size=canvas.shape[:2], endpoint=False)
            canvas = np.clip(canvas.astype(int) + jitter * (canvas > 0), 0, 255).astype(np.uint8)

            path = base / f"{pose}_{index:03d}.png"
            cv2.imwrite(str(path), canvas)
            records.append(
                Record(
                    path=path,
                    participant="smoke",
                    session="synthetic-1" if index < per_class // 2 else "synthetic-2",
                    pose=pose,
                    frame_index=index,
                )
            )

    return records


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Two-stage fine-tuning for silhouette pose classification.")
    parser.add_argument("--manifest", default="captures/manifest.csv", help="capture manifest")
    parser.add_argument("--out", default="runs/single-split/train", help="run directory")
    parser.add_argument("--seed", type=int, default=0, help="seed for split and training")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="request deterministic kernels so a rerun repeats exactly (default: runs vary slightly, as training does)",
    )
    parser.add_argument("--unfreeze-blocks", type=int, default=DEFAULT_UNFREEZE_BLOCKS)
    parser.add_argument("--stage1-epochs", type=int, default=STAGE1_EPOCHS)
    parser.add_argument("--stage2-epochs", type=int, default=STAGE2_EPOCHS)
    parser.add_argument("--stage2-lr", type=float, default=STAGE2_LR)
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="cross-entropy label smoothing")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="above 0 switches both stages to AdamW")
    parser.add_argument(
        "--head-dropout", type=float, default=None, help="classifier dropout p; default keeps the library value"
    )
    parser.add_argument("--stage2-schedule", choices=STAGE2_SCHEDULES, default="constant")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--purge", type=float, default=0.0, help="drop near-twins at or above this IoU (0 = off)")
    parser.add_argument("--purge-drop", choices=("heldout", "train"), default="heldout")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--prefetch",
        type=int,
        default=2,
        help="batches the loader may build ahead of the training step, in a background thread (0 = off)",
    )
    parser.add_argument(
        "--split",
        choices=("group", "session"),
        default="group",
        help="group: hold out whole near-duplicate clusters; session: hold out a recording session",
    )
    parser.add_argument("--no-pretrained", action="store_true", help="start from scratch, for the ablation")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run the whole pipeline on synthetic shapes instead of captures, to prove it works before recording",
    )
    args = parser.parse_args(argv)
    try:
        require_experiment_folder(args.out)
    except LayoutError as exc:
        parser.error(str(exc))
    if not 0.0 <= args.purge <= 1.0:
        parser.error(f"--purge must be between 0 and 1 (0 = off), got {args.purge}")
    if args.prefetch < 0:
        parser.error(f"--prefetch must be >= 0 (0 = off), got {args.prefetch}")

    if args.smoke:
        records = synthetic_records(per_class=30)
        print("smoke mode: synthetic shapes, no captures read, accuracy is meaningless here")
    else:
        records = read_manifest(args.manifest)

    # Smoke records are two synthetic sessions, not near-duplicate groups, so the
    # group split would refuse them. Smoke mode therefore always uses the session split.
    use_group_split = args.split == "group" and not args.smoke
    result = split_groups(records) if use_group_split else split(records, seed=args.seed)
    purge_report = None
    if args.purge > 0:
        from ...data.purge import purge_split

        result, purge_report = purge_split(result, threshold=args.purge, drop=args.purge_drop)
        print(f"purged near-twins at IoU >= {args.purge} (drop={args.purge_drop}): {purge_report.summary()}")
    audit = audit_split(result)
    print(format_audit(audit))
    if not audit.ok:
        print("\nrefusing to train: the split cannot support a reported number")
        return 1
    if audit.min_difference >= 0.2:
        print(
            f"\nnote: with {len(result.test)} test frames, runs must differ by "
            f"{audit.min_difference:.2f} before the difference means anything"
        )

    fine_tune(
        result.train,
        result.validation,
        result.test,
        Path(args.out),
        seed=args.seed,
        deterministic=args.deterministic,
        unfreeze_blocks=args.unfreeze_blocks,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        stage2_lr=args.stage2_lr,
        batch_size=args.batch_size,
        device=args.device,
        pretrained=not args.no_pretrained,
        label_smoothing=args.label_smoothing,
        weight_decay=args.weight_decay,
        head_dropout=args.head_dropout,
        stage2_schedule=args.stage2_schedule,
        prefetch=args.prefetch,
    )
    # The records are this function's output, so it owns their directory rather than
    # relying on the trainer's side effect.
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Kept beside the run record, so a replay can refuse a model whose split it cannot rebuild.
    # `manifest` is the path as given, so it reads back as the command line that made the run.
    split_record = {
        "mode": "group" if use_group_split else "session",
        "seed": args.seed,
        "purge": {"threshold": args.purge, "drop": args.purge_drop} if args.purge > 0 else None,
        "manifest": None if args.smoke else args.manifest,
        "manifest_sha256": None if args.smoke else hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        # Counted after any purge, from the three sets the trainer was actually handed.
        "frames": {
            "train": len(result.train),
            "validation": len(result.validation),
            "test": len(result.test),
        },
    }
    (out_dir / "split.json").write_text(json.dumps(split_record, indent=2) + "\n")
    if purge_report is not None:
        # Kept beside the run record, so a result always says which frames it was scored on.
        (out_dir / "purge.json").write_text(json.dumps(purge_report.summary(), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
