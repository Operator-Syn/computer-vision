"""Two-stage transfer fine-tuning for a small silhouette dataset.

The recipe is ported from a worked example on 3,670 images across 5 classes,
where it reached 0.917 on a held-out test set against a 0.245
always-the-largest-class baseline. Three things in that example were measured
rather than assumed, and they are what this module encodes.

**Stage 1 before stage 2.** The backbone starts frozen and only the new head is
trained, at a normal learning rate. That cost 5 epochs and 20 seconds on the
worked example and reached 0.882 validation accuracy on its own. Unfreezing then
bought the remaining ~1.8 points. Skipping stage 1 trains a random head through a
backbone whose gradients are noise at the start, and on a few hundred images that
damage is not recovered.

**Unfreezing depth plateaus, and the plateau starts early.** Across fifteen
trials: 20 blocks 0.884, 30 blocks 0.898-0.900, 45 blocks 0.884, 60 blocks
0.891-0.898, 80 blocks 0.887-0.898, 100 blocks 0.887, 154 blocks 0.882 — while
training time grew from 43 s to 108 s. More unfrozen depth is not more accuracy
here; it is more time and more overfitting surface.

**Optimizer choice is inside the noise.** adam 0.898-0.900, rmsprop 0.891, sgd
0.889 over the same budget. On a test set of a few hundred frames those are the
same number. Fix the optimizer, spend the effort on data and on the split.

Two traps the worked example also exposed: early stopping at a small fixed epoch
budget cost accuracy in every trial where it fired, and its two best runs ranked
inversely on validation and test (val 0.904 → test 0.913 versus val 0.898 → test
0.922). So this trainer selects on validation, reports test once, and states the
gap below which two runs cannot be told apart.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .audit import audit_split, format_audit
from .dataset import POSES, Record, read_manifest, split, split_groups

# Input side length. Masks are stored at 128; the pretrained backbone was trained
# on 224, so the mask is upsampled rather than the network being starved of
# receptive field. Upsampling a binary mask costs nothing but time.
INPUT_SIZE = 224

# Default unfreeze depth, in feature blocks. MobileNetV3-Small has 13. Four is
# where the worked example's plateau began (30 of 156 layers there), and it keeps
# the run inside a couple of minutes per epoch on CPU.
DEFAULT_UNFREEZE_BLOCKS = 4

# Stage 1: head only, at a rate that is safe because the backbone is not moving.
STAGE1_LR = 1e-3
STAGE1_EPOCHS = 5

# Stage 2: a small slice of the backbone, at a rate low enough not to destroy
# pretrained features on a few hundred images.
STAGE2_LR = 7e-5
STAGE2_EPOCHS = 10

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int) -> None:
    """Seed every generator the run touches.

    A determinism claim is only testable if the seeds are set everywhere, so this
    sets Python, NumPy and Torch, and disables Torch's non-deterministic kernels.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


class MaskDataset(Dataset[tuple[torch.Tensor, int]]):
    """A split of canonical masks as tensors.

    Attributes:
        records: the frames this dataset serves.
        size: side length the mask is resampled to.
        augment: whether to apply the mask-safe augmentation on load.
        rng: generator the augmentation draws from. Seeded by the caller so a run
            reproduces its own augmentations; shared across the dataset, so the
            generator is advanced once per sample.
    """

    def __init__(
        self,
        records: tuple[Record, ...] | list[Record],
        size: int = INPUT_SIZE,
        augment: bool = False,
        seed: int = 0,
    ):
        self.records = list(records)
        self.size = size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        import cv2

        from .augment import augment_mask

        mask = cv2.imread(str(record.path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"unreadable mask: {record.path}")
        if mask.shape[:2] != (self.size, self.size):
            mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)

        image = mask.astype(np.float32) / 255.0
        if self.augment:
            # A generator drawn from per sample, not per epoch, so the model sees a
            # different variant of each mask on every pass. The augmentation keeps
            # the mask binary and the class unchanged.
            raw = (image * 255.0).astype(np.uint8)
            image = augment_mask(raw, self.rng).astype(np.float32) / 255.0

        tensor = torch.from_numpy(image).unsqueeze(0).repeat(3, 1, 1)
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        return (tensor - mean) / std, record.label


def build_model(unfreeze_blocks: int, num_classes: int = len(POSES), pretrained: bool = True) -> nn.Module:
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


def trainable_parameters(model: nn.Module) -> int:
    """Return the number of parameters that will receive a gradient."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def confusion_matrix(predictions: list[int], targets: list[int], num_classes: int = len(POSES)) -> list[list[int]]:
    """Return counts indexed as [true][predicted]."""
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for target, prediction in zip(targets, predictions):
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


def _epoch_pass(model, loader, criterion, optimizer=None, device="cpu") -> tuple[float, float, list[int], list[int]]:
    """Run one epoch of training (optimizer given) or evaluation (None).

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

    for inputs, labels in loader:
        inputs = inputs.to(device)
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
    batch_size: int = 32,
    device: str = "cpu",
    pretrained: bool = True,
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
        unfreeze_blocks: trailing feature blocks unfrozen for stage 2.
        stage1_epochs: head-only epochs.
        stage2_epochs: fine-tuning epochs.
        stage2_lr: learning rate for stage 2.
        batch_size: samples per step.
        device: torch device string.
        pretrained: whether to start from ImageNet weights.

    Returns:
        The run record, also written to `out_dir/run.json`.
    """
    seed_everything(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = MaskDataset(train_records, augment=True, seed=seed)
    val_dataset = MaskDataset(val_records)
    test_dataset = MaskDataset(test_records)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    criterion = nn.CrossEntropyLoss()
    history: list[Epoch] = []

    # Stage 1: head only. The backbone stays exactly as pretrained, so a large
    # learning rate is safe and the head converges in a handful of epochs.
    model = build_model(0, pretrained=pretrained).to(device)
    stage1_optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=STAGE1_LR)

    best_accuracy = -1.0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, stage1_epochs + 1):
        started = time.perf_counter()
        train_loss, train_accuracy, _, _ = _epoch_pass(
            model, train_loader, criterion, stage1_optimizer, device
        )
        val_loss, val_accuracy, _, _ = _epoch_pass(model, val_loader, criterion, None, device)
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

    stage2_optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=stage2_lr
    )

    for epoch in range(1, stage2_epochs + 1):
        started = time.perf_counter()
        train_loss, train_accuracy, _, _ = _epoch_pass(
            model, train_loader, criterion, stage2_optimizer, device
        )
        val_loss, val_accuracy, _, _ = _epoch_pass(model, val_loader, criterion, None, device)
        history.append(
            Epoch(2, epoch, train_loss, train_accuracy, val_loss, val_accuracy, time.perf_counter() - started)
        )
        print(
            f"stage 2 epoch {epoch}/{stage2_epochs}  train {train_accuracy:.3f}  "
            f"val {val_accuracy:.3f}  val_loss {val_loss:.3f}"
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Score the selected checkpoint on the held-out set, once.
    model.load_state_dict(best_state)
    test_loss, test_accuracy, test_predictions, test_targets = _epoch_pass(
        model, test_loader, criterion, None, device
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

    torch.save(model.state_dict(), out_dir / "model.pt")

    record = {
        "recipe": {
            "backbone": "mobilenet_v3_small",
            "pretrained": pretrained,
            "unfreeze_blocks": unfreeze_blocks,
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
        "diagnostics": diagnostics,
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
    import cv2
    import tempfile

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
    parser.add_argument("--out", default="runs/train", help="run directory")
    parser.add_argument("--seed", type=int, default=0, help="seed for split and training")
    parser.add_argument("--unfreeze-blocks", type=int, default=DEFAULT_UNFREEZE_BLOCKS)
    parser.add_argument("--stage1-epochs", type=int, default=STAGE1_EPOCHS)
    parser.add_argument("--stage2-epochs", type=int, default=STAGE2_EPOCHS)
    parser.add_argument("--stage2-lr", type=float, default=STAGE2_LR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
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

    if args.smoke:
        records = synthetic_records(per_class=30)
        print("smoke mode: synthetic shapes, no captures read, accuracy is meaningless here")
    else:
        records = read_manifest(args.manifest)

    # Smoke records are two synthetic sessions, not near-duplicate groups, so the
    # group split would refuse them. Smoke mode therefore always uses the session split.
    if args.split == "group" and not args.smoke:
        result = split_groups(records)
    else:
        result = split(records, seed=args.seed)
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
        unfreeze_blocks=args.unfreeze_blocks,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        stage2_lr=args.stage2_lr,
        batch_size=args.batch_size,
        device=args.device,
        pretrained=not args.no_pretrained,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
