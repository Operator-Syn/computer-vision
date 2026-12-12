"""Manifest reading and the deterministic dataset split.

Single responsibility: turn the capture manifest into the four sets the plan
calls for, the same way on every run.

The split is by distance, not by person, because only one participant is
available. The 3.0 m frames supply training and validation; the 4.5 m frames are
divided into an adaptation pool and a held-out test half. That decision is
enforced here rather than in the training script, so no experiment can quietly
reshuffle it.

Nothing in this module opens an image. It reads the manifest, groups the
records, and returns paths; decoding is the training script's job.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

# The class set, in a fixed order. The label index of a pose is its position
# here, so a model's output column means the same thing across runs.
POSES = ("idle", "arms_out", "arms_up", "crouch")

# Distance whose frames supply training and validation.
TRAIN_DISTANCE = 3.0

# Distance held out for the adaptation pool and the test half.
TEST_DISTANCE = 4.5


@dataclass(frozen=True)
class Record:
    """One captured mask, as recorded in the manifest.

    Attributes:
        path: location of the 128x128 PNG on disk.
        participant: identifier of who was recorded.
        distance_m: distance from the camera, in metres.
        pose: one of `POSES`.
        frame_index: position of the frame within its burst.
    """

    path: Path
    participant: str
    distance_m: float
    pose: str
    frame_index: int

    @property
    def label(self) -> int:
        """Class index of this record's pose, matching the order in `POSES`."""
        return POSES.index(self.pose)


@dataclass(frozen=True)
class Split:
    """The four sets the plan uses.

    Attributes:
        train: frames used to fit the model.
        validation: frames used to choose settings. Never used for a reported number.
        adaptation_pool: frames from the held-out distance, available for the
            adaptation sweep.
        test: frames from the held-out distance, scored once at the end.
    """

    train: tuple[Record, ...]
    validation: tuple[Record, ...]
    adaptation_pool: tuple[Record, ...]
    test: tuple[Record, ...]

    def summary(self) -> dict[str, int]:
        """Return the size of each set, for logging and the report."""
        return {
            "train": len(self.train),
            "validation": len(self.validation),
            "adaptation_pool": len(self.adaptation_pool),
            "test": len(self.test),
        }


def read_manifest(path: str | Path, root: str | Path | None = None) -> list[Record]:
    """Read the capture manifest into records.

    Args:
        path: the manifest CSV written by the recorder.
        root: directory that relative `path` values are resolved against. None
            leaves them as written.

    Returns:
        Records in file order.

    Raises:
        FileNotFoundError: if the manifest does not exist.
        ValueError: if a required column is missing, a distance or frame index is
            not a number, or a pose is not in `POSES`. A misspelt pose would
            otherwise become a silently absent class.
    """
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"no manifest at {manifest_path}")

    records: list[Record] = []
    with manifest_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "participant", "distance_m", "pose", "frame_index"}
        if not required.issubset(reader.fieldnames or []):
            missing = required - set(reader.fieldnames or [])
            raise ValueError(f"manifest missing columns: {sorted(missing)}")

        for line, row in enumerate(reader, start=2):
            pose = (row["pose"] or "").strip()
            if pose not in POSES:
                raise ValueError(f"line {line}: unknown pose {pose!r}, expected one of {POSES}")
            try:
                distance = float(row["distance_m"])
                frame_index = int(row["frame_index"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"line {line}: bad numeric field ({error})") from error

            image = Path(row["path"])
            if root is not None and not image.is_absolute():
                image = Path(root) / image

            records.append(
                Record(
                    path=image,
                    participant=row["participant"],
                    distance_m=distance,
                    pose=pose,
                    frame_index=frame_index,
                )
            )

    return records


def _interleave_by_pose(records: list[Record]) -> list[Record]:
    """Order records pose by pose, frame index within each pose.

    Sorting by pose before splitting keeps every set balanced across classes,
    which a plain shuffle can fail to do on a small dataset. Frames from one
    burst stay adjacent, so a split that takes every fifth item spreads a burst
    across sets rather than putting a whole condition in one.
    """
    return sorted(records, key=lambda r: (POSES.index(r.pose), r.frame_index, str(r.path)))


def split(
    records: list[Record],
    train_distance: float = TRAIN_DISTANCE,
    test_distance: float = TEST_DISTANCE,
    validation_fraction: float = 0.2,
    pool_fraction: float = 0.5,
    seed: int = 0,
) -> Split:
    """Divide records into train, validation, adaptation pool and test.

    Args:
        records: every record from the manifest.
        train_distance: distance supplying training and validation.
        test_distance: distance supplying the pool and the test half.
        validation_fraction: share of the training distance reserved for
            validation, in 0.0..1.0.
        pool_fraction: share of the test distance reserved for the adaptation
            pool, in 0.0..1.0.
        seed: seed for the frame selection, so the split is identical on reruns.

    Returns:
        A `Split` whose four sets are disjoint.

    Raises:
        ValueError: if either fraction is outside 0.0..1.0, if the distances are
            equal, or if either distance has no records. An empty test distance
            would make every later accuracy number meaningless, so it fails here
            rather than at evaluation time.
    """
    for name, value in (("validation_fraction", validation_fraction), ("pool_fraction", pool_fraction)):
        if not 0.0 < value < 1.0:
            raise ValueError(f"{name} must be in (0, 1), got {value}")
    if train_distance == test_distance:
        raise ValueError("train_distance and test_distance must differ")

    near = _interleave_by_pose([r for r in records if r.distance_m == train_distance])
    far = _interleave_by_pose([r for r in records if r.distance_m == test_distance])

    if not near:
        raise ValueError(f"no records at the training distance {train_distance} m")
    if not far:
        raise ValueError(f"no records at the test distance {test_distance} m")

    rng = random.Random(seed)

    # Validation is drawn from the training distance by striding the ordered
    # list, then the chosen indices are removed from training. Striding rather
    # than shuffling keeps the class balance intact on small sets.
    validation_count = max(1, round(len(near) * validation_fraction))
    stride = len(near) / validation_count
    validation_indices = {min(len(near) - 1, int(i * stride)) for i in range(validation_count)}
    # A tied stride can select the same index twice; top up deterministically.
    candidates = [i for i in range(len(near)) if i not in validation_indices]
    rng.shuffle(candidates)
    while len(validation_indices) < validation_count and candidates:
        validation_indices.add(candidates.pop())

    validation = tuple(near[i] for i in sorted(validation_indices))
    train = tuple(near[i] for i in range(len(near)) if i not in validation_indices)

    # The held-out distance is divided into the adaptation pool and the test
    # half. Alternating assignment keeps both halves balanced across poses.
    pool_count = max(1, round(len(far) * pool_fraction))
    pool_indices = set(range(0, len(far), 2))
    ordered_pool = sorted(pool_indices)[:pool_count]
    pool = tuple(far[i] for i in ordered_pool)
    test = tuple(far[i] for i in range(len(far)) if i not in set(ordered_pool))

    return Split(train=train, validation=validation, adaptation_pool=pool, test=test)
