"""Manifest reading and the deterministic dataset split.

Single responsibility: turn the capture manifest into the four sets the plan
calls for, the same way on every run.

The split is by recording session. One person is available, so the only honest
held-out axis is a second sitting — another day or another room, same person,
same clothes. That tests what the preprocessing does not already remove: how the
pose, the light and the framing drift between occasions. Absolute distance is
deliberately not controlled, because scale normalisation removes it before the
classifier sees a mask.

Nothing in this module opens an image. It reads the manifest, groups the records,
and returns paths; decoding is the training script's job.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

# The class set, in a fixed order. The label index of a pose is its position
# here, so a model's output column means the same thing across runs.
#
# These are the four postures of the public silhouette dataset that supplies the
# dataset. The order runs from most upright to least, which keeps a confusion
# matrix readable; it is not alphabetical, and must not be re-sorted casually
# because every stored label index depends on it.
POSES = ("standing", "sitting", "bending", "lying")

# Frames discarded between the training block and the held-out block of every
# take. A take is one held pose, so consecutive frames are the same drawing 67 ms
# apart at 15 fps; without a gap the held-out block sits one tick from the
# training block and scores memorisation. Ten frames is under a second of
# discarded video per take.
GAP_FRAMES = 10


@dataclass(frozen=True)
class Record:
    """One captured mask, as recorded in the manifest.

    Attributes:
        path: location of the 128x128 PNG on disk.
        participant: identifier of who was recorded.
        session: identifier of the sitting the frame came from. Timestamp-shaped,
            so lexical order is chronological order.
        pose: one of `POSES`.
        frame_index: position of the frame within its take.
        distance_m: distance from the camera in metres. Informational only and
            not used for splitting; zero when no measurement was taken.
    """

    path: Path
    participant: str
    session: str
    pose: str
    frame_index: int
    distance_m: float = 0.0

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
        adaptation_pool: frames from the held-out session, available for the
            adaptation sweep.
        test: frames from the held-out session, scored once at the end.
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
        path: the manifest CSV written by extraction.
        root: directory that relative `path` values are resolved against. None
            leaves them as written.

    Returns:
        Records in file order.

    Raises:
        FileNotFoundError: if the manifest does not exist.
        ValueError: if a required column is missing, a numeric field is not a
            number, or a pose is not in `POSES`. A misspelt pose would otherwise
            become a silently absent class.
    """
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"no manifest at {manifest_path}")

    records: list[Record] = []
    with manifest_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "participant", "pose", "frame_index"}
        if not required.issubset(reader.fieldnames or []):
            missing = required - set(reader.fieldnames or [])
            raise ValueError(f"manifest missing columns: {sorted(missing)}")

        fields = set(reader.fieldnames or [])

        for line, row in enumerate(reader, start=2):
            pose = (row["pose"] or "").strip()
            if pose not in POSES:
                raise ValueError(f"line {line}: unknown pose {pose!r}, expected one of {POSES}")
            try:
                frame_index = int(row["frame_index"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"line {line}: bad frame_index ({error})") from error

            # An older manifest may predate the session and distance columns.
            # Reading continues rather than failing, but a missing session means
            # the record cannot be placed in a sitting and `split` will say so.
            session = (row.get("session") or "").strip() if "session" in fields else ""
            raw_distance = row.get("distance_m") if "distance_m" in fields else None
            try:
                distance = float(raw_distance) if raw_distance else 0.0
            except (TypeError, ValueError) as error:
                raise ValueError(f"line {line}: bad distance_m ({error})") from error

            image = Path(row["path"])
            if root is not None and not image.is_absolute():
                image = Path(root) / image

            records.append(
                Record(
                    path=image,
                    participant=row["participant"],
                    session=session,
                    pose=pose,
                    frame_index=frame_index,
                    distance_m=distance,
                )
            )

    return records


def sessions_in(records: list[Record]) -> list[str]:
    """Return the distinct session identifiers, oldest first.

    Args:
        records: any set of records.

    Returns:
        Session identifiers sorted lexically. Session directories are named with
        a timestamp, so that is also chronological order.
    """
    return sorted({r.session for r in records if r.session})


def _carve(records: list[Record], fraction: float, gap: int) -> tuple[list[Record], list[Record]]:
    """Split each take into an early part and a late part, discarding `gap` frames between.

    Frames within one take are near duplicates: the pose is held still, so at 15
    frames per second two frames one tick apart are the same drawing 67 ms later.
    Selecting the late part by striding the whole list therefore puts a validation
    frame one tick away from a training frame of the same take, and the validation
    score measures memorisation rather than generalisation. A contiguous block from
    the end of each take, separated from the training block by `gap` discarded
    frames, is the smallest change that removes that adjacency.

    Args:
        records: frames of one or more complete takes.
        fraction: share of each take that goes to the late part, in 0.0..1.0.
        gap: frames discarded between the two blocks, per take.

    Returns:
        (early, late), both ordered by pose then frame index.

    Raises:
        ValueError: if a take is too short to give both blocks at least one frame.
    """
    if gap < 0:
        raise ValueError(f"gap must not be negative, got {gap}")

    by_take: dict[tuple[str, str], list[Record]] = {}
    for record in records:
        by_take.setdefault((record.session, record.pose), []).append(record)

    early: list[Record] = []
    late: list[Record] = []
    for key, frames in by_take.items():
        frames.sort(key=lambda r: r.frame_index)
        count = len(frames)
        late_count = max(1, round(count * fraction))
        if count - late_count < 2:
            raise ValueError(
                f"take {key[1]!r} in session {key[0]!r} holds only {count} frames, "
                f"too few for a held-out block and a training frame beside it"
            )
        # Keep as much of the gap as the take can afford, so a short take still
        # ends up with a real separation rather than an empty training block.
        effective_gap = min(gap, count - late_count - 1)
        early_count = count - late_count - effective_gap
        early.extend(frames[:early_count])
        late.extend(frames[count - late_count :])

    order = lambda r: (POSES.index(r.pose), r.frame_index, str(r.path))  # noqa: E731
    return sorted(early, key=order), sorted(late, key=order)


def split_groups(
    records: list[Record],
    holdout_fraction: float = 0.2,
    validation_fraction: float = 0.2,
) -> Split:
    """Divide records so that every set holds whole near-duplicate groups.

    This is the mode for a dataset without recording sessions, where the `session`
    column carries a near-duplicate cluster id instead. No gap is applied: groups
    hold a handful of frames with no temporal order, and group-level disjointness
    is what prevents a frame's twin from landing on the other side.

    Group ids are assigned per class in scan order, so a fixed stride through the
    sorted id list lands on every class in proportion — which is why held-out
    groups are chosen by stride rather than by shuffle at the edge of the list.

    Args:
        records: every record from the manifest.
        holdout_fraction: share of groups held out for pool and test.
        validation_fraction: share of the remaining groups used for validation.

    Returns:
        A `Split` whose four sets share no group.

    Raises:
        ValueError: if a fraction is outside 0.0..1.0, or fewer than 10 groups
            exist, which would make a stratified stride meaningless.
    """
    for name, value in (
        ("holdout_fraction", holdout_fraction),
        ("validation_fraction", validation_fraction),
    ):
        if not 0.0 < value < 1.0:
            raise ValueError(f"{name} must be in (0, 1), got {value}")

    known = sessions_in(records)
    if len(known) < 10:
        raise ValueError(f"need at least 10 groups for a group split, found {len(known)}")

    step = max(2, round(1 / holdout_fraction))
    held = known[::step]
    held_set = set(held)

    pool_groups = set(held[::2])
    test_groups = held_set - pool_groups

    remaining = [group for group in known if group not in held_set]
    validation_groups = set(remaining[::step])
    train_groups = set(remaining) - validation_groups

    if not (pool_groups and test_groups and train_groups):
        raise ValueError("the split produced an empty set; raise holdout_fraction or add groups")

    def take(groups: set[str]) -> tuple[Record, ...]:
        return tuple(
            sorted((r for r in records if r.session in groups), key=lambda r: (POSES.index(r.pose), str(r.path)))
        )

    return Split(
        train=take(train_groups),
        validation=take(validation_groups),
        adaptation_pool=take(pool_groups),
        test=take(test_groups),
    )


def split(
    records: list[Record],
    test_session: str | None = None,
    validation_fraction: float = 0.2,
    pool_fraction: float = 0.5,
    seed: int = 0,
    gap: int = GAP_FRAMES,
) -> Split:
    """Divide records into train, validation, adaptation pool and test.

    Both carves are contiguous in time with a gap, because frames of one take are
    near duplicates. See `_carve`.

    Args:
        records: every record from the manifest.
        test_session: session to hold out. None holds out the newest session,
            which is the natural choice when an earlier sitting trains the model.
        validation_fraction: share of each training take reserved for validation,
            in 0.0..1.0.
        pool_fraction: share of each held-out take reserved for the adaptation
            pool, in 0.0..1.0.
        seed: accepted for backwards compatibility; the carve is deterministic and
            does not sample.
        gap: frames discarded between the two blocks of every take.

    Returns:
        A `Split` whose four sets are disjoint.

    Raises:
        ValueError: if either fraction is outside 0.0..1.0, if fewer than two
            sessions are present, or if the named test session holds no records.
            Without a second sitting there is no held-out axis, so it fails here
            rather than dressing a frame-level split up as one.
    """
    for name, value in (("validation_fraction", validation_fraction), ("pool_fraction", pool_fraction)):
        if not 0.0 < value < 1.0:
            raise ValueError(f"{name} must be in (0, 1), got {value}")

    known = sessions_in(records)
    if len(known) < 2:
        raise ValueError(
            "need at least two recording sessions to hold one out, found "
            f"{len(known)} — record a second sitting on another day or in another room"
        )

    held_out = test_session or known[-1]
    if held_out not in known:
        raise ValueError(f"test session {held_out!r} not present in the manifest")

    train_records = [r for r in records if r.session != held_out]
    held_records = [r for r in records if r.session == held_out]

    if not train_records:
        raise ValueError(f"no records outside the held-out session {held_out!r}")
    if not held_records:
        raise ValueError(f"no records in the held-out session {held_out!r}")

    train, validation = _carve(train_records, validation_fraction, gap)
    pool, test = _carve(held_records, pool_fraction, gap)

    return Split(
        train=tuple(train),
        validation=tuple(validation),
        adaptation_pool=tuple(pool),
        test=tuple(test),
    )
