"""Tests for near-twin purging.

Masks are 128x128 PNGs written to tmp_path. Each mask is one filled block on an
8x8 grid of 16-pixel cells, so two masks in different cells have a signature IoU
of exactly zero and two in the same cell with the same width are identical. A
narrower block in the same cell gives a known partial overlap.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import cv2
import numpy as np
import pytest

from totbb.dataset import POSES, Record, Split
from totbb.purge import PurgeReport, purge_split, residual_neighbour_iou


class Factory:
    """Write block masks and hand back records for them."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.count = 0

    def record(self, pose: str, cell: int, width: int = 16) -> Record:
        """Write a mask with a block in grid `cell`, `width` pixels wide, and describe it."""
        mask = np.zeros((128, 128), np.uint8)
        row, column = divmod(cell, 8)
        mask[row * 16 : row * 16 + 16, column * 16 : column * 16 + width] = 255
        path = self.root / f"{self.count:04d}.png"
        cv2.imwrite(str(path), mask)
        self.count += 1
        return Record(path, "p", f"g{self.count}", pose, self.count)


def base_split(factory: Factory, twin_cells: dict[str, int] | None = None) -> Split:
    """Build a split whose sets use disjoint cells, plus optional train twins of test frames.

    Args:
        factory: mask writer.
        twin_cells: pose -> cell. A test frame is drawn in that cell and a train
            frame is drawn identically, for each pose named.
    """
    twin_cells = twin_cells or {}
    train, validation, pool, test = [], [], [], []
    for index, pose in enumerate(POSES):
        # Cells 0-15 train, 16-31 validation, 32-47 pool, 48-63 test; four per class.
        for offset in range(3):
            train.append(factory.record(pose, index * 4 + offset))
            validation.append(factory.record(pose, 16 + index * 4 + offset))
            pool.append(factory.record(pose, 32 + index * 4 + offset))
            test.append(factory.record(pose, 48 + index * 4 + offset))
        if pose in twin_cells:
            train.append(factory.record(pose, twin_cells[pose]))
            test.append(factory.record(pose, twin_cells[pose]))
    return Split(tuple(train), tuple(validation), tuple(pool), tuple(test))


def standing_twin(split: Split) -> Record:
    """Return the test frame `base_split` drew as a twin of a train frame for 'standing'."""
    return [r for r in split.test if r.pose == "standing"][-1]


def test_identical_pair_across_train_and_test_is_purged(tmp_path):
    """A twin in test is removed, and only the twin."""
    split = base_split(Factory(tmp_path), {"standing": 63})

    purged, report = purge_split(split)

    assert len(purged.test) == len(split.test) - 1
    assert standing_twin(split) not in purged.test
    assert report.removed_per_class["test"]["standing"] == 1


def test_pair_below_threshold_survives(tmp_path):
    """Half-width block in the same cell has IoU 0.5, under the 0.85 threshold."""
    factory = Factory(tmp_path)
    split = base_split(factory)
    half = factory.record("standing", 0, width=8)
    split = dataclasses.replace(split, test=split.test + (half,))

    purged, _ = purge_split(split)

    assert half in purged.test


def test_train_untouched_when_dropping_heldout(tmp_path):
    split = base_split(Factory(tmp_path), {"lying": 63})

    purged, _ = purge_split(split, drop="heldout")

    assert purged.train == split.train


def test_heldout_untouched_when_dropping_train(tmp_path):
    split = base_split(Factory(tmp_path), {"lying": 63})

    purged, report = purge_split(split, drop="train")

    assert (purged.validation, purged.adaptation_pool, purged.test) == (
        split.validation,
        split.adaptation_pool,
        split.test,
    )
    assert len(purged.train) == len(split.train) - 1
    assert report.removed_per_class["train"]["lying"] == 1


@pytest.mark.parametrize("drop", ["heldout", "train"])
def test_no_neighbour_at_or_above_threshold_remains(tmp_path, drop):
    """Twins in validation, pool and test all go, and a re-measure finds none left."""
    factory = Factory(tmp_path)
    split = base_split(factory)
    # Cells 0, 4 and 8 are each a train frame's cell, so each added frame has a train twin.
    split = dataclasses.replace(
        split,
        validation=split.validation + (factory.record("sitting", 0),),
        adaptation_pool=split.adaptation_pool + (factory.record("bending", 4),),
        test=split.test + (factory.record("lying", 8),),
    )

    purged, _ = purge_split(split, drop=drop)

    assert residual_neighbour_iou(split, drop) >= 0.85
    assert residual_neighbour_iou(purged, drop) < 0.85


def test_input_split_is_not_mutated(tmp_path):
    split = base_split(Factory(tmp_path), {"standing": 63})
    before = dataclasses.astuple(split)

    purge_split(split)
    purge_split(split, drop="train")

    assert dataclasses.astuple(split) == before


def test_survivors_keep_their_order(tmp_path):
    factory = Factory(tmp_path)
    split = base_split(factory, {"standing": 63})
    # Put the twin first so removal from the middle of the tuple is exercised.
    twin = standing_twin(split)
    reordered = (twin,) + tuple(r for r in split.test if r is not twin)
    split = dataclasses.replace(split, test=reordered)

    purged, _ = purge_split(split)

    assert purged.test == reordered[1:]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"drop": "everything"}, "drop"),
        ({"threshold": 0.0}, "threshold"),
        ({"threshold": 1.5}, "threshold"),
        ({"threshold": -0.1}, "threshold"),
    ],
)
def test_bad_arguments_raise(tmp_path, kwargs, message):
    split = base_split(Factory(tmp_path))

    with pytest.raises(ValueError, match=message):
        purge_split(split, **kwargs)


def test_threshold_of_one_is_allowed(tmp_path):
    split = base_split(Factory(tmp_path), {"standing": 63})

    purged, _ = purge_split(split, threshold=1.0)

    assert len(purged.test) == len(split.test) - 1


def test_purge_that_empties_a_class_raises(tmp_path):
    """Every test 'lying' frame has a train twin, so purging would erase the class from test."""
    factory = Factory(tmp_path)
    split = base_split(factory)
    # Test lying frames occupy cells 60-62, so drawing the same cells in train makes twins.
    twins = tuple(factory.record("lying", cell) for cell in (60, 61, 62))
    split = dataclasses.replace(split, train=split.train + twins)

    with pytest.raises(ValueError, match=r"lying.*test|test.*lying"):
        purge_split(split)


def test_lower_threshold_never_removes_fewer(tmp_path):
    """Widths 16, 12 and 8 in one cell give IoU 1.0, 0.75 and 0.5 against a full block."""
    factory = Factory(tmp_path)
    split = base_split(factory)
    graded = tuple(factory.record("standing", 0, width=w) for w in (16, 12, 8))
    split = dataclasses.replace(
        split,
        train=split.train + (factory.record("standing", 0),),
        test=split.test + graded,
    )

    removed = []
    for threshold in (1.0, 0.8, 0.6, 0.4, 0.1):
        purged, _ = purge_split(split, threshold=threshold)
        removed.append(len(split.test) - len(purged.test))

    assert removed == sorted(removed)
    assert removed[0] < removed[-1]


def test_report_summary_is_json_serialisable_and_counts_match(tmp_path):
    import json

    split = base_split(Factory(tmp_path), {"standing": 63})

    purged, report = purge_split(split)
    summary = report.summary()

    assert isinstance(report, PurgeReport)
    assert json.loads(json.dumps(summary)) == summary
    assert summary["drop"] == "heldout"
    assert summary["before"]["test"] == len(split.test)
    assert summary["after"]["test"] == len(purged.test)


def test_iou_exactly_at_threshold_is_purged(tmp_path):
    """17 shared pixels of 20 on one side is IoU 0.85 exactly; `>=` must catch it in float arithmetic."""
    factory = Factory(tmp_path)
    split = base_split(factory)
    # In the 32x32 signature a full 16px block is 4x4 = 16 pixels. 16 + 4 / ... is
    # awkward at that scale, so build the signatures directly with a 20-pixel row.
    for record, pixels in ((split.train[0], 20), (split.test[0], 17)):
        mask = np.zeros((128, 128), np.uint8)
        mask[0:4, 0 : pixels * 4] = 255  # one 4-pixel-tall row of `pixels` 4x4 cells
        cv2.imwrite(str(record.path), mask)

    purged, _ = purge_split(split, threshold=0.85)

    assert split.test[0] not in purged.test
