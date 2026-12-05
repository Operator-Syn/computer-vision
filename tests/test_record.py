"""Tests for the capture tool's pure logic.

The interactive loop needs a camera and a person, so it is not covered here. What
is covered is the part that decides which condition comes next and what a
manifest row contains, because a mislabelled burst cannot be recovered afterwards.
"""

from __future__ import annotations

import io

import pytest

from totbb.record import MANIFEST_COLUMNS, build_plan, write_manifest_row


def test_plan_is_ordered_by_distance_then_pose() -> None:
    """The operator should move the camera once per distance, not once per pose."""
    plan = build_plan(["idle", "arms_up"], [1.5, 3.0])

    ordered = [(c.distance_m, c.pose) for c in plan]

    assert ordered == [(1.5, "idle"), (1.5, "arms_up"), (3.0, "idle"), (3.0, "arms_up")]


def test_plan_size_is_the_product() -> None:
    """Every pose appears at every distance exactly once."""
    plan = build_plan(["idle", "arms_out", "arms_up", "crouch"], [1.5, 3.0])

    assert len(plan) == 8


def test_empty_poses_is_rejected() -> None:
    """A plan with no labels would produce unlabelled frames."""
    with pytest.raises(ValueError):
        build_plan([], [1.5])


def test_empty_distances_is_rejected() -> None:
    """A plan with no distances would leave the distance field meaningless."""
    with pytest.raises(ValueError):
        build_plan(["idle"], [])


def test_non_positive_distance_is_rejected() -> None:
    """Distance is measured physically; zero or negative is a typing error."""
    with pytest.raises(ValueError):
        build_plan(["idle"], [0.0])
    with pytest.raises(ValueError):
        build_plan(["idle"], [-1.5])


def test_manifest_row_follows_declared_column_order() -> None:
    """The row must match the header written at the start of the file."""
    buffer = io.StringIO()
    row = {column: f"v_{column}" for column in MANIFEST_COLUMNS}

    write_manifest_row(buffer, row)

    written = buffer.getvalue().strip().split(",")
    assert written == [f"v_{column}" for column in MANIFEST_COLUMNS]


def test_missing_manifest_value_is_loud() -> None:
    """A partial row would silently shift every column after it."""
    buffer = io.StringIO()
    row = {column: "x" for column in MANIFEST_COLUMNS}
    del row["pose"]

    with pytest.raises(KeyError):
        write_manifest_row(buffer, row)
