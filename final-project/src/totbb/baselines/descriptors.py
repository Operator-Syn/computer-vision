"""Four hand-made shape descriptors, each a distance between two masks.

Single responsibility: turn a stored 128x128 mask into the representation one
descriptor compares, and compute that descriptor's distance for many pairs at
once.

The stored masks were already cropped to the figure, padded to a square and
scaled to 128x128 by the importer (`docs/method/03-data-cleaning.md`,
`src/totbb/data/public.py`). So "raw" here means no extra alignment on top of the
stored mask: it is the mask as written to disk, not the source photograph.

The four descriptors are:

* `raw_iou`: one minus the intersection over union of the stored masks.
* `aligned_iou`: each mask's centroid moved to the image centre and its area
  scaled so the square root of the area equals `scale`, then one minus IoU.
  Each mask is normalised once, when it is prepared.
* `hu`: the distance `cv2.matchShapes(a, b, cv2.CONTOURS_MATCH_I1, 0)` returns
  for the largest outer contours, evaluated from each mask's Hu moments so many
  pairs cost one numpy expression per moment.
* `turning_dtw`: the turning-angle signature of the largest outer contour,
  resampled at `points` places and compared with dynamic time warping (DTW).

Distances are symmetric and zero for identical masks. A pair of empty masks has
IoU 1 by definition here (distance 0); one empty mask has distance 1. Hu moments
of an empty mask are all zero, and the OpenCV rule then applies: zero against
nonzero is the largest float64. Turning angles need a contour, so an empty mask
is refused.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import pi, sqrt
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from ...data.dataset import Record

MASK_SIZE = 128

# OpenCV's own threshold for a usable Hu moment, from `matchShapes`.
HU_EPS = 1e-5

# Turning-angle resolution: one sample for every four pixels of the 128-pixel
# side. On the validation split it matched or beat 16, 24, 48 and 64 samples and
# is the fastest of those that scored alike.
DEFAULT_POINTS = 32

# Sakoe-Chiba band radius, in samples. One sample is the narrowest band that can
# absorb a half-sample shift in where the contour was sampled; on the validation
# split it scored above 0, 2, 3, 4 and 6, which let unlike poses warp onto each
# other.
DEFAULT_BAND = 1

# Square root of a mask's pixel area after scale normalisation. It was the best
# of 32, 36, 40, 48 and 64 on the validation split. The smallest square root of
# area in the training split is 37.3 pixels, so all but four of its 3,059 masks
# shrink; those four grow by at most 7% and may lose a border pixel.
DEFAULT_SCALE = 40.0

# Rows of query masks converted to float32 at once. With 128x128 masks the block
# is 32 MB, and the block product stays far smaller than that.
IOU_QUERY_CHUNK = 512

# Rows of reference masks converted to float32 at once; 512 rows is 32 MB.
IOU_REFERENCE_CHUNK = 512

# (query, reference) pairs whose DTW grids are filled at once. At 64 points the
# two float64 grids and two int32 grids for one pair are about 1.5 KB, so 32768
# pairs stay near 50 MB, plus the row temporaries.
DTW_PAIR_CHUNK = 32768

# Query rows per DTW block, so the flattened pair index stays bounded too.
DTW_QUERY_CHUNK = 256

# Reference rows per Hu-moment block. Seven moments over 1024 references for one
# block of query rows is a few megabytes, instead of an (n, m, 7) cube.
HU_REFERENCE_CHUNK = 1024

DESCRIPTOR_NAMES = ("raw_iou", "aligned_iou", "hu", "turning_dtw")

# What one prepared row holds: packed binary pixels (uint8, one byte per pixel,
# so the training block of 3,000 masks is 50 MB rather than 400) or a short
# vector of floats (Hu moments or turning angles).
Prepared = NDArray[np.uint8] | NDArray[np.float64]


def load_mask(path: str | Path) -> NDArray[np.bool_]:
    """Read one stored mask as a 128x128 boolean foreground.

    Args:
        path: PNG written by the importer.

    Returns:
        True where the mask is foreground (grey level above 127).

    Raises:
        FileNotFoundError: if the file cannot be read.
    """
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"unreadable mask: {path}")
    if mask.shape[:2] != (MASK_SIZE, MASK_SIZE):
        mask = cv2.resize(mask, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_NEAREST)
    return mask > 127


def _largest_contour(mask: NDArray[np.bool_]) -> NDArray[np.float32]:
    """Return the largest outer contour as an (n, 1, 2) float32 point array.

    The (n, 1, 2) shape with two channels is what `cv2.moments` and
    `cv2.matchShapes` read as a contour; an (n, 2) array is read as an image
    instead, which silently gives different moments.

    Raises:
        ValueError: if the mask has no foreground, so no contour exists.
    """
    if not mask.any():
        raise ValueError("the mask has no foreground, so it has no contour")
    contours, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("the mask has no foreground, so it has no contour")
    contour = max(contours, key=cv2.contourArea)
    return contour.astype(np.float32)


def _empty(width: int) -> NDArray[np.float64]:
    """Return a prepared array with no rows, for an empty record set."""
    return np.zeros((0, width), np.float64)


def _raw_rows(records: Sequence[Record]) -> NDArray[np.uint8]:
    """Stack the stored masks, flattened, with no alignment."""
    rows = [load_mask(record.path).ravel() for record in records]
    if not rows:
        return np.zeros((0, MASK_SIZE * MASK_SIZE), np.uint8)
    return np.stack(rows).astype(np.uint8)


def align_mask(mask: NDArray[np.bool_], scale: float) -> NDArray[np.bool_]:
    """Move a mask's centroid to the image centre and normalise its area.

    Args:
        mask: a 128x128 boolean foreground.
        scale: the square root of the pixel area after normalisation, in pixels.

    Returns:
        The re-aligned mask. Nearest-neighbour sampling keeps it binary; a
        one-pixel edge may move, but the area is within a pixel of `scale` squared.

    Raises:
        ValueError: if the mask is empty, because its centroid and scale are
            undefined, or if `scale` is not positive.
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    area = float(mask.sum())
    if area == 0:
        raise ValueError("an empty mask has no centroid and no area to normalise")
    rows, columns = np.nonzero(mask)
    centroid_x = float(columns.mean())
    centroid_y = float(rows.mean())
    factor = scale / sqrt(area)
    centre = (MASK_SIZE - 1) / 2
    matrix = np.array(
        [
            [factor, 0.0, centre - factor * centroid_x],
            [0.0, factor, centre - factor * centroid_y],
        ],
        np.float64,
    )
    warped = cv2.warpAffine(
        mask.astype(np.uint8) * 255,
        matrix,
        (MASK_SIZE, MASK_SIZE),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )
    return warped > 127


def _aligned_rows(records: Sequence[Record], scale: float) -> NDArray[np.uint8]:
    """Normalise each mask once, then flatten it."""
    rows = [align_mask(load_mask(record.path), scale).ravel() for record in records]
    if not rows:
        return np.zeros((0, MASK_SIZE * MASK_SIZE), np.uint8)
    return np.stack(rows).astype(np.uint8)


def hu_moments(mask: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Return the seven Hu moments of the largest outer contour, or zeros if empty.

    The moments are the raw signed values `cv2.HuMoments` gives for
    `cv2.moments(contour)`, which is what `cv2.matchShapes` compares.
    """
    if not mask.any():
        return np.zeros(7, np.float64)
    return cv2.HuMoments(cv2.moments(_largest_contour(mask))).ravel().astype(np.float64)


def _hu_rows(records: Sequence[Record]) -> NDArray[np.float64]:
    """Compute each mask's Hu moments once."""
    rows = [hu_moments(load_mask(record.path)) for record in records]
    if not rows:
        return _empty(7)
    return np.stack(rows)


def turning_points(mask: NDArray[np.bool_], points: int = DEFAULT_POINTS) -> NDArray[np.float64]:
    """Resample the largest outer contour at `points` places equally spaced along it.

    The sequence starts at the contour's topmost point, and at the leftmost of
    those when several share the top row. Starting from a geometric feature
    rather than the contour's stored first point makes the signature independent
    of where `cv2.findContours` began.

    Args:
        mask: a 128x128 boolean foreground.
        points: number of samples; the contour is treated as closed.

    Returns:
        (points, 2) float64 points in (x, y) order, the first at the start point.

    Raises:
        ValueError: if `points` is below 3 or the mask has no foreground.
    """
    if points < 3:
        raise ValueError(f"points must be at least 3, got {points}")
    contour = _largest_contour(mask).reshape(-1, 2).astype(np.float64)

    # Close the polygon and drop repeated vertices, which would make the
    # arc-length position ambiguous.
    closed = np.vstack([contour, contour[:1]])
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    keep = lengths > 0
    starts = closed[:-1][keep]
    ends = closed[1:][keep]
    lengths = lengths[keep]
    if len(lengths) == 0:
        raise ValueError("the contour has no length to sample")
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    perimeter = float(cumulative[-1])

    # Topmost then leftmost: lexsort's last key is the primary one.
    first = int(np.lexsort((contour[:, 0], contour[:, 1]))[0])
    start_point = contour[first]
    matches = np.nonzero(np.all(starts == start_point, axis=1))[0]
    start_distance = float(cumulative[matches[0]]) if len(matches) else 0.0

    positions = (start_distance + np.arange(points) * (perimeter / points)) % perimeter
    segments = np.searchsorted(cumulative, positions, side="right") - 1
    segments = np.clip(segments, 0, len(lengths) - 1)
    within = (positions - cumulative[segments]) / lengths[segments]
    return starts[segments] + within[:, None] * (ends[segments] - starts[segments])


def _wrap_angle(angle: NDArray[np.float64]) -> NDArray[np.float64]:
    """Wrap angles into (-pi, pi]."""
    wrapped = np.mod(angle + pi, 2 * pi) - pi
    return np.where(wrapped <= -pi, wrapped + 2 * pi, wrapped)


def turn_angle_sequence(mask: NDArray[np.bool_], points: int = DEFAULT_POINTS) -> NDArray[np.float64]:
    """Return the turning angle at each of `points` contour samples.

    The turning angle at a sample is the change in direction between the segment
    ending there and the segment before it, wrapped into (-pi, pi]. The sequence
    is the same length as the sample sequence: one angle per sample.
    """
    samples = turning_points(mask, points)
    steps = np.diff(np.vstack([samples, samples[:1]]), axis=0)
    directions = np.arctan2(steps[:, 1], steps[:, 0])
    return _wrap_angle(directions - np.roll(directions, 1))


def _turning_rows(records: Sequence[Record], points: int) -> NDArray[np.float64]:
    """Compute each mask's turning-angle signature once."""
    rows = [turn_angle_sequence(load_mask(record.path), points) for record in records]
    if not rows:
        return _empty(points)
    return np.stack(rows)


def prepare(
    records: Sequence[Record],
    descriptor: str,
    *,
    points: int = DEFAULT_POINTS,
    scale: float = DEFAULT_SCALE,
) -> Prepared:
    """Turn each record's mask into the representation `descriptor` compares.

    Args:
        records: frames to prepare.
        descriptor: one of `DESCRIPTOR_NAMES`.
        points: turning-angle samples, used by `turning_dtw` only.
        scale: square root of the normalised area, used by `aligned_iou` only.

    Returns:
        One row per record: 16384 binary pixels for the two IoU descriptors,
        seven Hu moments for `hu`, or `points` turning angles for `turning_dtw`.
        With no records the shape has zero rows.

    Raises:
        ValueError: for an unknown descriptor, or for a mask the descriptor
            cannot represent (empty for `aligned_iou` and `turning_dtw`).
    """
    if descriptor == "raw_iou":
        return _raw_rows(records)
    if descriptor == "aligned_iou":
        return _aligned_rows(records, scale)
    if descriptor == "hu":
        return _hu_rows(records)
    if descriptor == "turning_dtw":
        return _turning_rows(records, points)
    raise ValueError(f"unknown descriptor {descriptor!r}, expected one of {DESCRIPTOR_NAMES}")


def iou_distances(queries: Prepared, references: Prepared) -> NDArray[np.float64]:
    """Return one minus IoU for every query/reference pair.

    Both arguments are (n, 128*128) binary rows. Blocks of rows are converted to
    float32 and multiplied, so the full pair matrix is never held and the largest
    temporary is one block product. Intersections are counted exactly: they are
    integers below 16384, which float32 represents exactly.

    Two empty masks have IoU 1 (distance 0); one empty mask has IoU 0.
    """
    query_rows = np.asarray(queries)
    reference_rows = np.asarray(references)
    query_count = len(query_rows)
    reference_count = len(reference_rows)
    result = np.zeros((query_count, reference_count), np.float64)
    if query_count == 0 or reference_count == 0:
        return result
    reference_area = reference_rows.sum(axis=1, dtype=np.float64)
    for query_start in range(0, query_count, IOU_QUERY_CHUNK):
        query_block = query_rows[query_start : query_start + IOU_QUERY_CHUNK].astype(np.float32)
        query_area = query_block.sum(axis=1, dtype=np.float64)
        for reference_start in range(0, reference_count, IOU_REFERENCE_CHUNK):
            reference_block = reference_rows[reference_start : reference_start + IOU_REFERENCE_CHUNK].astype(np.float32)
            intersection = (query_block @ reference_block.T).astype(np.float64)
            union = query_area[:, None] + reference_area[None, reference_start : reference_start + len(reference_block)]
            union -= intersection
            # Empty against empty: an undefined IoU, treated as an identical pair.
            iou = np.divide(intersection, union, out=np.ones_like(intersection), where=union > 0)
            row = slice(query_start, query_start + len(query_block))
            column = slice(reference_start, reference_start + len(reference_block))
            result[row, column] = 1.0 - iou
    return result


def _hu_inverse(moments: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return 1 / (sign(h) * log10 |h|), the quantity `matchShapes` I1 compares.

    Divisions that OpenCV does not guard are left as numpy gives them: a moment
    of magnitude 1, whose log is zero, gives an infinite value.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 / (np.sign(moments) * np.log10(np.abs(moments)))


def hu_distances(queries: Prepared, references: Prepared) -> NDArray[np.float64]:
    """Return the `cv2.matchShapes` I1 distance for every pair of moment rows.

    OpenCV sums |1/m_i - 1/m'_i| over the moments where both magnitudes exceed
    1e-5, with m_i = sign(h_i) * log10 |h_i|, and returns the largest float64
    when exactly one of the two shapes has every moment zero. The vectorised
    version reproduces that rule, including its threshold, one moment at a time
    so no (queries x references x 7) cube is ever held.

    Args:
        queries: (n, 7) Hu moments, from `prepare(..., "hu")`.
        references: (m, 7) Hu moments.

    Returns:
        (n, m) float64 distances. An empty shape against a non-empty one gives
        `np.finfo(np.float64).max`, as `cv2.matchShapes` does.
    """
    first = np.asarray(queries, np.float64)
    second = np.asarray(references, np.float64)
    result = np.zeros((len(first), len(second)), np.float64)
    if len(first) == 0 or len(second) == 0:
        return result
    inverse_first = _hu_inverse(first)
    for start in range(0, len(second), HU_REFERENCE_CHUNK):
        block = second[start : start + HU_REFERENCE_CHUNK]
        inverse_block = _hu_inverse(block)
        subtotal = np.zeros((len(first), len(block)), np.float64)
        for moment in range(7):
            left = first[:, moment][:, None]
            right = block[:, moment][None, :]
            usable = (np.abs(left) > HU_EPS) & (np.abs(right) > HU_EPS)
            terms = np.abs(inverse_first[:, moment][:, None] - inverse_block[:, moment][None, :])
            subtotal += np.where(usable, terms, 0.0)
        result[:, start : start + len(block)] = subtotal

    first_exists = np.any(first != 0, axis=1)
    second_exists = np.any(second != 0, axis=1)
    result = np.where(first_exists[:, None] != second_exists[None, :], np.finfo(np.float64).max, result)
    return result


def _dtw_costs(queries: NDArray[np.float64], references: NDArray[np.float64], band: int) -> NDArray[np.float64]:
    """Return the path-length-normalised DTW cost for each row pair.

    The scalar recurrence is

        cost[i, j] = |a[i] - b[j]| + min(cost[i-1, j-1], cost[i-1, j], cost[i, j-1])

    and it is evaluated a whole row at a time across every pair at once. Within
    one row the b[i, j-1] term is a running minimum, so unrolling the left moves
    gives

        cost[i, j] = prefix[j] + min_{k <= j} (best[i-1, k] - prefix[k-1])

    where `prefix[j]` is the sum of the cell costs from the row's first column
    through j. The running minimum is taken with `<=`, so a tie prefers entering
    at j (a diagonal or vertical move) over a left move, which is the scalar
    order: diagonal, then up, then left. The number of cells on the chosen path
    is carried in a second array and the total is divided by it.

    The previous row is stored with one extra `inf` column on the left, so the
    cell left of column 0 needs no branch.
    """
    pairs, length = queries.shape
    padded = length + 1
    previous_cost = np.full((pairs, padded), np.inf)
    previous_count = np.zeros((pairs, padded), np.int32)
    current_cost = np.full((pairs, padded), np.inf)
    current_count = np.zeros((pairs, padded), np.int32)
    columns = np.arange(2 * min(band, length - 1) + 1, dtype=np.int64)

    for i in range(length):
        current_cost.fill(np.inf)
        current_count.fill(0)
        first = max(0, i - band)
        last = min(length, i + band + 1)
        width = last - first

        cell = np.abs(queries[:, i, None] - references[:, first:last])
        prefix = np.cumsum(cell, axis=1)

        left_cost = previous_cost[:, first:last]
        same_column_cost = previous_cost[:, first + 1 : last + 1]
        take_diagonal = left_cost <= same_column_cost
        best_previous = np.where(take_diagonal, left_cost, same_column_cost)
        best_previous_count = np.where(
            take_diagonal, previous_count[:, first:last], previous_count[:, first + 1 : last + 1]
        )

        entry = best_previous - prefix + cell
        if i == 0:
            entry[:, 0] = 0.0  # the origin has no predecessor and costs nothing yet

        # Prefix minimum of `entry` along the row, in log2(width) passes: after
        # pass s every column holds the minimum over the s columns to its left.
        # A tie keeps the right-hand block, so the latest column wins, which is
        # the scalar order (a diagonal or vertical entry beats a left move).
        best_entry = entry
        best_index = np.tile(columns[:width], (pairs, 1))
        step = 1
        while step < width:
            shifted_entry = np.full_like(best_entry, np.inf)
            shifted_entry[:, step:] = best_entry[:, :-step]
            shifted_index = np.zeros_like(best_index)
            shifted_index[:, step:] = best_index[:, :-step]
            take = shifted_entry < best_entry
            best_entry = np.where(take, shifted_entry, best_entry)
            best_index = np.where(take, shifted_index, best_index)
            step *= 2

        current_cost[:, first + 1 : last + 1] = prefix + best_entry
        chosen_count = np.take_along_axis(best_previous_count, best_index, axis=1)
        current_count[:, first + 1 : last + 1] = chosen_count + (columns[:width][None, :] - best_index + 1)

        previous_cost, current_cost = current_cost, previous_cost
        previous_count, current_count = current_count, previous_count

    total = previous_cost[:, length]
    count = previous_count[:, length]
    return np.divide(total, count, out=np.full(pairs, np.inf), where=count > 0)


def dtw_distances(queries: Prepared, references: Prepared, band: int) -> NDArray[np.float64]:
    """Return the DTW distance between every query and reference angle sequence.

    Pairs are flattened and handed to `_dtw_costs` in blocks, so the grid is only
    ever filled for a bounded number of pairs even when one descriptor is scored
    against thousands of templates.

    Args:
        queries: (n, N) turning-angle sequences.
        references: (m, N) turning-angle sequences.
        band: Sakoe-Chiba radius in samples; at least `N - 1` means no band.

    Returns:
        (n, m) float64 distances, each divided by its warping path length.

    Raises:
        ValueError: if the two sequence lengths differ, `band` is negative, or a
            sequence has fewer than two samples.
    """
    first = np.asarray(queries, np.float64)
    second = np.asarray(references, np.float64)
    if first.ndim != 2 or second.ndim != 2:
        raise ValueError("angle sequences must be two-dimensional")
    if first.shape[1] != second.shape[1]:
        raise ValueError(f"sequence lengths differ: {first.shape[1]} and {second.shape[1]}")
    if first.shape[1] < 2:
        raise ValueError("a sequence needs at least two samples")
    if band < 0:
        raise ValueError(f"band must not be negative, got {band}")

    result = np.zeros((len(first), len(second)), np.float64)
    if len(first) == 0 or len(second) == 0:
        return result
    references_count = len(second)
    for query_start in range(0, len(first), DTW_QUERY_CHUNK):
        query_block = first[query_start : query_start + DTW_QUERY_CHUNK]
        pair_count = len(query_block) * references_count
        for pair_start in range(0, pair_count, DTW_PAIR_CHUNK):
            index = np.arange(pair_start, min(pair_start + DTW_PAIR_CHUNK, pair_count))
            query_index = index // references_count
            reference_index = index % references_count
            costs = _dtw_costs(query_block[query_index], second[reference_index], band)
            result[query_start + query_index, reference_index] = costs
    return result


def pairwise(
    queries: Prepared,
    references: Prepared,
    descriptor: str,
    *,
    band: int = DEFAULT_BAND,
) -> NDArray[np.float64]:
    """Return the (queries x references) distance matrix for one descriptor.

    Args:
        queries: rows from `prepare`.
        references: rows from `prepare` for the same descriptor.
        descriptor: one of `DESCRIPTOR_NAMES`.
        band: Sakoe-Chiba radius, used by `turning_dtw` only.

    Raises:
        ValueError: for an unknown descriptor.
    """
    if descriptor in ("raw_iou", "aligned_iou"):
        return iou_distances(queries, references)
    if descriptor == "hu":
        return hu_distances(np.asarray(queries, np.float64), np.asarray(references, np.float64))
    if descriptor == "turning_dtw":
        return dtw_distances(np.asarray(queries, np.float64), np.asarray(references, np.float64), band)
    raise ValueError(f"unknown descriptor {descriptor!r}, expected one of {DESCRIPTOR_NAMES}")


def recipe(
    descriptor: str,
    *,
    points: int = DEFAULT_POINTS,
    band: int = DEFAULT_BAND,
    scale: float = DEFAULT_SCALE,
) -> dict[str, Any]:
    """Return the JSON-serialisable settings that define one descriptor.

    Written into every run record, so a stored result says exactly what produced
    it. Only the parameters the descriptor uses are included.
    """
    if descriptor == "raw_iou":
        return {"descriptor": "raw_iou", "alignment": "none beyond the stored mask"}
    if descriptor == "aligned_iou":
        return {
            "descriptor": "aligned_iou",
            "alignment": "centroid at the image centre, square root of area set to scale",
            "scale": scale,
            "interpolation": "nearest",
        }
    if descriptor == "hu":
        return {
            "descriptor": "hu",
            "moments": "Hu moments of the largest outer contour",
            "method": "cv2.CONTOURS_MATCH_I1",
            "zero_moment_threshold": HU_EPS,
        }
    if descriptor == "turning_dtw":
        return {
            "descriptor": "turning_dtw",
            "points": points,
            "band": band,
            "normalisation": "warping path length",
            "start": "topmost then leftmost contour point",
        }
    raise ValueError(f"unknown descriptor {descriptor!r}, expected one of {DESCRIPTOR_NAMES}")
