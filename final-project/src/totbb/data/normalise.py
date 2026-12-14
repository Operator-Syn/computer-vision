"""Canonical silhouette normalisation.

Single responsibility: turn one extracted silhouette into the fixed-size binary
image the classifier consumes, in a way that removes position, size and frame
placement while preserving the shape itself.

This is the module the project is named after. Everything downstream compares
128x128 masks, so the comparison is about pose only once this step has removed
where the player stood and how large they appeared.

The transform is deliberately aspect-preserving. Squashing a tall player into a
square would make a crouch resemble an idle stand, which is the one confusion the
classifier is already at risk of.
"""

from __future__ import annotations

import cv2
import numpy as np

from ...camera.silhouette import Silhouette

# Side length of the canonical image in pixels. 128 is the smallest size at which
# a raised arm and a lowered one remain distinguishable after resampling, and it
# keeps CPU inference well inside the 66 ms frame budget.
DEFAULT_SIZE = 128

# A resized binary mask is grey at its edges; anything at or above this value
# becomes foreground again. 127 is the midpoint of the 0..255 range, so a
# resampled pixel counts as filled when more than half of it was covered.
BINARY_REBINARISE_THRESHOLD = 127


def canonical_mask(silhouette: Silhouette, size: int = DEFAULT_SIZE) -> np.ndarray:
    """Crop, centre, pad and resize one silhouette into a square binary image.

    Args:
        silhouette: an extracted silhouette, as returned by
            `silhouette.extract`. Its `mask` and `bbox` are read; the other
            fields are unused here.
        size: side length of the output image in pixels. Must be positive.

    Returns:
        `uint8` array of shape (size, size) containing only 0 and 255. The
        player's outline is centred, scaled so its longer side spans the image,
        and the original aspect ratio is preserved by padding the shorter side
        rather than stretching it.

    Side effects:
        None. The input silhouette is not modified.

    Raises:
        ValueError: if size is not positive, or if the silhouette's bounding box
            is empty.
    """
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")

    x, y, width, height = silhouette.bbox
    if width <= 0 or height <= 0:
        raise ValueError(f"silhouette has an empty bounding box: {silhouette.bbox}")

    # 1. Crop to the bounding box. This is the translation normalisation: two
    #    instances of the same pose at different screen positions now start from
    #    the same corner.
    cropped = silhouette.mask[y : y + height, x : x + width]

    # 2. Pad the shorter side so the crop becomes square. Padding, not resizing to
    #    a square, is what preserves the aspect ratio: a stretch would make a
    #    crouch and a stand occupy the same vertical extent.
    side = max(width, height)
    pad_top = (side - height) // 2
    pad_bottom = side - height - pad_top
    pad_left = (side - width) // 2
    pad_right = side - width - pad_left
    squared = cv2.copyMakeBorder(
        cropped,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=0,
    )

    # 3. Resize to the canonical size. INTER_AREA is the correct filter for
    #    shrinking; on a binary mask it produces grey edge pixels, which step 4
    #    puts back to two values.
    resized = cv2.resize(squared, (size, size), interpolation=cv2.INTER_AREA)

    # 4. Re-binarise so the output is a mask rather than a grey image. Thresholding
    #    at the midpoint of the coverage range keeps the area roughly proportional
    #    to the original rather than eroding or thickening the outline.
    _, binary = cv2.threshold(resized, BINARY_REBINARISE_THRESHOLD, 255, cv2.THRESH_BINARY)

    return binary.astype(np.uint8)


def empty_mask(size: int = DEFAULT_SIZE) -> np.ndarray:
    """Return the all-zero canonical mask, for frames with no player.

    Args:
        size: side length of the output image in pixels.

    Returns:
        `uint8` array of shape (size, size) filled with 0.

    Raises:
        ValueError: if size is not positive.

    Side effects:
        None.
    """
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    return np.zeros((size, size), dtype=np.uint8)
