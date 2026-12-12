"""Mask-safe augmentation.

The single rule here: an augmented mask must still be a mask. A rotated binary
image resampled with bilinear interpolation acquires a grey ramp along every edge,
and thresholding that ramp afterwards moves the outline by a pixel in ways that
depend on the angle. Every shape descriptor downstream — and the classifier — then
measures a resampling artefact.

So warps use NEAREST and the result is re-binarised at the same midpoint the
normaliser uses. Rotation is deliberately small: these are poses whose identity is
partly orientation, and a large rotation can turn `arms_out` into something closer
to `idle`.

All randomness comes from a generator the caller owns, so a seeded run reproduces
the same augmentations in the same order.
"""

from __future__ import annotations

import cv2
import numpy as np

# A warped mask is re-thresholded here. Same midpoint as `normalise`, so an
# augmented mask and a clean one share a definition of foreground.
REBINARISE_THRESHOLD = 127

# Degrees. Kept well under the ~36 degrees a natural-photo pipeline can afford.
MAX_ROTATION_DEG = 8.0

# Fractional zoom in either direction.
MAX_ZOOM = 0.08

# Translation as a fraction of width and height.
MAX_SHIFT = 0.04

# Probability of one pixel of dilation or erosion, which is the scale of change a
# camera's threshold jitter actually produces between sittings.
MORPH_CHANCE = 0.25


def augment_mask(
    mask: np.ndarray,
    rng: np.random.Generator,
    max_rotation_deg: float = MAX_ROTATION_DEG,
    max_zoom: float = MAX_ZOOM,
    max_shift: float = MAX_SHIFT,
    flip: bool = True,
    morph_chance: float = MORPH_CHANCE,
) -> np.ndarray:
    """Return an augmented copy of one binary mask.

    Args:
        mask: 2-D uint8 array holding 0 and 255.
        rng: seeded generator, owned by the caller. Seeding per call would give
            every sample in an epoch the same augmentation.
        max_rotation_deg: largest absolute rotation, in degrees.
        max_zoom: largest fractional zoom either way.
        max_shift: largest translation, as a fraction of width and height.
        flip: horizontal flip. Safe only while every class is bilaterally
            symmetric; otherwise it relabels samples silently.
        morph_chance: probability of a one-pixel dilation or erosion.

    Returns:
        A uint8 mask of the same shape containing only 0 and 255.

    Raises:
        ValueError: if the mask is not 2-D or not uint8.
    """
    if mask.ndim != 2:
        raise ValueError(f"expected a 2-D mask, got shape {mask.shape}")
    if mask.dtype != np.uint8:
        raise ValueError(f"expected uint8, got {mask.dtype}")

    height, width = mask.shape[:2]
    centre = (width / 2.0, height / 2.0)

    angle = float(rng.uniform(-max_rotation_deg, max_rotation_deg))
    scale = float(1.0 + rng.uniform(-max_zoom, max_zoom))

    matrix = cv2.getRotationMatrix2D(centre, angle, scale)
    matrix[0, 2] += rng.uniform(-max_shift, max_shift) * width
    matrix[1, 2] += rng.uniform(-max_shift, max_shift) * height

    warped = cv2.warpAffine(
        mask,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    if flip and rng.random() < 0.5:
        warped = np.ascontiguousarray(warped[:, ::-1])

    if morph_chance and rng.random() < morph_chance:
        kernel = np.ones((3, 3), np.uint8)
        warped = cv2.dilate(warped, kernel) if rng.random() < 0.5 else cv2.erode(warped, kernel)

    # Restoration, not decoration: the warp and the morphology can each leave a
    # value that is neither 0 nor 255.
    return (warped >= REBINARISE_THRESHOLD).astype(np.uint8) * 255


def is_binary(mask: np.ndarray) -> bool:
    """Whether a mask holds only 0 and 255, which the classifier assumes."""
    return bool(np.isin(np.unique(mask), (0, 255)).all())
