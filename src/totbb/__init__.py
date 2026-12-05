"""Think Outside the Bounding Box: a webcam silhouette toy, plus the descriptor
study behind it.

The name is the method. A silhouette has to be compared by pose, not by position
or size, so the bounding box is precisely what the descriptors must reason
outside of: crop to the box and compare pixels, and a short player can never
match a tall one; normalise outside it and the comparison becomes about shape.

This package is split so the measured part and the seen part stay separate:

- `capture`    — camera I/O and the delivered frame rate
- `background` — the empty-scene model and foreground segmentation
- `silhouette` — largest-blob extraction

The interactive entry point is `totbb.live`; the headless measurement entry
point is `totbb.probe`. Importing the package performs no I/O and opens no
device.
"""

__all__ = ["background", "capture", "silhouette"]
