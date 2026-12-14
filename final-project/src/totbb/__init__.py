"""Think Outside the Bounding Box: pose recognition from silhouettes, comparing
hand-crafted shape descriptors with a fine-tuned CNN. A webcam silhouette toy was
planned on top of it and is not built; only the camera pipeline and its viewer exist.

The name is the method. A silhouette has to be compared by pose, not by position
or size, so the bounding box is precisely what the descriptors must reason
outside of: crop to the box and compare pixels, and a short player can never
match a tall one; normalise outside it and the comparison becomes about shape.

This package is split so the measured part and the seen part stay separate:

- `totbb.camera.capture`    — camera I/O and the delivered frame rate
- `totbb.camera.background` — the empty-scene model and foreground segmentation
- `totbb.camera.silhouette` — largest-blob extraction

The interactive entry point is `totbb.camera.live`; the headless measurement
entry point is `totbb.camera.probe`. Importing the package performs no I/O and
opens no device.
"""
