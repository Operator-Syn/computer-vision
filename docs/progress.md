# CSC173 Deep Computer Vision Project Progress Report
**Student:** John-Ronan Beira, 2023-0638  
**Date:** 2026-12-05  
**Repository:** https://github.com/Operator-Syn/computer-vision

## Current status

| Milestone | Status | Notes |
|-----------|--------|-------|
| Pipeline (capture, segmentation, normalisation) | Complete | 30 passing tests |
| Dataset capture tool | Complete | Guided recorder writes masks and a manifest |
| Dataset Preparation | In progress | 0 of 800 masks recorded |
| Initial Training | Not started | Blocked on the dataset |
| Baseline Evaluation | Not started | Depends on the same frames |
| Model Fine-tuning | Not started | After the first complete run |
| Toy integration | Not started | Week 4 |

## 1. Dataset progress

- **Total images:** 0 of 800 planned (4 classes × 1 participant × 2 distances × 100 frames).
- **Train/Val/Test split:** 320 / 80 / 200, with a further 200 frames held back as an adaptation pool. The 3.0 m frames split 80 to 20 into training and validation. The 4.5 m frames split evenly into the adaptation pool and the test half. The split is by distance, not by person, because only one participant is available.
- **Classes implemented:** `idle`, `arms_out`, `arms_up`, `crouch`. A fifth class, `legs_apart`, was dropped before recording because ankle separation is the weakest signal in a silhouette at three metres.
- **Preprocessing applied:** crop to the silhouette bounding box, pad the shorter side to a square, resize to 128×128, re-binarise. Padding rather than stretching preserves the aspect ratio, which matters because a stretched silhouette makes a crouch resemble a stand.

**Sample data preview:** none yet. No capture session has been run, so there are no masks to show. The recorder is `python -m totbb.record --participant p1` and writes `captures/<participant>/d<distance>/<pose>/<index>.png` with a per-frame manifest.

## 2. Training progress

**Training curves:** none yet. The first run has not happened, so there is no loss or accuracy curve to plot. Publishing a curve before the first epoch would be a fabrication, and the working notes record no numbers from a model that has not been trained.

**Current metrics:**

| Metric | Train | Val |
|--------|-------|-----|
| Loss | not yet measured | not yet measured |
| Accuracy | not yet measured | not yet measured |
| Macro-F1 | not yet measured | not yet measured |

The reported metrics for this task are accuracy, macro-F1 and per-class recall, with a confusion matrix. Mean average precision does not apply: the model performs single-label classification on one silhouette, not object detection. When the first run completes, the curves will be written to `docs/images/` and linked here.

## 3. Pipeline and environment measurements

Measured on the development machine, 2026-12-05:

| Measurement | Value |
| --- | --- |
| Delivered frame rate | 15.07 fps in every camera mode except 1280×720 YUYV, which gives 9.99 |
| Frame interval | 66 ms |
| Segmentation and extraction | 2.6 ms median, 8.4 ms worst |
| Share of the frame budget used | 3.9% |

Full pipeline, measured end to end: 15.4 frames per second delivered. The camera, not the code, sets the ceiling.

## 4. Challenges encountered and solutions

| Issue | Status | Resolution |
|-------|--------|------------|
| Camera advertises 30 fps at 640×480 and 1280×720 but delivers 15.07 at both | Resolved | Measured all four modes with `v4l2-ctl`; chose 1280×720 MJPEG, which costs no frame rate and gives four times the pixels |
| OpenCV ships no wheels for the system Python 3.14 | Resolved | Pinned CPython 3.12.16 in `.python-version`; dependencies locked in `uv.lock` |
| No public dataset labels the four target poses | Resolved | Surveyed silhouette, action and gait corpora; every one labels by gait, action or subject, so recording a custom set was the only route that kept the labels |
| `legs_apart` expected to be unreliable at 3 m | Resolved by removal | Dropped the class before capture rather than reporting a predictable failure later |
| Auto-exposure shifts when a person enters frame and breaks segmentation | Mitigated | Reference is a per-pixel median of 25 empty-scene frames, frozen afterwards, with an explicit recalibrate key |
| Dataset is small once recorded | Open | 800 masks across 4 classes, one participant. Distance-disjoint test split, ImageNet initialisation and mask-preserving augmentation are the mitigations; generalisation to an unseen person is untested and is stated as a limitation rather than claimed |

## 5. Next steps

- [ ] Record 800 masks at 3.0 m and 4.5 m, following `docs/pose-guide.md` (about one minute of camera time)
- [ ] Verify the silhouette is clean and uncropped at 4.5 m before accepting each burst
- [ ] Build the loader and the deterministic split from the manifest
- [ ] Train MobileNetV3-Small, with ResNet18 as a capacity ablation
- [ ] Run the adaptation sweep (N = 0, 5, 10, 25, 50, 100) and plot accuracy against N
- [ ] Run the shape-perturbation ablation, training with and without body-proportion warping and comparing both on the test half
- [ ] Evaluate the four hand-crafted descriptors on the identical test frames
- [ ] Write the training curves and the confusion matrix to `docs/images/` and link them above
- [ ] Integrate the better arm into the toy
- [ ] Record the 5-minute demo video
