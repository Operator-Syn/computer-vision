# CSC173 Deep Computer Vision Project Proposal
**Student:** John-Ronan Beira, 2023-0638  
**Date:** 2026-12-05  
**Semester:** AY 2026-2027 Semester 1

## 1. Project Title

Think Outside the Bounding Box: Hand-Crafted Shape Descriptors versus a
Fine-Tuned Convolutional Classifier for Webcam Silhouette Pose Recognition

## 2. Problem Statement

Pose recognition from a single camera is usually built on a keypoint model such
as MediaPipe. The model is accurate, but on a laptop without a dedicated GPU its
per-frame cost is high enough to limit what can be built around it. A cheaper
approach uses the fact that the camera is stationary: subtract the empty room
from the frame, and the largest remaining region is the person's outline. This
project measures how much a fine-tuned convolutional classifier improves on
hand-crafted shape descriptors when both are applied to that outline, and where
each approach fails.

The conditions are those of the target hardware rather than a research
laboratory: a USB 2.0 webcam delivering 15 frames per second at 1280 by 720, an
ordinary lit room, no depth sensor, and no wearable. On top of the classifier
sits an interactive toy in which the extracted silhouette becomes a creature that
reacts to the player's pose, so recognition has to finish inside the 66 ms
interval between frames. The local relevance is that pose-driven interfaces are
usually demonstrated on equipment a student in a public computer laboratory does
not own.

## 3. Objectives

- Develop and train a deep computer vision model that classifies four body poses
  from binary silhouettes, and report its accuracy, macro-F1 and confusion matrix.
- Implement a complete training pipeline: dataset capture, preprocessing,
  augmentation, a session-disjoint train, validation and test split, training,
  validation and evaluation.
- Implement four hand-crafted silhouette descriptors and evaluate them on the
  same held-out frames, so both approaches are judged by the same protocol.
- Report where the learned classifier outperforms the descriptors, where it does
  not, and the false-accept rate for each pose class.
- Measure the cost of adapting the trained model to a new sitting, by fine-tuning
  on N frames from a held-back pool and reporting accuracy against N.
- Measure whether synthetic silhouettes rendered from a parametric body model
  substitute for a second participant, by training on real only, synthetic only
  and both, and comparing the three on the same real held-out frames.
- Integrate the better approach into the toy and confirm that the whole pipeline
  fits inside the measured 66 ms frame interval.

## 4. Dataset Plan

**Source.** A custom dataset captured with the project's own pipeline, in two
stages. Recording writes a short video clip per pose per distance, together with
the empty-scene reference it was calibrated against; nothing is segmented at that
point, so a take that goes wrong costs a reshoot of seconds. Extraction then reads
those clips offline, subtracts the reference, keeps the largest region and writes
a 128 by 128 binary mask per accepted frame. Because extraction never touches the
camera, its threshold, minimum blob size and frame selection can be changed and
re-run at no capture cost. Public silhouette corpora
such as CASIA-B were considered and rejected as the primary source: access is
restricted, the sequences are recorded for gait rather than posed body shapes,
and the camera and viewpoint do not match the deployment setting. A public corpus
may serve as optional pretraining data but never as the evaluation set.

**Classes.** Four poses that differ in gross outline: `idle`, `arms_out`
(T-pose), `arms_up`, and `crouch`. The set is deliberately coarse, because a
silhouette cannot distinguish a fist from an open hand or a wave from a point. A
fifth class, `legs_apart`, was dropped: ankle separation is the subtlest signal in
outline at three metres, and a class that is expected to fail would make every
other measurement harder to interpret.

**Size.** Four classes, one participant, two sittings on different days or in
different rooms, and a seven-second take per pose. At the camera's delivered 15
frames per second a take holds roughly 105 frames; extraction keeps 100 of them,
which gives about 800 masks across the two sittings and is the figure the split
below assumes. Stored as 128 by 128 PNG files the set occupies roughly 1 to 2 MB,
and capture takes about one minute of standing per sitting.

**Split.** Session-disjoint. The first sitting supplies training and validation,
divided 80 to 20; the second is held out entirely for testing. With a single
participant this is the only axis that tests something the preprocessing does not
already remove: a second sitting varies posture, lighting and framing, while
scale normalisation has already removed apparent size, so a held-out distance
would have measured the camera rather than the classifier. That is still a weaker
claim than a participant-disjoint split, and it is reported as one. No claim is
made about a user the model has never seen.

**Acquisition.** Masks, labels and metadata are written to `captures/`, which is
excluded from version control, together with a manifest. The loader rebuilds the
split from the manifest, so every run sees the same partition.

## 5. Technical Approach

```
USB webcam (1280x720, 15 fps)
      |
      v
empty-scene model -> foreground mask -> largest region -> silhouette
      |
      v
normalise: crop to bbox, pad to square, resize 128x128 binary
      |
      +--> Arm A: four hand-crafted descriptors
      |      raw IoU, normalised IoU, Hu moments, turning-angle signature
      |
      +--> Arm B: CNN classifier -> softmax over 4 classes
      |
      v
decision -> toy state
```

**Model.** MobileNetV3-Small, pretrained on ImageNet and fine-tuned, is the
primary classifier, with ResNet18 as an ablation for capacity against cost. The
output is a four-way softmax. The input is a single 128 by 128 binary mask,
replicated to three channels for the pretrained stem.

**Augmentation.** Horizontal flip, rotation within 8 degrees, zoom within 8 percent,
translation within 4 percent, and an occasional one-pixel dilation or erosion. Every
warp resamples the mask with nearest-neighbour and re-binarises at the same midpoint
the normaliser uses, because a bilinear rotation turns a hard outline into a grey
ramp and the artefact then travels into both arms of the comparison. Rotation is kept
small on purpose: these poses are partly defined by orientation, and the 36 degrees a
natural-photo pipeline can afford would turn `arms_out` toward `idle`. Blur is
excluded: a mask edge carries no texture, and blur followed by re-binarisation either
does nothing or thickens the outline. Brightness and colour are excluded for the same
reason the segmentation ignores them.

Augmentation does not make a run non-reproducible. Two runs of this pipeline with
the same seed produced identical epoch histories, identical confusion matrices and
identical loss, with augmentation enabled throughout.

**Training.** Two stages, cross-entropy loss, no early stopping. Stage 1 trains
only a new head with the backbone frozen, at 1e-3 for 5 epochs. Stage 2 restores
the best stage-1 weights, unfreezes the last four feature blocks, and continues at
7e-5 for 10 epochs. Checkpoint selection is by validation accuracy within and
across stages, and the held-out sitting is scored once afterwards.

The two-stage order and the shallow unfreeze are not arbitrary. Both come from a
worked example on a comparable set (3,670 images, 5 classes) where the frozen
warmup alone reached 0.882 validation in 20 seconds, unfreezing the last 30 of
156 layers added the remaining ~1.8 points, and unfreezing 154 layers scored
*worse* while taking 2.5 times as long. Optimiser choice moved nothing outside the
noise there (adam 0.898–0.900, rmsprop 0.891, sgd 0.889), and early stopping fired
during the slow epochs of a short budget and cost accuracy in every trial where it
fired. A fixed epoch count with best-checkpoint retention is the regularisation.

**What the numbers can bear.** With 200 held-out frames, one frame is worth 0.5
accuracy points and two runs must differ by about 9.8 points before the difference
means anything; on 551 frames the same gap is 5.9 points. The report quotes the
trivial baseline (always the largest class, 0.25 here), gives accuracy and
macro-F1 together because a total class collapse scores 0.25 and 0.10 on them
respectively, and states how many independent recordings the frames came from:
200 test frames drawn from four takes are four drawings, not 200 independent
samples.

**Classical arm.** Four descriptors implemented from scratch and evaluated on
the identical test frames: raw pixel IoU with no normalisation, centroid-aligned
and scale-normalised IoU, Hu-moment distance through `cv2.matchShapes`, and a
turning-angle signature compared with dynamic time warping.

**Adaptation cost.** The held-out sitting is split into a 200-frame adaptation pool
and a 200-frame test half. The classifier is fine-tuned on N frames drawn from the
pool, for N in 0, 5, 10, 25, 50 and 100, and accuracy is measured on the untouched
test half after each. This turns the single-participant limitation into a number
rather than a caveat: how many labelled frames from a new sitting does it cost
before the model recovers. The test half is used once, at the end; every setting is
chosen on the validation split of the first sitting.

**Synthetic body variety.** Silhouettes are rendered from a parametric body model
(Anny, Apache 2.0 code over CC0 assets) across sampled phenotypes, so the training
set contains many builds rather than one. The classifier is then trained three
ways, on real frames only, synthetic only, and the two combined, and all three are
scored on the same real held-out frames. Synthetic frames are never used for
testing, so the reported accuracy stays a measurement on the deployment camera.
This replaces an earlier plan of warping the participant's own masks, which
simulated body variety instead of supplying it.

**Framework and hardware.** PyTorch and torchvision for training, OpenCV for
capture and segmentation, Python 3.12.16 pinned in `.python-version`, and
dependencies pinned in `uv.lock`. Training
runs on an NVIDIA RTX 4050 Laptop with 6 GB of memory. Inference runs on the CPU,
because the deployment target has no usable GPU. Of the 66 ms frame interval,
segmentation currently accounts for 2.6 ms at the median and 8.4 ms at worst.

## 6. Expected Challenges & Mitigations

**A single participant.** One person's silhouette can be memorised rather than
classified, and holding out a second sitting does not test a held-out body. The
split is session-disjoint and the adaptation-cost experiment reports what a new
sitting costs in labelled frames rather than leaving it unmeasured. No claim is
made about an unseen user, and the report says so.

**Identity leakage through body shape.** With one participant the silhouette
carries that person's proportions, so the classifier may recognise them rather
than the pose, and a held-out distance cannot reveal it. Both approaches receive
scale-normalised input, which removes apparent size as a shortcut, and the report
states plainly that generalisation to an unseen user is untested.

**Segmentation drift.** Auto-exposure brightens the whole frame when a person
enters, which makes the background appear to have changed. Exposure is locked
during capture, and the reference is a per-pixel median of 25 empty-scene frames,
so a frame containing a passer-by during calibration is discarded rather than
averaged in.

**The frame budget.** The camera delivers 15 frames per second, so every stage
shares one 66 ms interval. Each stage is timed in wall-clock terms across whole
frames instead of by summing per-stage timings, and the requirement is stated as
a measured number.

**Confusable classes.** Standing and crouching look alike in outline once the
player stands far from the camera. Class weighting and the confusion matrix will
show whether the two should remain separate or be merged, and the report records
which was chosen and why.

**Limited capture conditions.** A single room and a single lighting setup per
session bound how far the result generalises. Two distances per participant widen
the coverage of apparent size, and the remaining limitation is stated in the
results.

## 7. Timeline

| Week | Deliverable |
| --- | --- |
| 1 | Camera, empty-scene model, silhouette extraction, preview and headless probe (complete) |
| 2 | Dataset capture tool, the 800-mask dataset, loader and deterministic split |
| 3 | Training pipeline, MobileNetV3-Small and ResNet18 runs, four descriptors evaluated on the same test frames, adaptation sweep and shape-perturbation ablation |
| 4 | Comparison analysis, toy integration, report and recorded demo |

## 8. Repository

Code: `https://github.com/Operator-Syn/computer-vision`. The Python package is
`totbb` under `src/`, installed with `uv sync`.
