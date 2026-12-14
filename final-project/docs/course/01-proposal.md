# CSC173 Deep Computer Vision Project Proposal
**Student:** John-Ronan Beira, 2023-0638  
**Date:** 2026-12-05  
**Semester:** AY 2026-2027 Semester 1

## 1. Project Title

Think Outside the Bounding Box: Hand-Crafted Shape Descriptors versus a
Fine-Tuned Convolutional Classifier for Silhouette Posture Recognition

## 2. Problem Statement

Posture recognition from a single camera is usually built on a keypoint model such
as MediaPipe. The model is accurate, but on a laptop without a dedicated GPU its
per-frame cost is high enough to limit what can be built around it. A cheaper
approach uses the outline of the person. This project measures how much a
fine-tuned convolutional classifier improves on hand-crafted shape descriptors
when both are applied to a binary silhouette, and where each approach fails.

The four postures are standing, sitting, bending and lying. The silhouettes come
from a public dataset, so the experiment does not depend on any camera. The
repository also holds a webcam pipeline built for an earlier plan to record my
own data. That plan was abandoned, and the pipeline is a reference only. The
project does not report webcam deployment accuracy.

The local relevance is that posture-driven interfaces are usually demonstrated on
equipment a student in a public computer laboratory does not own. A classifier on
a 128 by 128 mask is cheap enough to run on the CPU.

## 3. Objectives

- Develop and train a deep computer vision model that classifies four postures
  from binary silhouettes, and report its accuracy, macro-F1 and confusion matrix.
- Implement a complete training pipeline: ingestion, preprocessing, augmentation,
  a group-disjoint train, validation and test split, training, validation and
  evaluation.
- Implement four hand-crafted silhouette descriptors and evaluate them on the
  same held-out frames, so both approaches are judged by the same protocol.
- Report where the learned classifier outperforms the descriptors, where it does
  not, and the false-accept rate for each posture class.
- Measure the cost of adapting the trained model to new groups, by fine-tuning on
  N frames from the held-out adaptation pool and reporting accuracy on the test
  half against N. The values of N are not yet fixed.

## 4. Dataset Plan

**Source.** "Silhouettes for Human Posture Recognition", IEEE DataPort, DOI
10.21227/9c9b-3j44, licensed CC BY 4.0. It is also mirrored on Kaggle as
`mexwell/silhouettes-for-human-posture-recognition`. I first planned to
record my own webcam data with one participant. I cannot film myself,
so the public dataset replaced that plan.

**Classes.** Standing, sitting, bending and lying. The dataset holds 4,800 JPEGs at
512 by 512, with 1,200 frames per class. The figure is dark on a white background.

**Ingestion.** `src/totbb/data/public.py` thresholds the figure as dark, crops it to its
bounding box, and pads it to a square. It never stretches the figure, because
aspect ratio is part of the class signal. The square is resized to 128 by 128 and
binarised again, keeping a pixel when at least half of it was figure.

**Grouping.** Frames are grouped by near-duplicate similarity at IoU 0.85, using a
32 by 32 signature. The 4,800 frames fall into 3,455 groups: standing 749,
sitting 884, bending 754 and lying 1,068. At IoU 0.80 most sampled frames are
still in their own group, so the dataset is varied and not one silhouette repeated.
Frames per group average between 1.3 and 1.5.

**Split.** Group-disjoint, in `split_groups` in `src/totbb/data/dataset.py`. 20% of the
groups are held out. The held-out set is split into an adaptation pool and a test
half. Validation is 20% of the remaining groups, chosen by the same stride so each
class stays in proportion.

| Set | Frames | Share of dataset | Groups |
| --- | --- | --- | --- |
| Train | 3,059 | 64% | 2,211 |
| Validation | 767 | 16% | 553 |
| Adaptation pool | 527 | 11% | 346 |
| Test | 447 | 9% | 345 |

The split is **64 / 16 / 11 / 9**. Inside the training portion it is 80 / 20 (train
against validation); the held-out portion is 20% of the dataset, split about evenly
into the adaptation pool and the test half.

The held-out axis is the near-duplicate group, not a person. The dataset carries no
subject or session metadata. This is a weaker claim than a person-disjoint split,
and it is reported as one. No claim is made about a body the model has never seen.

**Acquisition.** The dataset is downloaded from IEEE DataPort or the Kaggle mirror
and ingested by `public.py`, which writes the masks and a manifest. The loader
rebuilds the split from the manifest, so every run sees the same partition.

## 5. Technical Approach

```
public dataset (512x512 JPEG, dark figure on white)
      |
      v
threshold -> crop to bbox -> pad to square -> resize 128x128 binary
      |
      v
group near-duplicates (IoU 0.85) -> group-disjoint split
      |
      +--> Arm A: four hand-crafted descriptors
      |      raw IoU, normalised IoU, Hu moments, turning-angle signature
      |
      +--> Arm B: CNN classifier -> softmax over 4 classes
      |
      v
same held-out frames -> comparison
```

**Model.** MobileNetV3-Small, pretrained on ImageNet and fine-tuned, is the
classifier. The output is a four-way softmax. The input is a single 128 by 128 binary mask,
replicated to three channels for the pretrained stem.

ResNet18, fine-tuned the same way under the same split and budget, is the capacity
ablation: on 3,059 training frames the interesting question is whether the larger
backbone buys anything, since the early blocks are generic and opening more of the network
is expected to stop paying well before it is fully open. It is planned support, not yet
implemented in `src/`.

**Augmentation.** Horizontal flip, rotation within 8 degrees, zoom within 8 percent,
translation within 4 percent, and an occasional one-pixel dilation or erosion. Every
warp resamples the mask with nearest-neighbour and re-binarises at the same midpoint
the normaliser uses, because a bilinear rotation turns a hard outline into a grey
ramp and the artefact then travels into both arms of the comparison. Rotation is kept
small on purpose, because these postures are partly defined by orientation. Blur is
excluded: a mask edge carries no texture, and blur followed by re-binarisation either
does nothing or thickens the outline. Brightness and colour are excluded because the
input is binary.

Augmentation is seeded, and the runs are not forced to repeat exactly. With the GPU
kernels left free, three runs of one recipe and one seed scored 0.9060, 0.9239 and 0.9239, so a
recipe is reported as the mean over repeats with its spread. Deterministic kernels are an opt-in
switch used only to compare two code paths bit for bit.

**Training.** Two stages, cross-entropy loss, no early stopping. Stage 1 trains
only a new head with the backbone frozen, using Adam at 1e-3 for 5 epochs. Stage 2
restores the best stage-1 weights, unfreezes the last 4 of the 13 MobileNetV3-Small
feature blocks, and continues with Adam at 7e-5 for 10 epochs. Checkpoint selection
is by validation accuracy within and across stages, and the test set is scored
once at the end.

The two-stage order and the shallow unfreeze follow from the size of the data. The
new head starts from random weights, so it trains alone first, which keeps its large
early gradients away from pretrained features that are already good. The top blocks
are then opened at a much smaller learning rate. Only the last 4 of 13 are opened
because the early blocks are generic and, with 3,059 training frames, every extra
trainable block adds more room to memorise than information. Early stopping is left out
because the epoch budget is small and fixed, and a patience rule can fire on an ordinary
dip in the noisy early epochs and cut the only training that will happen. A fixed epoch
count with best-checkpoint retention is the regularisation. The unfreeze depth is a
judgement and has not been swept.

**What the numbers can bear.** The test set has 447 frames. Two runs must differ by
6.6 accuracy points before the difference means anything, and at the 0.273 baseline the 95% interval on 447 test frames is 0.234 to 0.316. The report quotes the trivial
baseline, which is 0.273 for always predicting the largest class. It gives accuracy
and macro-F1 together, because a total class collapse can look better on accuracy
than on macro-F1. It also states that the 447 test frames come from 345 groups,
not 447 independent samples.

**Classical arm.** Four descriptors implemented from scratch and evaluated on
the identical test frames: raw pixel IoU with no normalisation, centroid-aligned
and scale-normalised IoU, Hu-moment distance through `cv2.matchShapes`, and a
turning-angle signature compared with dynamic time warping.

**Adaptation cost.** The held-out groups are split into an adaptation pool of 527
frames and a test half of 447 frames. The classifier is fine-tuned on N frames
drawn from the pool, and accuracy is measured on the untouched test half after
each. This reports how many labelled frames from new groups it costs before the
model recovers. The values of N are not yet fixed. The test half is used once, at
the end, and every setting is chosen on the validation split.

**Framework and hardware.** PyTorch and torchvision for training, OpenCV for
ingestion, Python 3.12.16 pinned in `.python-version`, and dependencies pinned in
`uv.lock`. Inference runs on the CPU. The live camera pipeline is not part of the
experiment.

## 6. Expected Challenges & Mitigations

**No subject or session metadata.** The dataset does not say who is in each image
or when it was taken. The held-out axis is therefore a near-duplicate group, not a
person. Holding out groups stops a frame's twin from reaching the test set, but it
does not test an unseen body, and the same person may appear on both sides of the
split. Generalisation to an unseen body is untested and is not claimed.

**Near-duplicate leakage.** Frames of one pose are often close copies. A random
split would let a training frame sit next to its twin in the test set and
measure memorisation. The split is by group at IoU 0.85. The grouping is measured
and not assumed: at IoU 0.80 most sampled frames are still in their own group.

**Confusable classes.** Sitting and bending can look alike in outline. The
confusion matrix will show whether they are confused, and the report records what
it finds.

**No webcam claim.** The classifier is trained and tested on the public dataset
only. The live camera pipeline still works, but nothing in the report may claim
accuracy on a webcam.

## 7. Timeline

| Week | Deliverable |
| --- | --- |
| 1 | Camera, empty-scene model, silhouette extraction, preview and headless probe (complete) |
| 2 | Public dataset ingested, grouped and split; training pipeline and its tests (complete) |
| 3 | Training runs, four descriptors evaluated on the same test frames, adaptation sweep |
| 4 | Comparison analysis, report and recorded demo |

## 8. Repository

Code: `https://github.com/Operator-Syn/computer-vision`. The Python package is
`totbb` under `src/`, installed with `uv sync`.

## 9. Ethical Considerations

The dataset is licensed CC BY 4.0, so it may be used and redistributed with
attribution. The report cites the IEEE DataPort record, DOI 10.21227/9c9b-3j44,
as the source. Provenance is thin. The IEEE record is the citable source. The
Kaggle copy credits a stock photo in its acknowledgement, and the original
photographs and their subjects are not documented. The project cannot confirm who
appears in the images or what consent was given. The images are binary
silhouettes, so no face or identifying detail is visible. The dataset is used only
for posture classification. No data from any person was recorded for this project.
