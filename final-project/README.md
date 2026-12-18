# Think Outside the Bounding Box

**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** John-Ronan Beira, 2023-0638  
**Semester:** AY 2026-2027 Semester 1

A study of four body postures recognised from binary silhouettes: standing,
sitting, bending and lying. Four hand-crafted shape descriptors are compared
against a fine-tuned CNN on the same held-out frames.

CSC173 Deep Computer Vision, MSU-IIT. The proposal is in
[`proposal.md`](proposal.md).

## Abstract

This project studies four body postures — standing, sitting, bending and lying — recognised from binary silhouettes. It asks whether a fine-tuned convolutional network beats four hand-crafted shape descriptors when both are scored on the same held-out frames. The data is the public "Silhouettes for Human Posture Recognition" dataset: 4,800 frames of 512 by 512 pixels, 1,200 per class, licensed CC BY 4.0. Each frame is thresholded, cropped to its bounding box, padded to a square and resized to a 128 by 128 binary mask. Near-duplicates are grouped at IoU 0.85, and the 3,455 groups are split 64/16/11/9 into train, validation, adaptation pool and test so that twins stay on one side. The learned arm is a two-stage fine-tuned MobileNetV3-Small; the other arm is one-nearest-neighbour classification with four hand-made descriptors. On five group folds the final network recipe scores 0.9364 mean accuracy against 0.9180 for the inherited recipe, while the descriptors score 0.8880 (raw pixel IoU), 0.8891 (aligned IoU), 0.7119 (turning-angle DTW) and 0.5249 (Hu moments). The single-split test accuracy is 0.9329 with macro-F1 0.9322 on 447 frames. Fine-tuning on small numbers of held-out frames did not establish a gain. No accuracy on a webcam or on unseen people is claimed.

## Table of Contents

- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)
- [GitHub Pages](#github-pages)

## Introduction

### Problem Statement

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

This folder, `final-project/`, is the whole project, and every command in the documents runs from it. Where a
document says "the repository root", it means this folder.

The data comes from a public dataset, not my own recordings. The project first planned
to film one participant, then dropped that plan. The live camera pipeline is
still in the repository and still works, but it is not the data source for the
experiment, and this project makes no claim about accuracy on a webcam.

Comparing two silhouettes only works if position and size are removed first.
Crop each one to its bounding box, compare pixels, and a short player can never
match a tall one. Normalise outside the box instead, and what is left is pose.
The title describes the method.

### Objectives

- Develop and train a deep computer vision model that classifies four postures
  from binary silhouettes, and report its accuracy, macro-F1 and confusion matrix.
- Implement a complete training pipeline: ingestion, preprocessing, augmentation,
  a group-disjoint train, validation and test split, training, validation and
  evaluation.
- Implement four hand-crafted silhouette descriptors and evaluate them on the
  same held-out frames, so both approaches are judged by the same protocol.
- Report where the learned classifier outperforms the descriptors and where it
  does not.
- Measure the cost of adapting the trained model to new groups, by fine-tuning on
  N frames from the held-out adaptation pool and reporting accuracy on the test
  half against N.

## Related Work

- Howard et al. introduced MobileNetV3 as an efficient neural-network architecture;
  this project uses its Small variant for posture classification [1].
- Hu's moment invariants describe shape using seven moments that are invariant to
  translation, rotation and scale; they are one of the four hand-crafted
  descriptors compared here [2].
- Kumar and Raj published the "Silhouettes for Human Posture Recognition" dataset
  used in this study [3].
- The hand-crafted arm compares silhouettes using pixel overlap and shape
  descriptors, including Hu's moment invariants. The work applies these
  established approaches to a four-posture silhouette dataset and compares them
  under a shared grouped evaluation. This is context for the implementation, not
  a systematic review of all posture-recognition research.

## Methodology

### Dataset

The dataset is "Silhouettes for Human Posture Recognition" on IEEE DataPort, DOI
10.21227/9c9b-3j44, licensed CC BY 4.0 [3]. It is also mirrored on Kaggle as
`mexwell/silhouettes-for-human-posture-recognition`. It holds 4,800 JPEGs at
512 by 512, with 1,200 each of standing, sitting, bending and lying.

Many frames are near-duplicates of each other, so a random split would let a
frame's twin land in the test set. `src/totbb/data/public.py` groups frames by
similarity at IoU 0.85 on a 32 by 32 signature. The 4,800 frames fall into 3,455
groups. The split in `src/totbb/data/dataset.py` keeps whole groups on one side.

```mermaid
flowchart LR
    all["3,455 groups"] --> ho["20% held out"]
    all --> rest["remaining groups"]
    rest --> tr["training"]
    rest --> va["validation, 20% of remaining"]
    ho --> pool["half<br/>adaptation pool"]
    ho --> te["half<br/>test only"]
    tr --> m["Fine-tuned classifier"]
    va --> m
    pool -->|N frames| m
    m --> e["Reported accuracy"]
    te --> e
```

The held-out axis is the near-duplicate group. The dataset has no subject or
session metadata, so it is not a person. Generalisation to an unseen body is
untested and is not claimed.

| Set | Frames | Share of dataset | Groups |
| --- | --- | --- | --- |
| Train | 3,059 | 64% | 2,211 |
| Validation | 767 | 16% | 553 |
| Adaptation pool | 527 | 11% | 346 |
| Test | 447 | 9% | 345 |

The split is **64 / 16 / 11 / 9**. Inside the training portion it is 80 / 20 (train
against validation); the held-out portion is 20% of the dataset, split about evenly
into the adaptation pool and the test half.

Always predicting the largest class scores 0.273 on the test set. With 447 test
frames, two runs must differ by at least 6.6 accuracy points to be told apart.
At the 0.273 baseline, the 95% interval on 447 test frames is 0.234 to 0.316.

### Architecture

```mermaid
flowchart TD
    raw["Public dataset<br/>512x512 JPEG, dark figure on white"]
    thr["Threshold the figure"]
    crop["Crop to bounding box"]
    pad["Pad to a square"]
    inp["128x128 binary mask"]
    grp["Group near-duplicates<br/>IoU 0.85"]
    split["Group-disjoint split"]
    armA["Arm A<br/>four hand-crafted descriptors"]
    armB["Arm B<br/>MobileNetV3-Small, fine-tuned"]
    res["Same held-out frames"]

    raw --> thr --> crop --> pad --> inp
    inp --> grp --> split
    split --> armA & armB
    armA & armB --> res
```

Each image is thresholded so the dark figure becomes the mask, cropped to its
bounding box, and padded to a square. It is never stretched, because aspect
ratio is part of the class signal. The square is resized to 128 by 128 and
binarised again. Both arms see the same mask, so the comparison is fair.

The learned arm is MobileNetV3-Small [1], pretrained on ImageNet, with a fresh
linear head for the four poses. The hand-crafted arm applies four descriptors —
raw pixel IoU, centroid-aligned scale-normalised IoU, Hu-moment distance [2],
and a turning-angle signature compared by dynamic time warping — each as a
one-nearest-neighbour classifier over the training masks: a held-out frame takes
the pose of the training frame with the smallest descriptor distance.

| Parameter | Value |
| --- | --- |
| Backbone | MobileNetV3-Small, ImageNet weights |
| Head | fresh linear layer, four outputs |
| Input | 128 by 128 binary mask, upsampled to 224 by 224 with nearest-neighbour sampling, then ImageNet normalisation |
| Stage 1 | new head only, backbone frozen; Adam, learning rate 1e-3; 5 epochs |
| Stage 2 | head and last 8 of 13 feature blocks; Adam, learning rate 1e-4; 20 epochs |
| Batch size | 32 |
| Augmentation | on: rotation ±8°, zoom 0.08, shift 0.04 |
| Early stopping | off; checkpoint chosen by validation accuracy |

### Training Code Snippet

Excerpt from `build_model` in `src/totbb/training/train.py`:

```python
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    head = model.classifier[-1]
    if not isinstance(head, nn.Linear):
        raise TypeError(f"expected a linear head, got {type(head).__name__}")
    model.classifier[-1] = nn.Linear(head.in_features, num_classes)

    for parameter in model.parameters():
        parameter.requires_grad = False

    # The head is always trained: without it the model has nothing to learn first.
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    blocks = list(model.features.children())
    for block in blocks[len(blocks) - unfreeze_blocks :]:
        for parameter in block.parameters():
            parameter.requires_grad = True
```

### The live camera pipeline

The repository also holds a webcam pipeline: an empty-scene model, foreground
segmentation, the largest region, and the same normaliser. Its viewer,
`python -m totbb.camera.live`, shows the camera frame beside the extracted silhouette.
I also planned a toy that turns the silhouette into a creature reacting to the
player's pose; I have not built it, and no toy code is in this repository. The
pipeline was built for the self-recording plan. It is kept as a reference and is
not the data source.

```mermaid
stateDiagram-v2
    [*] --> Calibrating
    Calibrating --> Idle: 25 empty frames learnt
    Idle --> Tracking: player enters frame
    Tracking --> Idle: player leaves frame
    Tracking --> Tracking: pose classified
    Tracking --> Calibrating: c pressed
    Idle --> Calibrating: c pressed
```

Press `c` with nobody in frame to relearn the room. The viewer locks the camera
exposure by default and restores automatic exposure when it exits, so a person
stepping into frame does not shift the brightness the reference was built at;
`--auto-exposure` turns that off. I calibrate the empty room at every launch
because the reference is built from 25 empty-scene frames at the start and kept
in memory only, so each launch starts without one. Press `c` again after the
camera or the light moves.

With `--model runs/single-split/final` the viewer also labels the person it sees.
That label is a demo, not a result. The model was trained on public-dataset
silhouettes; a webcam mask is noisier and is shot from another angle, and I have
not measured the model's accuracy on a webcam. Every frame that can show a label
also carries the caption `demo, not a measured result`. If the silhouette touches
a frame edge the viewer withholds the label and draws `step back, body cut off`,
and below the confidence cutoff it draws `unsure` instead. The Running section
has the options.

### The development camera

The camera is a USB 2.0 UVC device at `/dev/video0`. It reports 30 frames per
second at every size and delivers 15.07 in all but one mode. These figures
describe the live preview only.

| Mode | Delivered |
| --- | --- |
| 640x480 MJPEG | 15.07 fps |
| 1280x720 MJPEG | 15.07 fps |
| 640x480 YUYV | 15.08 fps |
| 1280x720 YUYV | 9.99 fps |

## Experiments & Results

### Metrics

Every number below is in [`progress.md`](progress.md), which holds the tables
and the caveats. Each figure is drawn from a saved record by `scripts/make_figures.py`.

The reported metrics are accuracy, macro-F1 and per-class recall, with a 4x4
confusion matrix indexed by true pose and predicted pose. Accuracy is the share
of scored frames whose predicted pose matches the true pose. Macro-F1 is the
unweighted mean of the per-class F1 scores, with each F1 the harmonic mean of
that class's precision and recall; averaging over classes rather than pooled
frames keeps a model that collapses onto one class from scoring well. IoU is the
overlap |A ∩ B| / |A ∪ B| between two binary masks; it is used for
near-duplicate grouping (IoU 0.85 on a 32 by 32 signature) and as the raw and
aligned silhouette-descriptor distance (one minus IoU). Mean average precision
does not apply: the model performs single-label classification on one
silhouette, not object detection.

| Arm (five group folds, seeds the search never used) | Mean accuracy |
| --- | --- |
| Network, final recipe (20 stage-2 epochs, 8 open blocks, Adam at 1e-4) | 0.9364 |
| Network, inherited recipe | 0.9180 |
| Aligned IoU descriptor | 0.8891 |
| Raw pixel IoU descriptor | 0.8880 |
| Turning-angle DTW descriptor | 0.7119 |
| Hu moments descriptor | 0.5249 |

On the single group split, the final model's 447-frame test half gives accuracy
0.9329 and macro-F1 0.9322.

![Training and validation accuracy per epoch of the final model](docs/images/training-curve.png)

Training and validation accuracy per epoch of the final single-split model, with a dashed line where the backbone is unfrozen.

![The 24 recipes ranked by mean accuracy](docs/images/recipe-ranking.png)

The 24 recipes of the crossed grid, one dot each, ranked by mean accuracy, with the inherited recipe marked.

![Pooled confusion matrix of the final network recipe](docs/images/confusion-network.png)

The pooled confusion matrix of the final network recipe on the confirmation seeds.

![Pooled confusion matrix of raw pixel IoU](docs/images/confusion-raw-iou.png)

The same matrix for the raw pixel IoU descriptor, which with aligned IoU is the strongest of the four.

![Pooled confusion matrix of the turning-angle descriptor](docs/images/confusion-turning-dtw.png)

The same matrix for the turning-angle signature with dynamic time warping.

![Accuracy against the number of adaptation frames](docs/images/adaptation-curves.png)

Mean accuracy against the number of adaptation frames N for two network recipes and the four descriptors, with a zoomed panel for the two network recipes.

On five group folds the final recipe (20 stage-2 epochs, 8 open blocks, Adam at 1e-4) scores 0.9364 on seeds
the search never used, against 0.9180 for the inherited recipe, and the four descriptors score 0.8880 (raw
pixel IoU), 0.8891 (aligned IoU), 0.7119 (turning-angle DTW) and 0.5249 (Hu moments). The network is ahead of
each descriptor on all five folds, by about 5 points over the strongest. Fine-tuning on frames from the
held-out pool lowers the network's accuracy when it adapts the usual way, and a gentle recipe stays within
0.7 points of the unadapted model, which is inside what the 447 test frames can resolve.

### Demo

```bash
uv run python -m totbb.inference.demo replay --run-dir runs/single-split/final --manifest captures/manifest.csv \
  --count 48 --fps 1 --no-window --record docs/demo/replay.mp4
```

[`docs/demo/replay.mp4`](docs/demo/replay.mp4) is that recording: 48 held-out frames at 1 frame per second,
960 by 540, 48 seconds. Each frame shows the silhouette, the true pose, the unsmoothed predicted pose with its
calibrated confidence, right or wrong, and the running accuracy. The command printed `played 48 held-out frames,
raw accuracy 43/48 (0.896)`. That is the accuracy of those 48 frames only. I re-recorded the video on 12-18 from
the calibrated model at one frame per second so the readout can be read: the accuracy is still 43/48, every confidence dropped, and frame 06 (index 5, true sitting,
predicted lying) shows 0.9549 instead of the raw 0.9952 (the video overlay reads `lying 0.955`), still above the
0.80 cutoff and still wrong. The same model scores 0.9329 on all 447
test frames, and the 48 are interleaved by pose, so they are a short sample and not an estimate. The replay
first rebuilds the held-out frames and refuses a model that was not scored on them, as
[`docs/method/09-demo.md`](docs/method/09-demo.md) describes. The model weights are not committed (`runs/` is
git-ignored). They are attached to the `v1.0.1` release as `model.pt`, with the `run.json` that goes beside it, and
`model.pt` has SHA-256 `7ab496df7ebe14e758ba60753733ca0598922d6dcd1783643d6dae0b9e7b16ba`. Put both in
`runs/single-split/final/` and `totbb.inference.predict.load_model` reads them. The replay also needs the captured frames,
which I have not published, so the video can be re-made only where those frames exist. I claim no accuracy on a
webcam.

## Discussion

On five group folds the final network recipe scores 0.9364, ahead of the inherited
recipe at 0.9180 and of each of the four descriptors on all five folds; the
strongest descriptor, aligned IoU, trails by about 4.7 points. Under the shared
masks and group-disjoint folds this supports the intended comparison on this one
public silhouette dataset. The 48-frame replay is illustrative, not a performance
estimate; the 447-frame single-split test and five-fold recipe comparisons answer
different questions and must not be merged.

Several limits qualify the result. The paired interval for the 20-epoch change
against the baseline, on seeds 1 and 2, runs from -0.82 to +2.95 points and
includes zero; the later fresh-seed comparison of the selected recipe is positive,
but its five folds share training data, which makes the interval optimistic. The
adaptation sweep used the public dataset's held-out adaptation pool, not recorded
personal or webcam frames: aggressive fine-tuning hurt at small sample sizes and
the gentle recipe's small apparent gain could not be resolved on this test set.
Near-duplicate grouping is greedy and does not provide a person-level split, and
the dataset carries no subject identities, so generalisation to unseen people is
untested. The webcam viewer demonstrates a separate camera pipeline, but its
accuracy has not been measured. The results therefore support a dataset
comparison, not a claim about unseen people, rooms or camera deployment. The next
useful evidence would be an evaluation on properly consented, independently
collected participants and camera conditions, with people — not just image
groups — held out.

## Ethical Considerations

The dataset is used under CC BY 4.0 and credited in the references [3]. Its images
are binary silhouettes with no visible faces, but that does not establish how the
underlying photographs were collected or whether their subjects consented. The
dataset record provides limited provenance, so the project cannot verify those
details. No participant or webcam footage was recorded for this work. The
evaluation split holds out near-duplicate groups, not people, so performance on
unseen people is unknown. The camera viewer is a prototype, and its accuracy on
webcam images has not been measured. It should not be treated as a validated
monitoring or decision system.

## Conclusion

On five group folds, MobileNetV3-Small fine-tuned with the final recipe reached
0.9364 mean accuracy, ahead of the inherited recipe (0.9180) and of all four
hand-crafted descriptors (best 0.8891). The single-split model scored 0.9329 with
macro-F1 0.9322 on the 447-frame test half. The repository provides the full
pipeline — ingestion, grouping and group-disjoint split, training and
cross-validation, four descriptor baselines, the adaptation sweep, the replay demo
and the live camera viewer — and the whole repository passes `ruff` and
`basedpyright`.

Future directions: evaluate the classifier on properly consented, independently
collected participants and camera conditions with people — not just image groups
— held out; resolve the open recipe question with more held-out frames or more
seeds per recipe; and measure webcam accuracy before making any claim about
live-camera deployment.

### Status and remaining work

The pipeline and training tooling are complete, and the whole repository passes `ruff` and
`basedpyright`. The public dataset is ingested and split, and the network is trained. I reran the recipe
search with the GPU kernels left free and three seeds per recipe, confirmed its leader on seeds the search
never used, scored the four hand-crafted descriptors on the same folds, and ran the adaptation sweep; the
numbers and what changed are in [`progress.md`](progress.md). The six figures
are drawn and a replay of 48 held-out frames is recorded. Still open is the recipe
question the progress report leaves open, which needs more held-out frames or more seeds per recipe. The
`results/` folder is committed: it is made from `runs/` by `scripts/export_records.py`, so the records can be
regenerated on the machine that holds `runs/`, and a second run copies nothing. The model weights are attached to the `v1.0.1` release, not committed.

## Installation

1. Clone the repository: `git clone https://github.com/Operator-Syn/computer-vision.git`
2. Change to the project folder: `cd computer-vision/final-project`
3. Install the dependencies: `uv sync --group train --group tui`
4. Download the weights: `model.pt` and the `run.json` beside it are attached to the `v1.0.1` release; put both in `runs/single-split/final/`.

This project uses `pyproject.toml` and `uv.lock` instead of `requirements.txt`.

### Requirements

Python 3.12, pinned to 3.12.16 in `.python-version`, so `uv sync` builds the same
interpreter on any machine. Not 3.13 or later, because OpenCV wheels lag behind
the interpreter. A webcam at `/dev/video0` is needed only for the live preview.

### Running

```bash
uv sync --group train --group tui
uv run pytest
```

Training and the public dataset path need the `train` group; the interactive
launcher needs the `tui` group. Name both groups together, because `uv sync`
drops groups it is not asked for. The tests run without a camera.

The dataset is ingested by `totbb.data.public`, which writes the masks and a manifest
whose `session` column carries the near-duplicate group id. Training and the
split read that manifest.

To find the command I want, `uv run python -m totbb` lists every command with
one line each, and `uv run python -m totbb <command> --help` shows one command's
options. Each command also runs directly, for example `uv run python -m totbb.camera.live`.

The interactive launcher (`tui`, from the `tui` group) puts every command in one
screen: pick a command on the left, fill in its options on the right, watch the
exact shell command build up, then press `r` to run it in the terminal. `live`
and `demo` have real forms; every other command takes free extra arguments. The
fields validate the rules the commands enforce (`settle` at least 3; `smooth`
at least 1 and `min confidence` from 0 to 1 when a model is chosen; a model or run folder holding `run.json` and
`model.pt`; a log needs a model, a path and no existing file at that path;
`count` at least 1 and `fps` above zero for `demo`; balanced quotes in extra
arguments) and disable Run until they pass. `c` copies the
command, `h` or `?` shows the command's `--help`, `d` toggles dark and light,
`/` filters the command list, and `q` quits.

```bash
uv run python -m totbb tui
```

The launcher needs Textual (MIT, compatible with this project's GPL-3.0-or-later);
without it, `python -m totbb tui` prints one line and exits 2. The interface runs
the chosen command itself, so the camera window and console output work as
before. It never reimplements a command.

The camera tools still work:

```bash
uv run python -m totbb.camera.live
uv run python -m totbb.camera.live --model runs/single-split/final
uv run python -m totbb.camera.live --model runs/single-split/final --smooth 3
uv run python -m totbb.camera.probe --frames 90
```

`live` shows the camera next to the extracted silhouette. `--model` adds a demo
label to the camera view: the accepted silhouette is normalised the same way the
training masks were, scored by the saved run, and the pose with its whole-percent
confidence is drawn on the preview. `--smooth K` averages the last K frames so
the label does not flicker; the default is 5, and 1 draws the raw label. If the
accepted silhouette reaches the frame edge, the viewer withholds the pose and
shows `step back, body cut off`; stand where head to feet fit with a hand's width
to spare, as described in [`docs/camera/01-pose-guide.md`](docs/camera/01-pose-guide.md).
Below the confidence cutoff it shows `unsure` with the percentage instead of a
pose. `--min-confidence P` changes that cutoff, from 0 to 1; the default is 0.80,
and 0 shows every label. Confidences are calibrated with one temperature fitted on
the validation frames (`T = 1.595407`, stored in `run.json`), which leaves the
predictions and accuracy unchanged (0.9329 on the 447 test frames). On the calibrated
test table the default 0.80 cutoff keeps 397 frames (88.8%), removes 20 of the 30
mistakes, and raises accuracy among kept frames to 0.9748; ten mistakes remain above
the cutoff, so a confident label can still be wrong. The temperature was fitted on
the validation half, which also chose the checkpoint, so the fit is mildly optimistic;
the test half was never used to fit, and all numbers are on held-out frames. The test
table and its caveats are in [`progress.md`](progress.md) section 3, and
`uv run python scripts/confidence_table.py --run-dir runs/single-split/final --manifest captures/manifest.csv --on validation`
prints the validation table. A run folder that cannot be loaded is reported in one
line and the camera is never opened. `--model` needs the training dependencies,
installed with `uv sync --group train`.

With `--log PATH` the viewer writes one row for every frame after calibration: the
frame number, seconds since the first row, whether a silhouette was found, the
label it drew with its four probabilities, and a final `status` column (`none`,
`cut_off`, `unsure` or `labelled`). The pose cell is empty whenever the row does
not name a pose. A `cut_off` row also leaves the probability cell empty, because
nothing was decided, and keeps the four raw probabilities. An `unsure` row keeps
the guess in the probability cell and the four raw probabilities beside it. It
never overwrites an existing file.
This log describes how steady the label is and how often a silhouette was found;
it cannot say how often the label is right, because there is no ground truth for
the live camera as there is for the dataset. I use it to hand someone the shape
of a session they could not watch.

The label is a demo, not a measured result. The model was trained on
public-dataset silhouettes, a webcam mask is noisier and is shot from another
angle, and I have not measured its accuracy on a webcam. That is why every frame
that can show a label also shows `demo, not a measured result`. Press `c` to
recalibrate the background with nobody in frame, which also forgets the label
window, and `q` to quit. `clip` and
`extract` record raw takes and derive masks from them. They are not used for the
experiment. [`docs/camera/02-recording-plan.md`](docs/camera/02-recording-plan.md) and
[`docs/camera/01-pose-guide.md`](docs/camera/01-pose-guide.md) describe them and are kept as
reference.

Two scripts turn the saved records into the figures and the `results/` folder; their commands and what they
read are in [`docs/method/11-results-records.md`](docs/method/11-results-records.md):

```bash
uv run --group figures python scripts/make_figures.py --root . --out docs/images
uv run python scripts/export_records.py --runs runs --out results
```

### Layout

The files in `docs/method/` are generated from `notebooks/01-method.ipynb`. Edit the notebook and run
`python scripts/export_method_docs.py`; do not edit the Markdown files by hand.

```
proposal.md            CSC173 project proposal
progress.md            CSC173 progress report, with the measured results

src/totbb/
├── data/
│   ├── public.py       ingest the public dataset: threshold, crop, pad, resize, group
│   ├── dataset.py      manifest reading, the session split and the group-disjoint split
│   ├── purge.py        remove near-twin frames that straddle the train and held-out boundary
│   ├── audit.py        effective sample size, chance baseline, the noise floor
│   ├── normalise.py    crop, pad and resize to the canonical 128x128 mask
│   ├── clip.py         record raw video takes (live pipeline)
│   └── extract.py      derive masks from clips offline (live pipeline)
├── training/
│   ├── augment.py      mask-safe augmentation: nearest-neighbour warp, rebinarise
│   ├── train.py        two-stage fine-tuning, one-shot test, run record and split record
│   ├── crossval.py     group k-fold cross-validation, resumable, one run per fold and seed
│   ├── layout.py       refuses an output folder placed directly inside runs/
│   └── adapt.py        adaptation cost: fine-tune on N held-out frames, score on unseen groups
├── baselines/
│   ├── descriptors.py  the four hand-made shape descriptors, each a distance between two masks
│   └── classical.py    one-nearest-neighbour pose classification over the four descriptors
├── inference/
│   ├── predict.py      load a saved run and score one silhouette frame with it
│   ├── calibration.py  single-temperature calibration of the network's confidence, fitted on validation frames
│   └── demo.py         replay a saved run over its own held-out frames, refusing a mismatch
├── camera/
│   ├── capture.py      camera, warm-up, measured rate (live pipeline)
│   ├── background.py   empty-scene model and foreground segmentation (live pipeline)
│   ├── silhouette.py   largest-blob extraction (live pipeline)
│   ├── live.py         interactive preview, optional demo label (live pipeline)
│   └── probe.py        headless rate and segmentation measurement (live pipeline)
└── interface/
    └── tui.py          interactive launcher: command list, option forms, exact command line

scripts/
├── lib/grid.sh                the one launcher every sweep script sources; owns the runs/ layout
├── cv_sweep.sh, cv_confirm.sh                regularisation sweep and its confirmation
├── cv_trial_grid.sh, cv_optimizer_grid.sh    unfreeze depth, optimiser and stage-2 rate
├── cv_aug_doses.sh                           augmentation off, half, default and double
├── cv_confirm_leaders.sh, cv_confirm_dose.sh the recipe candidates again on fresh seeds
├── cv_crossed_grid.sh         the crossed grid: epochs, depth, optimiser and dose, 24 recipes
├── cv_confirm_crossed.sh      the crossed grid's leaders again on seeds the grid never used
├── adapt_select.sh            choose the adaptation recipe on the validation half only
├── adapt_final.sh             the adaptation curves on the test half, scored once
├── paired_cv_diff.py          per-fold paired comparison with an interval
├── results_tables.py          the progress report's tables, built from the saved records
├── confidence_table.py        how a confidence cutoff trades hidden held-out frames against kept accuracy; --on validation or --on test, calibrated confidence
├── fit_temperature.py         fit the confidence temperature on the validation half and record it in run.json
├── make_figures.py            draw the six figures in docs/images/ from the saved records
├── export_records.py          copy the four small record file names from runs/ into results/
├── export_method_docs.py      generate docs/method/ from notebooks/01-method.ipynb; --check reports drift
├── nbstripout_safe.py         notebook clean filter and diff driver, which git calls
├── setup_notebook_filters.py  register the notebook filter in this clone, once
├── check_training_procedure.py  exits non-zero when a required step or layout rule is missing
└── profile_input_pipeline.py  where an epoch's time goes

notebooks/
├── 01-method.ipynb    the source of docs/method/; edit this, not the Markdown
└── README.md          launching it, editing a document, checking the export

runs/                  results, git-ignored: one folder per experiment (see 04-pipeline.md)
results/               committed: the small records copied out of runs/ by scripts/export_records.py;
                       the records can be regenerated from runs/ on the machine that holds it, and a second run copies nothing

docs/
├── method/            how the experiment is built and run; generated from notebooks/01-method.ipynb
│   ├── 01-method-overview.md    how the steps relate, with a diagram
│   ├── 02-data-acquisition.md   where the data came from and what was rejected
│   ├── 03-data-cleaning.md      how the dataset becomes masks, and its known leak
│   ├── 04-pipeline.md           end to end commands, environments and flags
│   ├── 05-training-process.md   how a run works, and why each choice was made
│   ├── 06-experiment-log.md     what was tried, what failed and what was retracted
│   ├── 07-throughput.md         where an epoch's time goes, and what parallelism did not help
│   ├── 08-descriptors.md        the four hand-made shape descriptors and how they are scored
│   ├── 09-demo.md               the replay viewer and the check that keeps it on held-out frames
│   ├── 10-adaptation.md         how many held-out frames adapting a model takes
│   ├── 11-results-records.md    keeping the run records and drawing the figures from them
│   └── 12-reading-the-figures.md  how to read the six figures
├── images/            the six figures drawn by scripts/make_figures.py
├── demo/
│   ├── 01-presentation-script.md  five-minute walkthrough of the published page
│   └── replay.mp4     the recorded replay
└── camera/            the live camera pipeline, which is not the data source
    ├── 01-pose-guide.md
    └── 02-recording-plan.md
```

Before a training run, `python -m totbb.data.audit` reports what the split can
support: frames against independent groups, the largest-class baseline, and the
smallest gap two runs could tell apart. `python -m totbb.training.train --smoke` exercises
the whole training path on synthetic shapes.

## References

[1] A. Howard et al., "Searching for MobileNetV3," in *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2019. arXiv:1905.02244. https://arxiv.org/abs/1905.02244  
[2] M.-K. Hu, "Visual Pattern Recognition by Moment Invariants," *IRE Transactions on Information Theory*, vol. 8, no. 2, pp. 179–187, 1962. https://doi.org/10.1109/TIT.1962.1057692  
[3] A. Kumar and E. D. Raj, "Silhouettes for Human Posture Recognition," *IEEE DataPort*, 2020. https://doi.org/10.21227/9c9b-3j44

## GitHub Pages

View this project site: [https://operator-syn.github.io/computer-vision/](https://operator-syn.github.io/computer-vision/)

The static site source is [`site/`](../site/) at the repository root, holding `index.html` and its assets with no build
step. [`.github/workflows/pages.yml`](../.github/workflows/pages.yml) publishes it to GitHub Pages when a push to
`main` touches `site/` or the workflow, and can also be run manually with `workflow_dispatch`. The old `gh-pages`
branch is no longer needed for publishing.

## License

The code is released under the GNU General Public License, version 3 or later, in [`LICENSE`](LICENSE). You may use,
change and share it for any purpose, and anything you distribute that is built on it has to be open source under
the same license. The weights attached to the `v1.0.1` release are the ones I fine-tuned; they start from
torchvision's ImageNet-pretrained MobileNetV3-Small, whose own terms apply to that part.
