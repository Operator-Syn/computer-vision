# Think Outside the Bounding Box

A study of four body postures recognised from binary silhouettes: standing,
sitting, bending and lying. Four hand-crafted shape descriptors are compared
against a fine-tuned CNN on the same held-out frames.

CSC173 Deep Computer Vision, MSU-IIT. The proposal is in
[`docs/course/01-proposal.md`](docs/course/01-proposal.md).

The data comes from a public dataset, not my own recordings. The project first planned
to film one participant, then dropped that plan. The live camera pipeline is
still in the repository and still works, but it is not the data source for the
experiment, and this project makes no claim about accuracy on a webcam.

## What the name means

Comparing two silhouettes only works if position and size are removed first.
Crop each one to its bounding box, compare pixels, and a short player can never
match a tall one. Normalise outside the box instead, and what is left is pose.
The title describes the method.

## How it works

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

## The data

The dataset is "Silhouettes for Human Posture Recognition" on IEEE DataPort, DOI
10.21227/9c9b-3j44, licensed CC BY 4.0. It is also mirrored on Kaggle as
`mexwell/silhouettes-for-human-posture-recognition`. It holds 4,800 JPEGs at
512 by 512, with 1,200 each of standing, sitting, bending and lying.

Many frames are near-duplicates of each other, so a random split would let a
frame's twin land in the test set. `src/totbb/public.py` groups frames by
similarity at IoU 0.85 on a 32 by 32 signature. The 4,800 frames fall into 3,455
groups. The split in `src/totbb/dataset.py` keeps whole groups on one side.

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

## The live camera pipeline

The repository also holds a webcam pipeline: an empty-scene model, foreground
segmentation, the largest region, and the same normaliser. Its viewer,
`python -m totbb.live`, shows the camera frame beside the extracted silhouette.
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

Press `c` with nobody in frame to relearn the room.

## Requirements

Python 3.12, pinned to 3.12.16 in `.python-version`, so `uv sync` builds the same
interpreter on any machine. Not 3.13 or later, because OpenCV wheels lag behind
the interpreter. A webcam at `/dev/video0` is needed only for the live preview.

## Running

```bash
uv sync
uv sync --group train
uv run pytest
```

Training and the public dataset path need the `train` group. The tests run
without a camera.

The dataset is ingested by `totbb.public`, which writes the masks and a manifest
whose `session` column carries the near-duplicate group id. Training and the
split read that manifest.

The camera tools still work:

```bash
uv run python -m totbb.live
uv run python -m totbb.probe --frames 90
```

`live` shows the camera next to the extracted silhouette. Press `c` to
recalibrate the background with nobody in frame, and `q` to quit. `clip` and
`extract` record raw takes and derive masks from them. They are not used for the
experiment. [`docs/camera/02-recording-plan.md`](docs/camera/02-recording-plan.md) and
[`docs/camera/01-pose-guide.md`](docs/camera/01-pose-guide.md) describe them and are kept as
reference.

## Layout

```
src/totbb/
├── public.py      ingest the public dataset: threshold, crop, pad, resize, group
├── dataset.py     manifest reading, the session split and the group-disjoint split
├── purge.py       remove near-twin frames that straddle the train and held-out boundary
├── augment.py     mask-safe augmentation: nearest-neighbour warp, rebinarise
├── audit.py       effective sample size, chance baseline, the noise floor
├── train.py       two-stage fine-tuning, one-shot test, run record
├── crossval.py    group k-fold cross-validation, resumable, one run per fold and seed
├── layout.py      refuses an output folder placed directly inside runs/
├── normalise.py   crop, pad and resize to the canonical 128x128 mask
├── capture.py     camera, warm-up, measured rate (live pipeline)
├── background.py  empty-scene model and foreground segmentation (live pipeline)
├── silhouette.py  largest-blob extraction (live pipeline)
├── clip.py        record raw video takes (live pipeline)
├── extract.py     derive masks from clips offline (live pipeline)
├── live.py        interactive preview (live pipeline)
└── probe.py       headless rate and segmentation measurement (live pipeline)

scripts/
├── lib/grid.sh                the one launcher every sweep script sources; owns the runs/ layout
├── cv_sweep.sh, cv_confirm.sh                regularisation sweep and its confirmation
├── cv_trial_grid.sh, cv_optimizer_grid.sh    unfreeze depth, optimiser and stage-2 rate
├── cv_aug_doses.sh                           augmentation off, half, default and double
├── cv_confirm_leaders.sh, cv_confirm_dose.sh the recipe candidates again on fresh seeds
├── paired_cv_diff.py          per-fold paired comparison with an interval
├── check_training_procedure.py  exits non-zero when a required step or layout rule is missing
└── profile_input_pipeline.py  where an epoch's time goes

runs/                  results, git-ignored: one folder per experiment (see 04-pipeline.md)

docs/
├── course/            what is submitted to the course
│   ├── 01-proposal.md    CSC173 project proposal
│   └── 02-progress.md    CSC173 progress report, with the measured results
├── method/            how the experiment is built and run
│   ├── 01-method-overview.md   how the steps relate, with a diagram
│   ├── 02-data-acquisition.md  where the data came from and what was rejected
│   ├── 03-data-cleaning.md     how the dataset becomes masks, and its known leak
│   ├── 04-pipeline.md          end to end commands, environments and flags
│   ├── 05-training-process.md  how a run works, and why each choice was made
│   ├── 06-experiment-log.md    what was tried, what failed and what was retracted
│   └── 07-throughput.md        where an epoch's time goes, and what parallelism did not help
└── camera/            the live camera pipeline, which is not the data source
    ├── 01-pose-guide.md
    └── 02-recording-plan.md
```

Before a training run, `python -m totbb.audit` reports what the split can
support: frames against independent groups, the largest-class baseline, and the
smallest gap two runs could tell apart. `python -m totbb.train --smoke` exercises
the whole training path on synthetic shapes.

## The development camera

The camera is a USB 2.0 UVC device at `/dev/video0`. It reports 30 frames per
second at every size and delivers 15.07 in all but one mode. These figures
describe the live preview only.

| Mode | Delivered |
| --- | --- |
| 640x480 MJPEG | 15.07 fps |
| 1280x720 MJPEG | 15.07 fps |
| 640x480 YUYV | 15.08 fps |
| 1280x720 YUYV | 9.99 fps |

## Plan

The pipeline and training tooling are complete, with 350 passing tests. The public dataset is ingested and
split, and the network is trained. I reran the recipe search with the GPU kernels left free and three seeds
per recipe, confirmed its leader on seeds the search never used, scored the four hand-crafted descriptors on
the same folds, and ran the adaptation sweep; the numbers and what changed are in
[`docs/course/02-progress.md`](docs/course/02-progress.md). Still to do are the figures, the written analysis
and the report.
