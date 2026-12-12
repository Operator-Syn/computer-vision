# Think Outside the Bounding Box

A webcam toy that turns your silhouette into a creature, together with the
descriptor evaluation that decides how reliably the pose behind that silhouette
is recognised.

CSC173 Deep Computer Vision, MSU-IIT. The proposal is in
[`docs/proposal.md`](docs/proposal.md).

## What the name means

Comparing two silhouettes only works if position and size are removed first.
Crop each one to its bounding box, compare pixels, and a short player can never
match a tall one. Normalise outside the box instead, and what is left is pose.
The title describes the method.

## How it works

```mermaid
flowchart TD
    cam["Webcam<br/>1280x720, 15 fps"]
    bg["Empty-scene model<br/>median of 25 frames"]
    fg["Foreground mask"]
    blob["Largest region"]
    norm["Normalise<br/>centroid and scale"]
    inp["128x128 binary mask"]
    armA["Arm A<br/>four hand-crafted descriptors"]
    armB["Arm B<br/>MobileNetV3-Small, fine-tuned"]
    dec["Pose decision"]
    toy["Toy state"]

    cam --> bg --> fg --> blob --> norm --> inp
    inp --> armA & armB
    armA & armB --> dec
    dec --> toy
```

Each frame is compared against a recording of the empty room. What differs is
the player, and the largest differing region is kept. That region is centred and
scaled to a fixed size, so the two arms see the same input and the comparison is
fair.

## The toy

The outline is drawn on screen as a creature that changes with the pose: arms
out, arms up, crouching. It runs as a small state machine.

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

Press `c` with nobody in frame to relearn the room. Nothing else is needed
during play.

## The study

Recognition has to work close to the camera and far from it, and plain pixel
overlap fails at both extremes. Four hand-crafted descriptors are compared against
a fine-tuned CNN on the same held-out frames.

Because there is one participant, the held-out session doubles as a pool for
measuring what adjustment costs: the model is fine-tuned on N frames from that
sitting and scored on the rest, so the result is a number rather than a gap.

```mermaid
flowchart LR
    subgraph s1["Session 1"]
        tr["80% of frames<br/>training"]
        va["20% of frames<br/>validation"]
    end
    subgraph s2["Session 2 — another day or room"]
        pool["half<br/>adaptation pool"]
        te["half<br/>test only"]
    end
    tr --> m["Fine-tuned classifier"]
    va --> m
    pool -->|N frames| m
    m --> e["Reported accuracy"]
    te --> e
```

The split is by sitting, not by frame and not by distance. With one person, a
second session on another day or in another room is the only held-out axis that
tests something the preprocessing has not already removed — how your pose, the
light and the framing drift between occasions. Distance is deliberately not
controlled, because scale normalisation erases apparent size before the classifier
sees a mask.

## Requirements

Python 3.12, pinned to 3.12.16 in `.python-version`, so `uv sync` builds the same
interpreter on any machine. Not 3.13 or later, because OpenCV wheels lag behind
the interpreter. A webcam at `/dev/video0`.

## Running

```bash
uv sync
uv run python -m totbb.live
```

`live` shows the camera next to the extracted silhouette. Press `c` to
recalibrate the background, with nobody in frame. Press `q` to quit.

To build the dataset, read [`docs/recording-plan.md`](docs/recording-plan.md) first:
it splits the work into batches with a check after each, so a bad take is reshot
alone. [`docs/pose-guide.md`](docs/pose-guide.md) covers the room, the camera
height, the distances and how to hold each pose.

Capture and labelling are separate steps, so a mistake is cheap. Recording writes
raw video takes; extraction derives the masks from those files and can be re-run
with different settings without standing in front of the camera again.

```bash
# 1. record: one clip per pose per distance, plus the empty-scene reference
uv run python -m totbb.clip --participant p1

# 2. extract: masks and a manifest, re-runnable
uv run python -m totbb.extract --session captures/sessions/p1/<timestamp>
```

Extraction takes `--threshold`, `--min-area`, `--skip` and `--every`, so a burst
that starts before you settle, or a reference that segments badly, is fixed by
re-running the command rather than by recording again.

Headless measurement, with no window:

```bash
uv run python -m totbb.probe --frames 90
```

Tests:

```bash
uv run pytest
```

## Layout

```
src/totbb/
├── capture.py     camera, warm-up, measured rate
├── background.py  empty-scene model and foreground segmentation
├── silhouette.py  largest-blob extraction: contour, bbox, centroid
├── normalise.py   crop, pad and resize to the canonical 128x128 mask
├── clip.py        record raw video takes, keeps the empty-scene reference
├── extract.py     derive masks from clips offline, re-runnable
├── dataset.py     manifest reading and the session split
├── augment.py     mask-safe augmentation: nearest-neighbour warp, rebinarise
├── audit.py       effective sample size, chance baseline, the noise floor
├── train.py       two-stage fine-tuning, one-shot test, run record
├── live.py        interactive preview
└── probe.py       headless rate and segmentation measurement

docs/
├── proposal.md       CSC173 project proposal
├── progress.md       CSC173 progress report
├── pose-guide.md     what to stand in front of, which poses, how many frames
└── recording-plan.md the batched schedule for actually recording
```

Before any training run, `python -m totbb.audit` reports what the split can
support: frames against independent takes, the largest-class baseline, and the
smallest gap two runs could tell apart. `python -m totbb.train --smoke` exercises
the whole training path on synthetic shapes before a single frame is recorded.

## The development camera

The camera is a USB 2.0 UVC device at `/dev/video0`. It reports 30 frames per
second at every size and delivers 15.07 in all but one mode, which is why the
largest frame is the one used.

| Mode | Delivered |
| --- | --- |
| 640x480 MJPEG | 15.07 fps |
| 1280x720 MJPEG | 15.07 fps |
| 640x480 YUYV | 15.08 fps |
| 1280x720 YUYV | 9.99 fps |

At 15 frames per second the interval between frames is 66 ms, and that is the
budget for the whole pipeline. Measured end to end, the pipeline delivers 15.4
frames per second and spends 2.6 ms of a typical interval on processing, 8.4 ms
on the worst one. The camera, not the code, sets the ceiling.

## Plan

Week 1 is finished: camera, background model, silhouette extraction,
normalisation, preview, probe, and 30 passing tests. Week 2 has the capture tool
built and the dataset still to record. Week 3 covers training and the descriptor
evaluation. Week 4 covers the comparison, the toy integration, the report and the
recorded demo.
