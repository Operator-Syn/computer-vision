# Think Outside the Bounding Box

A study of four body postures recognised from binary silhouettes: standing,
sitting, bending and lying. Four hand-crafted shape descriptors are compared
against a fine-tuned CNN on the same held-out frames.

CSC173 Deep Computer Vision, MSU-IIT. The proposal is in
[`docs/course/01-proposal.md`](docs/course/01-proposal.md).

This folder, `final-project/`, is the whole project, and every command in the documents runs from it. Where a
document says "the repository root", it means this folder.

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

## Results

Every number below is in [`docs/course/02-progress.md`](docs/course/02-progress.md), which holds the tables
and the caveats. Each figure is drawn from a saved record by `scripts/make_figures.py`.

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

## Demo

```bash
uv run python -m totbb.inference.demo replay --run-dir runs/single-split/final --manifest captures/manifest.csv \
  --count 48 --fps 3 --no-window --record docs/demo/replay.mp4
```

[`docs/demo/replay.mp4`](docs/demo/replay.mp4) is that recording: 48 held-out frames at 3 frames per second,
960 by 540, 16 seconds. Each frame shows the silhouette, the true pose, the raw predicted pose with its
confidence, right or wrong, and the running accuracy. The command printed `played 48 held-out frames, raw
accuracy 43/48 (0.896)`. That is the accuracy of those 48 frames only. The same model scores 0.9329 on all 447
test frames, and the 48 are interleaved by pose, so they are a short sample and not an estimate. The replay
first rebuilds the held-out frames and refuses a model that was not scored on them, as
[`docs/method/09-demo.md`](docs/method/09-demo.md) describes. The model weights are not committed (`runs/` is
git-ignored). They are attached to the `v1.0.1` release as `model.pt`, with the `run.json` that goes beside it, and
`model.pt` has SHA-256 `7ab496df7ebe14e758ba60753733ca0598922d6dcd1783643d6dae0b9e7b16ba`. Put both in
`runs/single-split/final/` and `totbb.inference.predict.load_model` reads them. The replay also needs the captured frames,
which I have not published, so the video can be re-made only where those frames exist. I claim no accuracy on a
webcam.

## The live camera pipeline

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

## Requirements

Python 3.12, pinned to 3.12.16 in `.python-version`, so `uv sync` builds the same
interpreter on any machine. Not 3.13 or later, because OpenCV wheels lag behind
the interpreter. A webcam at `/dev/video0` is needed only for the live preview.

## Running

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
and 0 shows every label. A run folder that cannot be loaded is reported in one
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

## Layout

The files in `docs/method/` are generated from `notebooks/01-method.ipynb`. Edit the notebook and run
`python scripts/export_method_docs.py`; do not edit the Markdown files by hand.

```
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
├── confidence_table.py        how a confidence cutoff trades hidden held-out frames against kept accuracy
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
├── course/            what is submitted to the course
│   ├── 01-proposal.md    CSC173 project proposal
│   └── 02-progress.md    CSC173 progress report, with the measured results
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
├── demo/              replay.mp4, the recorded replay
└── camera/            the live camera pipeline, which is not the data source
    ├── 01-pose-guide.md
    └── 02-recording-plan.md
```

Before a training run, `python -m totbb.data.audit` reports what the split can
support: frames against independent groups, the largest-class baseline, and the
smallest gap two runs could tell apart. `python -m totbb.training.train --smoke` exercises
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

The pipeline and training tooling are complete, and the whole repository passes `ruff` and
`basedpyright`. The public dataset is ingested and split, and the network is trained. I reran the recipe
search with the GPU kernels left free and three seeds per recipe, confirmed its leader on seeds the search
never used, scored the four hand-crafted descriptors on the same folds, and ran the adaptation sweep; the
numbers and what changed are in [`docs/course/02-progress.md`](docs/course/02-progress.md). The six figures
are drawn and a replay of 48 held-out frames is recorded. Still to do are the written report and the recipe
question the progress report leaves open, which needs more held-out frames or more seeds per recipe. The
`results/` folder is committed: it is made from `runs/` by `scripts/export_records.py`, so the records can be
regenerated on the machine that holds `runs/`, and a second run copies nothing. The model weights are attached to the `v1.0.1` release, not committed.

## License

The code is released under the GNU General Public License, version 3 or later, in [`LICENSE`](LICENSE). You may use,
change and share it for any purpose, and anything you distribute that is built on it has to be open source under
the same license. The weights attached to the `v1.0.1` release are the ones I fine-tuned; they start from
torchvision's ImageNet-pretrained MobileNetV3-Small, whose own terms apply to that part.
