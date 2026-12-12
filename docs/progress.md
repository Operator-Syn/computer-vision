# CSC173 Deep Computer Vision Project Progress Report
**Student:** John-Ronan Beira, 2023-0638  
**Date:** 2026-12-12  
**Repository:** https://github.com/Operator-Syn/computer-vision

## Current status

| Milestone | Status | Notes |
|-----------|--------|-------|
| Pipeline (capture, segmentation, normalisation) | Complete | 86 passing tests |
| Capture and extraction tools | Complete | Records video takes, derives masks offline, re-runnable |
| Training tooling | Complete | Two-stage trainer, split audit, mask-safe augmentation and run record; 86 passing tests |
| Dataset Preparation | In progress | 0 of 800 masks recorded |
| Initial Training | Not started | Blocked on the dataset |
| Baseline Evaluation | Not started | Depends on the same frames |
| Model Fine-tuning | Not started | After the first complete run |
| Toy integration | Not started | Week 4 |

## 1. Dataset progress

- **Total images:** 0 of about 800 planned (4 classes × 1 participant × 2 sittings × a seven-second take, keeping 100 frames per pose per sitting).
- **Train/Val/Test split:** 280 / 80 / 200, with a further 160 frames held back as an adaptation pool, from 100 frames per pose per sitting. The first sitting supplies training and validation; the second is held out entirely and divided into the adaptation pool and the test half. Each carve takes a contiguous block and discards a gap of frames between the two blocks, because frames of one held pose are near duplicates: striding the list put a validation frame 67 ms from a training frame, and the regression test now requires a minimum separation of 10 frames. The split is by sitting, not by person and not by distance: with one participant a second sitting is the only axis that varies something preprocessing does not already remove, since scale normalisation has erased apparent size before the classifier sees a mask. The loader derives the exact counts from whatever was actually recorded, and refuses to split when only one session exists.
- **Classes implemented:** `idle`, `arms_out`, `arms_up`, `crouch`. A fifth class, `legs_apart`, was dropped before recording because ankle separation is the weakest signal in a silhouette at three metres.
- **Preprocessing applied:** crop to the silhouette bounding box, pad the shorter side to a square, resize to 128×128, re-binarise. Padding rather than stretching preserves the aspect ratio, which matters because a stretched silhouette makes a crouch resemble a stand.

**Sample data preview:** none yet. No capture session has been run, so there are no masks to show. Recording is `python -m totbb.clip --participant p1`, which writes one `.avi` per pose plus the session's `reference.png`; `python -m totbb.extract --session <dir>` then derives `captures/<participant>/<pose>/<index>.png` and a per-frame manifest carrying the session id.

**Capture hardware.** The built-in webcam at `/dev/video0`, not a phone. The recorder opens the device through V4L2 and there is no code path that reads a phone; the toy also runs inference on the same camera, so a training set from another sensor would measure the wrong hardware. The webcam is adequate: 1280×720 at 15 fps, and a person at 3.0 m is about 630 pixels tall against a 128×128 classifier input.

**Planned sources.**

| Source | What it provides | Frames | Status |
| --- | --- | --- | --- |
| Own webcam, two sittings | real masks from the exact inference pipeline | 800 | not recorded |
| Anny renders | synthetic silhouettes of varied bodies, label known by construction; Apache 2.0 code, CC0 assets | 800 planned | installed and verified |
| CAUCAFall | colour frames from a different camera, CC BY 4.0, with YOLO **bounding boxes** (not masks) | 20,001 frames, 20,099 boxes | extracted to `data/caucafall/`, hash verified |
| Kaggle *Silhouettes for Human Posture Recognition* | 4,800 binary silhouettes, CC BY 4.0, different class taxonomy | optional | blocked: needs Kaggle API credentials |

**Acquisition record.** CAUCAFall was fetched through Mendeley's own download endpoint, which returns a 302 to a short-lived signed S3 URL:

```
https://data.mendeley.com/public-api/zip/7w7fccy7ky/download/5
size   8,326,349,365 bytes
sha256 44b67468167fad2565edd51056bb1a2b62110ea165221ffd3ea8dbe03a181ee0
```

The bare S3 object URL that the dataset API reports is not readable without that signature: a direct request returns 403 AccessDenied. The signed URL also expires after 300 seconds, which is why the transfer was repeatedly re-signed and resumed rather than retried on the original signature.

The archive is 8.3 GB and extracting it produced 7.9 GB across 20,001 PNG frames, 20,099 label files, 100 AVI clips and the dataset documentation. Extraction needs `UNZIP_DISABLE_ZIPBOMB_DETECTION=TRUE`: the archive is authentic, its hash matches the published one, but `unzip` rejects it as having overlapping components.

**Correction about what this dataset actually contains.** The label files are YOLO *bounding boxes* — one line per frame in the form `class cx cy w h`, normalised. They are not segmentation masks. A box around a person is not a silhouette, so CAUCAFall cannot be dropped into the training set as-is; producing masks from it means either segmenting its frames or cropping to the box and accepting that the crop includes background. That makes it an external check on frame appearance, not a ready-made mask source, and the plan should treat it that way.

**Transfer route, measured.** The direct transfer from this machine ran at 0.14 MB/s and would have taken about thirteen hours. The same file downloaded from the VPS at 18.9 MB/s, and came back over HTTP in 64 MB ranged chunks at 4.5 MB/s across five connections, verified against the published hash on arrival. The VPS staging copy and the temporary web-root path were both removed afterwards.

The Kaggle silhouette set is not pulled: downloading it needs an API token, which is not present on this machine. It stays optional.

Training will use the real frames from the first sitting plus the synthetic renders, with every real frame from the second sitting held out for test. Synthetic data is kept out of the test set entirely, so the reported accuracy stays a measurement on the deployment camera.

**Excluded, with reasons.** Adobe Mixamo's Additional Terms forbid using its output to train or test machine-learning systems. Renderpeople's terms forbid use of its 3D data for computer-vision research, dataset creation included. Yoga-82 is non-commercial and its image links have decayed heavily. Kinetics and Penn Action are video with labels on clips rather than frames. The Kaggle fitness and Roboflow T-pose sets are photographs with uncontrolled backgrounds, which the background-subtraction pipeline cannot segment without an external person-segmentation model.

**What the held-out set can resolve.** With 200 test frames, one frame is worth
0.5 accuracy points and two runs must differ by about 9.8 points before the
difference means anything. The planned split gives 200 test frames from four
takes, so the honest description is four held-out recordings, not 200 independent
samples; `totbb.audit` prints both counts and the interval. The trivial baseline
is 0.25 (always the largest class), and it will be quoted beside every result.

## 2. Training progress

**Recipe, ported and justified.** Stage 1 trains only a new head with the backbone
frozen (1e-3, 5 epochs); stage 2 unfreezes the last four feature blocks (7e-5, 10
epochs). Both stages select on validation accuracy and the held-out sitting is
scored once. The order, the shallow unfreeze and the decision to run without early
stopping come from a worked example on a comparable set (3,670 images, 5 classes):
frozen warmup reached 0.882 validation in 20 seconds, unfreezing the last 30 of 156
layers added ~1.8 points, unfreezing 154 scored worse for 2.5 times the time, and
early stopping cost accuracy in every trial where it fired.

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

**Environment.** Every dependency is pinned and reproducible from a clean clone.

| Component | Version |
| --- | --- |
| CPython | 3.12.16, pinned in `.python-version` |
| opencv-python | 5.1.0 |
| numpy | 2.5.5 |
| torch | 2.15.0+cpu |
| torchvision | 0.29.2+cpu |
| Anny | 0.6.2 |

Reproducing the state:

```bash
git clone https://github.com/Operator-Syn/computer-vision && cd computer-vision
uv sync                    # runtime: camera, segmentation, normalisation
uv sync --group train      # training and synthetic rendering
uv run pytest              # 86 tests
uv run python -m totbb.probe --frames 90
```

PyTorch is pinned to the CPU-only wheels in `pyproject.toml`. This workload is 128×128 masks through MobileNetV3-Small, where the CUDA build adds several gigabytes of NVIDIA libraries and changes no result.


## 4. Challenges encountered and solutions

| Issue | Status | Resolution |
|-------|--------|------------|
| Camera advertises 30 fps at 640×480 and 1280×720 but delivers 15.07 at both | Resolved | Measured all four modes with `v4l2-ctl`; chose 1280×720 MJPEG, which costs no frame rate and gives four times the pixels |
| OpenCV ships no wheels for the system Python 3.14 | Resolved | Pinned CPython 3.12.16 in `.python-version`; dependencies locked in `uv.lock` |
| No public dataset labels the four target poses | Resolved | Surveyed silhouette, action and gait corpora; every one labels by gait, action or subject, so recording a custom set was the only route that kept the labels |
| `legs_apart` expected to be unreliable at 3 m | Resolved by removal | Dropped the class before capture rather than reporting a predictable failure later |
| Auto-exposure shifts when a person enters frame and breaks segmentation | Mitigated | Reference is a per-pixel median of 25 empty-scene frames, frozen afterwards, with an explicit recalibrate key |
| The default PyTorch install pulled the CUDA build: 2.5 GB of NVIDIA wheels, an hour of downloading and nothing installed | Resolved | Pinned the CPU-only wheel index in `pyproject.toml` and relocked; the install then took minutes and the venv is 1.7 GB instead of several |
| Mendeley serves the CAUCAFall archive only through a short-lived signed URL | Resolved | The bare S3 object returns 403 AccessDenied. The documented endpoint 302s to a signature that expires in 300 seconds, so the file has to be fetched in one unbroken request and cannot be resumed |
| A truncated download reported success | Resolved | The first attempt wrote a 263-byte S3 error document and exited 0. Transfers are now checked against the published SHA-256 and by file size rather than by exit code |
| Dataset is small once recorded | Open | 800 masks across 4 classes, one participant. Session-disjoint test split, ImageNet initialisation and mask-preserving augmentation are the mitigations; generalisation to an unseen person is untested and is stated as a limitation rather than claimed |
| A held-out distance would have measured the camera, not the classifier | Resolved | Scale normalisation maps the same pose at any distance to nearly the same 128×128 mask, so the held-out axis moved to a second sitting, which varies posture, light and framing instead |

## 5. Next steps

- [ ] Record 800 masks across two sittings, following `docs/recording-plan.md` (about one minute of camera time each)
- [ ] Record the second sitting on another day or in another room, same person and clothes
- [ ] Verify the silhouette is clean and uncropped before accepting each take
- [x] Build the loader and the deterministic session split from the manifest
- [x] Add the split audit: independent takes, chance baseline, noise floor
- [x] Add the two-stage trainer, exercised end to end on synthetic shapes
- [ ] Run `python -m totbb.audit` on the real manifest and record its output below
- [ ] Generate the synthetic training set: 200 bodies × 4 poses with Anny, rendered to 128×128 masks
- [ ] Train on real only, synthetic only, and both, scoring all three on the same real held-out frames
- [ ] Train MobileNetV3-Small, with ResNet18 as a capacity ablation
- [ ] Run the adaptation sweep (N = 0, 5, 10, 25, 50, 100) and plot accuracy against N
- [ ] Evaluate the four hand-crafted descriptors on the identical test frames
- [ ] Write the training curves and the confusion matrix to `docs/images/` and link them above
- [ ] Integrate the better arm into the toy
- [ ] Record the 5-minute demo video
