# CSC173 Deep Computer Vision Project Progress Report
**Student:** John-Ronan Beira, 2023-0638  
**Date:** 2026-12-05  
**Repository:** https://github.com/Operator-Syn/computer-vision

## Current status

| Milestone | Status | Notes |
|-----------|--------|-------|
| Pipeline (capture, segmentation, normalisation) | Complete | 30 passing tests |
| Dataset capture tool | Complete | Guided recorder writes masks and a manifest |
| Dataset recorded | Not started | 0 of 1,600 masks |
| Training | Not started | Blocked on the dataset |
| Descriptor evaluation | Not started | Depends on the same frames |
| Toy integration | Not started | Week 4 |

## 1. Dataset progress

- **Total images:** 0 of 1,600 planned (4 classes × 2 participants × 2 distances × 100 frames).
- **Split:** participant-disjoint. Participant 1 provides training (85%) and validation (15%); participant 2 is held out entirely for test.
- **Classes implemented:** `idle`, `arms_out`, `arms_up`, `crouch`. A fifth class, `legs_apart`, was dropped before recording because ankle separation is the weakest signal in a silhouette at three metres.
- **Preprocessing applied:** crop to the silhouette bounding box, pad the shorter side to a square, resize to 128×128, re-binarise. Padding rather than stretching preserves the aspect ratio, which matters because a stretched silhouette makes a crouch resemble a stand.

The recorder is `python -m totbb.record --participant p1` and writes `captures/<participant>/d<distance>/<pose>/<index>.png` plus a per-frame manifest. There are no sample images to show yet, because no session has been run.

## 2. Pipeline progress

Measured on the development machine, 2026-12-05:

| Measurement | Value |
| --- | --- |
| Delivered frame rate | 15.07 fps in every camera mode except 1280×720 YUYV, which gives 9.99 |
| Frame interval | 66 ms |
| Segmentation and extraction | 2.6 ms median, 8.4 ms worst |
| Share of the frame budget used | 3.9% |

Full pipeline, measured end to end: 15.4 frames per second delivered.

## 3. Challenges encountered and solutions

| Issue | Status | Resolution |
|-------|--------|------------|
| Camera advertises 30 fps at 640×480 and 1280×720 but delivers 15.07 at both | Resolved | Measured all four modes with `v4l2-ctl`; chose 1280×720 MJPEG, which costs no frame rate and gives four times the pixels |
| OpenCV ships no wheels for the system Python 3.14 | Resolved | Pinned CPython 3.12.16 in `.python-version`; dependencies locked in `uv.lock` |
| No public dataset labels the four target poses | Resolved | Surveyed silhouette, action and gait corpora; every one labels by gait, action or subject. Recording a custom set was the only route that kept the labels |
| `legs_apart` expected to be unreliable at 3 m | Resolved by removal | Dropped the class before capture rather than reporting a predictable failure later |
| Auto-exposure shifts when a person enters frame and breaks segmentation | Mitigated | Reference is a per-pixel median of 25 empty-scene frames, frozen afterwards, with an explicit recalibrate key |

## 4. Next steps

- [ ] Record participant 1 and participant 2 (1,600 masks, about three minutes of camera time each)
- [ ] Verify the silhouette is clean at 3.0 m before accepting the burst
- [ ] Build the loader and the deterministic split from the manifest
- [ ] Train MobileNetV3-Small, with ResNet18 as a capacity ablation
- [ ] Evaluate the four hand-crafted descriptors on the identical test frames
- [ ] Integrate the better arm into the toy
- [ ] Record the demo video
