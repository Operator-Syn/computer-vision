# Capture guide: what to stand in front of, and what to do

Everything needed for a recording session. Follow this once and the dataset is done.

## 1. The room

The pipeline finds you by subtracting an empty-scene reference, so anything that
moves or changes brightness behind you becomes part of the silhouette.

- **Plain wall behind you.** No posters, no shelves, no chair legs, no curtains
  that breathe in a draught.
- **No window in or near the frame.** Daylight changes during a session, and the
  reference does not adapt once it is built.
- **Even indoor lighting.** One overhead light or one lamp, not a mix of both
  from opposite sides.
- **Nothing moving.** Turn off the ceiling fan.
- **Floor clear** between you and the camera. You will stand the same way twice.

## 2. The camera

- On something rigid at **1.1 to 1.2 m** high, roughly chest height. A tripod, or
  a stack of books that will not shift between poses.
- Pointed square at the wall, not tilted up or down.
- `/dev/video0`, 1280×720. The recorder sets this and locks the exposure itself.

Use the webcam, not the phone. Not a preference: the recorder opens `/dev/video0`
through V4L2, and a phone is not a V4L2 device, so there is no code path that reads
one. The toy also runs inference on that same camera, so a training set shot on a
different sensor would be testing the deployment hardware with data from somewhere
else — different lens, different noise, different edge softness.

The webcam is good enough for this. Measured on 2026-12-05: 1280×720 at 15 fps,
and a person at 3.0 m stands about 630 pixels tall, which is five times the height
of the 128×128 silhouette the classifier receives.

A phone becomes useful only as a second camera for a domain-shift check in week 4.
That is an extra, not a substitute.

## 3. Where to stand

One position, and it does not need measuring.

Stand where your whole body is inside the frame, with a hand's width of space
above your head and below your feet. That is the rule. A 1280×720 frame is 16:9,
so its vertical field of view is narrow and you will need a few metres of room
rather than standing close to the lens.

There is no second distance to hit. The held-out set is a second sitting on
another day or in another room, not a second position, so there is nothing to
mark on the floor and no reason to measure anything.

**Check before you start.** Open the preview and confirm nothing is cut off:

```bash
uv run python -m totbb.live
```

If your feet are clipped at the bottom, step back until they fit with margin.
Press `q`.

## 4. The four poses

All four are done **facing the camera squarely**, feet together except in the
crouch, and held without moving. Change one thing per class: the arms, or the
height. That is what makes the silhouette differences learnable.

### `idle`

Standing upright, feet together with heels touching, arms straight down at your
sides, palms against your thighs, facing the camera.

Silhouette: a tall narrow rectangle. Height is roughly three and a half times the
width. Reference: https://en.wikipedia.org/wiki/Standing

### `arms_out`

Standing legs as in `idle`, both arms straight out to the sides at shoulder
height, parallel to the floor, palms down, fingers extended. A T-pose.

Silhouette: a wide horizontal bar across the upper third, with width roughly equal
to height. Reference: https://en.wikipedia.org/wiki/T-pose

### `arms_up`

Standing legs as in `idle`, both arms straight up overhead, elbows locked, hands
about shoulder width apart. This is the arms-overhead position of a jumping jack
without the leg spread, so keep your feet together.

Silhouette: tall, with a narrow vertical extension above the head that widens only
at the hands. Reference: https://en.wikipedia.org/wiki/Jumping_jack

### `crouch`

A deep squat. Thighs close to horizontal, knees bent about 90 degrees, torso
upright, feet shoulder width, arms hanging forward between the knees.

Silhouette: short and wide, roughly 1.3 times as tall as it is wide. Height is
what separates this from `idle`, so do not rise partway through the burst.

Reference: https://en.wikipedia.org/wiki/Squat_(exercise)

## 5. What to wear

- **The same clothes** for both distances and all four poses. Clothing changes
  the outline, and a change mid-dataset is a change the model has to explain.
- Avoid a coat or anything that flares away from the body. The silhouette is
  meant to be your shape, not your clothing.
- Avoid the same colour as the wall if you can, and avoid a busy pattern.

## 6. How many frames

| Sitting | Frames |
| --- | --- |
| Session 1: 4 poses | 400 |
| Session 2: 4 poses | 400 |
| **Total** | **800** |

A seven-second take per pose, which at the camera's 15 frames per second holds
about 105 frames; extraction keeps 100 of them. A sitting is under a minute of
actual recording.

Of the 800, the split is:

- **Session 1** → 280 training, 80 validation (20 frames per take discarded as the gap)
- **Session 2** → 160 adaptation pool, 200 test (40 per take discarded as the gap)

## 7. Running a sitting

Recording and labelling are two steps, so a bad take costs a reshoot rather than a
rewritten dataset. Run this once now and once on another day:

```bash
uv run python -m totbb.clip --participant p1
```

The recorder walks you through four takes, one per pose.

1. Step out of frame. The window shows "calibrating" for about two seconds, and
   saves that empty room as `reference.png`.
2. Stand at your position. The overlay names the pose.
3. Press **space**. A three-second countdown gives you time to raise the pose and
   stop moving, then it records for seven seconds.
4. Repeat for the other three poses.

Keys: `space` records a take, `n` skips a condition, `c` recalibrates, `q`
finishes and writes `session.json`.

Then, whenever you like, turn the clips into masks:

```bash
uv run python -m totbb.extract --session captures/sessions/p1/<timestamp>
```

This reads the saved reference, segments every frame, and writes the 128×128 masks
and a manifest. It never touches the camera, so it can be re-run as often as you
need with `--threshold`, `--min-area`, `--skip` (drop the settling frames at the
start of a take) or `--every` (keep one frame in two, cutting near-duplicates).

## 8. After the session

- Keep the clips. They are the record of what was captured, and a mask that looks
  wrong later can be re-derived from them.
- Check the extraction summary: a take that produced `0` masks usually means the
  reference and the clip disagree about brightness, or the operator was out of
  frame.
- Spot-check a few masks in `captures/p1/d3/arms_up/`. A good one is a solid white
  body on black, outline following your actual edges, no background fragments
  attached.
- If many masks show a straight cut across the top or bottom, you were outside the
  frame and the floor marks need to move back.
