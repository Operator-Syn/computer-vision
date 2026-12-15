# Reference: the live camera pipeline (not the data source)

This guide was written for a plan to film one participant. That plan was
abandoned, because I cannot film myself, and the experiment now uses a
public silhouette dataset. The camera pipeline still works. This file is kept as a
reference for running it. Nothing here produces the dataset, and the four poses
below are not the classes of the experiment, which are standing, sitting, bending
and lying.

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

- On something rigid, roughly chest height. A tripod, or
  a stack of books that will not shift between poses.
- Pointed square at the wall, not tilted up or down.
- `/dev/video0`, 1280×720. The recorder sets this and locks the exposure itself.

The recorder uses the webcam and not a phone. The recorder opens `/dev/video0`
through V4L2, and a phone is not a V4L2 device, so there is no code path that reads
one.

The camera delivers 1280×720 at 15 fps, measured on 2026-12-05.

## 3. Where to stand

One position, and it does not need measuring.

Stand where your whole body is inside the frame, with a hand's width of space
above your head and below your feet. That is the rule. A 1280×720 frame is 16:9,
so its vertical field of view is narrow and you will need a few metres of room
rather than standing close to the lens.

There is no distance to hit and nothing to mark on the floor.

**Check before you start.** Open the preview and confirm nothing is cut off:

```bash
uv run python -m totbb.camera.live
```

If your feet are clipped at the bottom, step back until they fit with margin.
Press `q`.

With `--model runs/single-split/final` the preview also warns `step back, body cut off` when the
silhouette touches the frame edge.

## 4. The four camera poses

All four are done **facing the camera squarely**, feet together except in the
crouch, and held without moving. Change one thing per class: the arms, or the
height. That is what makes the silhouette differences learnable.

### `idle`

Standing upright, feet together with heels touching, arms straight down at your
sides, palms against your thighs, facing the camera.

Silhouette: a tall narrow rectangle. Reference: https://en.wikipedia.org/wiki/Standing

### `arms_out`

Standing legs as in `idle`, both arms straight out to the sides at shoulder
height, parallel to the floor, palms down, fingers extended. A T-pose.

Silhouette: a wide horizontal bar across the upper third, Reference: https://en.wikipedia.org/wiki/T-pose

### `arms_up`

Standing legs as in `idle`, both arms straight up overhead, elbows locked, hands
about shoulder width apart. This is the arms-overhead position of a jumping jack
without the leg spread, so keep your feet together.

Silhouette: tall, with a narrow vertical extension above the head that widens only
at the hands. Reference: https://en.wikipedia.org/wiki/Jumping_jack

### `crouch`

A deep squat. Thighs close to horizontal, knees bent about 90 degrees, torso
upright, feet shoulder width, arms hanging forward between the knees.

Silhouette: short and wide. Height is
what separates this from `idle`, so do not rise partway through the burst.

Reference: https://en.wikipedia.org/wiki/Squat_(exercise)

## 5. What to wear

- **The same clothes** for every pose in a recording. Clothing changes
  the outline, and a change mid-dataset is a change the model has to explain.
- Avoid a coat or anything that flares away from the body. The silhouette is
  meant to be your shape, not your clothing.
- Avoid the same colour as the wall if you can, and avoid a busy pattern.

## 6. How many frames

Not applicable. This guide no longer sets a frame count, because the camera does
not supply the dataset. A take lasts a few seconds and holds as many frames as the
camera delivers in that time. The number of masks a recording would yield is not
yet measured.

## 7. Running a recording

Recording and labelling are two steps, so a bad take costs a reshoot rather than a
rewritten dataset:

```bash
uv run python -m totbb.data.clip --participant p1
```

The recorder walks you through four takes, one per pose.

1. Step out of frame. The window shows "calibrating" for a short while, and
   saves that empty room as `reference.png`.
2. Stand at your position. The overlay names the pose.
3. Press **space**. A countdown gives you time to raise the pose and
   stop moving, then it records.
4. Repeat for the other three poses.

Keys: `space` records a take, `n` skips a condition, `c` recalibrates, `q`
finishes and writes `session.json`.

Then, whenever you like, turn the clips into masks:

```bash
uv run python -m totbb.data.extract --session captures/sessions/p1/<timestamp>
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
- Spot-check a few masks under `captures/`. A good one is a solid white
  body on black, outline following your actual edges, no background fragments
  attached.
- If many masks show a straight cut across the top or bottom, you were outside the
  frame and you need to step back.
