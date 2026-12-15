# Reference: recording with the live camera pipeline (not the data source)

This plan was written for filming one participant across two sittings. That plan
was abandoned, because I cannot film myself, and the experiment now
uses a public silhouette dataset. The recording tools still work. This file is kept
as a reference for using them. Nothing here produces the dataset.

The idea that still holds is to work in small batches with a check after each. A
clip is cheap and independent, and extraction is offline and re-runnable, so a bad
take is reshot alone and does not restart the work.

## Setup, no recording

1. Clear a plain wall. No window in or near the frame, ceiling fan off, nothing
   that moves behind you.
2. Put the camera on something rigid, pointing square at the wall.
3. Wear one set of clothes for the whole recording.
4. Stand where your whole body is inside the frame, with a hand's width to spare
   above your head and below your feet.
5. Check it with the preview:

```bash
uv run python -m totbb.camera.live
```

If your feet are clipped, step back. With `--model runs/single-split/final` the preview also writes
`step back, body cut off` when the silhouette touches a frame edge, and that is the sign to move farther
from the camera before you record. Press `q`.

## A pilot take

Record one pose and check it before recording anything else.

```bash
uv run python -m totbb.data.clip --participant p1 --poses idle
```

Step out of frame for the calibration, then stand at your position, press `space`,
wait for the countdown, and hold the pose. Press `q`. Then extract it and look:

```bash
uv run python -m totbb.data.extract --session captures/sessions/p1/<timestamp>
```

Open a few files in `captures/p1/idle/`. Check, in order, that the body is solid
white on black with no grey, that the outline follows your edges including your
feet, that nothing from the background is attached to you, and that the frame is
not clipped at the top or bottom.

If any of those fail, delete that session directory and record again after
fixing the cause. Step back slightly, change the threshold with `--threshold`, or
drop the first frames with `--skip`.

## A full set of poses

```bash
uv run python -m totbb.data.clip --participant p1 --poses idle,arms_out,arms_up,crouch
uv run python -m totbb.data.extract --session captures/sessions/p1/<timestamp>
```

Each pose should report a plausible number of masks. A pose reporting far fewer,
or `0`, means that take is wrong. Reshooting one pose is a separate short session:

```bash
uv run python -m totbb.data.clip --participant p1 --poses arms_up
```

Re-extracting that session merges into the same output tree. Earlier rows for the
same pose are replaced, not duplicated.

## The camera poses

| Pose | Body |
| --- | --- |
| `idle` | upright, feet together, arms hanging at your sides |
| `arms_out` | arms straight out sideways at shoulder height, palms down, feet together |
| `arms_up` | both arms straight overhead, feet together |
| `crouch` | deep squat, thighs near horizontal, torso upright, feet shoulder-width |

These are the poses the recorder knows. They are not the classes of the
experiment, which are standing, sitting, bending and lying.

If you intend to train on what you record, `--poses` must use names from
`dataset.POSES`. The loader rejects a manifest whose pose is not one of those four,
so a set recorded with the names above will not load.

## Splitting recordings

The session split in `totbb.data.dataset` holds out the newest session and refuses to
split when only one session exists, rather than producing a leaky frame-level
split. This applies only to recordings made with the camera. The public dataset
uses the group-disjoint split instead.

## Checking the camera

```bash
uv run python -m totbb.camera.probe --frames 5
```

This confirms the camera is still healthy. How many masks a recording yields is
not yet measured.
