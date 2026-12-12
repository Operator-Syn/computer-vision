# Recording plan

A session in batches, with a check after every batch. Nothing here assumes you
get it right the first time: each batch is small, each ends with a look at the
output, and a bad take is reshot alone rather than triggering a restart.

Total standing time is under a minute. The elapsed time is longer because of the
checks, and the checks are the point.

## Why batches

A clip is cheap and independent. Extraction is offline and re-runnable. So the
work splits into units that can each fail on their own:

| Batch | What it covers | Cost if it goes wrong |
| --- | --- | --- |
| 0 | Room and camera setup | nothing recorded yet |
| 1 | One pilot take at 3.0 m | 10 seconds to reshoot |
| 2 | Four poses at 3.0 m | one pose reshoots alone |
| 3 | Four poses at 4.5 m | one pose reshoots alone |
| 4 | Repairs, as needed | only the broken take |

Never record two batches before looking at the output of the first. The pilot
exists to catch framing, lighting and threshold problems while the price is one
clip.

## Batch 0 — setup, no recording

1. Clear a plain wall. No window in or near the frame, ceiling fan off, nothing
   that moves behind you.
2. Camera on something rigid at 1.1–1.2 m, pointing square at the wall.
3. Pick one set of clothes and keep it for every batch.
4. Fix the two standing positions **by eye, not by tape.** The numbers `3.0` and
   `4.5` are labels the split uses to separate training frames from test frames;
   they need to be close to the truth, not exact.
   - **Near position:** the closest you can stand with your head and feet both
     inside the frame with a hand's width to spare.
   - **Far position:** step back until your body fills roughly half the frame
     height.
5. Check both with the preview:

```bash
uv run python -m totbb.live
```

Stand at each position in turn and confirm nothing is cut off. If the far
position clips your feet, step forward slightly — a clipped foot at distance
looks like a different pose. Press `q`.

## Batch 1 — the pilot take

One pose, one distance, checked before anything else is recorded.

```bash
uv run python -m totbb.clip --participant p1 --poses idle --distances 3.0
```

Step out of frame for the calibration, then stand at the near position, press
`space`, wait for the countdown, and hold `idle` for seven seconds. Press `q`.

Now extract it and look:

```bash
uv run python -m totbb.extract --session captures/sessions/p1/<timestamp>
```

Open a few files in `captures/p1/d3/idle/`. What you are checking, in order:

- The body is solid white on black, with no grey.
- The outline follows your edges, including your feet.
- Nothing from the background is attached to you.
- The frame is not clipped at the top or bottom.

If any of those fail, delete that session directory and record it again after
fixing the cause — step forward or back slightly, change the threshold with `--threshold`, drop
the first frames with `--skip 10`. This is the cheap moment to be fussy.

## Batch 2 — four poses at 3.0 m

```bash
uv run python -m totbb.clip --participant p1 --poses idle,arms_out,arms_up,crouch --distances 3.0
```

Four takes, about seven seconds each. Extract, then check the counts:

```bash
uv run python -m totbb.extract --session captures/sessions/p1/<timestamp>
```

Each pose should report close to 100 masks. A pose reporting far fewer, or `0`,
means that take is wrong — reshooting one pose is a separate short session:

```bash
uv run python -m totbb.clip --participant p1 --poses arms_up --distances 3.0
```

Re-extracting that session merges into the same output tree; earlier rows for the
same pose are replaced, not duplicated.

## Batch 3 — four poses at 4.5 m

The same four, further back. This is the held-out distance, so framing matters
more here: a clipped foot at 4.5 m becomes a class that looks like `idle`.

```bash
uv run python -m totbb.clip --participant p1 --poses idle,arms_out,arms_up,crouch --distances 4.5
uv run python -m totbb.extract --session captures/sessions/p1/<timestamp>
```

Check specifically that the whole body is inside the frame at this distance
before walking away.

## Batch 4 — repairs

Any pose whose masks were wrong gets its own session and its own extraction. No
other pose is disturbed.

## The pose, once more

| Pose | Body |
| --- | --- |
| `idle` | upright, feet together, arms hanging at your sides |
| `arms_out` | arms straight out sideways at shoulder height, palms down, feet together |
| `arms_up` | both arms straight overhead, feet together |
| `crouch` | deep squat, thighs near horizontal, torso upright, feet shoulder-width |

Change one thing per class: the arms, or the height. Feet stay together in the
three standing poses so the only silhouette difference is the arms.

## Checking you are finished

```bash
uv run python -m totbb.probe --frames 5     # sanity: camera still healthy
python3 -c "import csv; rows=list(csv.DictReader(open('captures/manifest.csv'))); print(len(rows), 'masks')"
```

Then, if you want the numbers the split expects:

```bash
uv run pytest -q
```

Expect roughly 800 masks: four poses, two distances, about 100 each.
