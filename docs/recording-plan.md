# Recording plan

Two sittings in batches, with a check after every batch. Nothing here assumes you
get it right the first time: each batch is small, each ends with a look at the
output, and a bad take is reshot alone rather than triggering a restart.

Total standing time is about two minutes across both sittings. The elapsed time is
longer because of the checks, and the checks are the point.

## Why batches

A clip is cheap and independent. Extraction is offline and re-runnable. So the
work splits into units that can each fail on their own:

| Batch | What it covers | Cost if it goes wrong |
| --- | --- | --- |
| 0 | Room and camera setup | nothing recorded yet |
| 1 | One pilot take | 10 seconds to reshoot |
| 2 | Four poses, sitting 1 | one pose reshoots alone |
| 3 | Four poses, sitting 2 | one pose reshoots alone |
| 4 | Repairs, as needed | only the broken take |

Never record two batches before looking at the output of the first. The pilot
exists to catch framing, lighting and threshold problems while the price is one
clip.

## Batch 0 — setup, no recording

1. Clear a plain wall. No window in or near the frame, ceiling fan off, nothing
   that moves behind you.
2. Camera on something rigid at 1.1–1.2 m, pointing square at the wall.
3. Pick one set of clothes and wear it for **both** sittings. The person and the
   clothes are the two things held constant; everything else may drift.
4. Stand where your whole body is inside the frame with a hand's width to spare
   above your head and below your feet. No measuring, no marks on the floor.
5. Check it with the preview:

```bash
uv run python -m totbb.live
```

If your feet are clipped, step back. Press `q`.

## Batch 1 — the pilot take

One pose, checked before anything else is recorded.

```bash
uv run python -m totbb.clip --participant p1 --poses idle
```

Step out of frame for the calibration, then stand at your position, press `space`,
wait for the countdown, and hold `idle` for seven seconds. Press `q`.

Now extract it and look:

```bash
uv run python -m totbb.extract --session captures/sessions/p1/<timestamp>
```

Open a few files in `captures/p1/idle/`. What you are checking, in order:

- The body is solid white on black, with no grey.
- The outline follows your edges, including your feet.
- Nothing from the background is attached to you.
- The frame is not clipped at the top or bottom.

If any of those fail, delete that session directory and record it again after
fixing the cause — step back slightly, change the threshold with `--threshold`,
drop the first frames with `--skip 10`. This is the cheap moment to be fussy.

## Batch 2 — sitting 1, four poses

```bash
uv run python -m totbb.clip --participant p1 --poses idle,arms_out,arms_up,crouch
```

Four takes, about seven seconds each. Extract, then check the counts:

```bash
uv run python -m totbb.extract --session captures/sessions/p1/<timestamp>
```

Each pose should report close to 100 masks. A pose reporting far fewer, or `0`,
means that take is wrong — reshooting one pose is a separate short session:

```bash
uv run python -m totbb.clip --participant p1 --poses arms_up
```

Re-extracting that session merges into the same output tree; earlier rows for the
same pose are replaced, not duplicated.

## Batch 3 — sitting 2, the held-out set

Another day, or the same day in another room if the light comes from elsewhere.
Same person, same clothes, same four poses, same framing rule. Nothing else has to
match — that drift is what the held-out set is measuring.

```bash
uv run python -m totbb.clip --participant p1
uv run python -m totbb.extract --session captures/sessions/p1/<timestamp>
```

The split holds out the newest session, so this one must be recorded **after**
sitting 1. If you ever record them the other way round, pass the session id
explicitly when splitting.

Check the whole body is inside the frame before walking away.

## Batch 4 — repairs

Any pose whose masks were wrong gets its own session and its own extraction. No
other pose is disturbed. A repair recorded on a third date counts as its own
session; re-extract it and let the split hold out the newest, or name the session
you want held out.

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

Expect roughly 800 masks: four poses, two sittings, about 100 each. A single
sitting is not enough to split, and `totbb.dataset.split` will say so rather than
quietly producing a leaky frame-level split.
