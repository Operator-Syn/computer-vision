<!-- Generated from notebooks/01-method.ipynb. Edit the notebook, not this file. -->

# The replay demo

The demo plays held-out frames through a saved model and shows what it predicts. Its
purpose is to make a result visible, not to produce one: every number it displays comes
from frames the model never trained on, and the demo refuses to start when it cannot
prove that.

## Running it

```bash
PYTHONPATH=src .venv/bin/python -m totbb.inference.demo replay \
  --run-dir runs/single-split/<name> \
  --manifest captures/manifest.csv
```

The run directory must hold the `model.pt` and `run.json` that one training run wrote.
The manifest must be the one those frames came from. With a window open, the keys are:

- `q` quits.
- space pauses and resumes.
- `n` moves to the next frame, which is how I step through a frame while paused.

The other options:

- `--count 24` plays at most that many frames. The default is 24, because a demo should
  be short.
- `--fps 3` sets the playback rate.
- `--smooth K` averages the last K frames for the smoothed line drawn under the raw
  prediction. The default is 1, which is no smoothing and no line. On a replay the
  frames cycle through the poses, so I leave it off; a window of five is what I use for
  a live stream, where consecutive frames hold one pose.
- `--record out.mp4` writes the same frames to a video file.
- `--no-window` draws and records without opening a window. I use it when no display is
  available, and it is how the tests run the demo.

For each frame the window shows the silhouette large, the true pose, the raw predicted
pose with its confidence, a green circle and the word RIGHT or a red circle and the
word WRONG, and the running accuracy. With `--smooth K` it also shows the label after
averaging the last K frames. The running accuracy counts raw predictions only.
Smoothing exists to stop the label flickering on a live stream; if the accuracy counted
the smoothed label it would hide the single-frame mistakes the demo is meant to show.

## What the honesty check protects against

A demo replayed over training frames would look excellent and mean nothing. The model
has already seen those frames, so every correct answer would be evidence of memory, not
of recognition.

Before the first frame is drawn, `replay` rebuilds the test half of the single group
split from the manifest: whole near-duplicate groups are held out, the same way the
training command holds them out. It then scores the loaded model on every rebuilt frame
and compares three things with the run record:

1. The number of frames must equal the sum of the confusion matrix in `run.json`.
2. The number correct must agree with the recorded test accuracy to within two frames.
3. The sixteen cells of the re-scored confusion matrix must agree with the recorded one,
   counted as a total difference, to within four cells.

Two frames of slack is deliberate. Inference on a different device can flip one call
whose scores are nearly tied, and that is not evidence that the frames are wrong. One
frame that flips moves two cells of the matrix, so the cell budget is twice the frame
budget and allows the same two frames. A model scored on a different partition misses
by very much more than that.

When a comparison fails, the command prints that the model and the frames do not
belong together and exits non-zero without drawing or writing anything. A cross-
validation fold fails this check by construction: its held-out frames are one fold's
groups, not the single split's test groups, so its record cannot describe the frames
that replay rebuilds.

A run now writes a split record beside its run record. It names the split mode, the
seed, the purge setting, the manifest the dataset was read from and a hash of that
file's contents, and it counts the frames in each set the model trained on. When that
record is present, the replay requires the same group split with no purge, the same
manifest bytes and the same test frame count, and it refuses a mismatch before it loads
any weights, naming the field that disagreed and both values.

A run made before the split record existed still replays. Nothing in it names the split,
so an older run is checked by the frame count, the re-scored accuracy and the sixteen
cells of the recorded confusion matrix. On the final single-split model the re-score
reproduced all sixteen cells exactly, and a model scored on another partition would have
to reproduce them to within four cells. The record closes the remaining gap: a run that
names its split is checked against it directly.

A run that carries a split record naming another mode or a purge is refused on that
record, before any weights are loaded. An older run has no record to read, so it is
refused only when its frame count, its re-scored accuracy or the sixteen cells of its
recorded confusion matrix disagrees; a model scored on another partition of the same
size would still have to reproduce all sixteen cells to within four cells.

## What the displayed confidence is not

The confidence is the softmax value of the winning class. It has not been calibrated, so
it orders the classes for one frame but it is not a measured probability that the label
is right. The demo shows it because a label without its confidence hides how close a
call was. The accuracy line is the only number in the window that can be compared with a
reported result.

## What I checked on the real model

I ran the replay on the final single-split model. The held-out check accepted it and the viewer wrote a
60-frame video. I then pointed the same command at a model from one cross-validation fold: it exited with
status 1, said that the run was scored on 822 frames while the rebuilt split holds 447, and wrote no video.

Smoothing is off in a replay, and the ordering is the reason. The replay cycles through the four poses so a short
recording shows all of them, so the frames a window would average belong to different poses, and a smoothed
confidence over them would read low while the raw prediction is certain. Smoothing is meant for a live stream,
where consecutive frames hold one pose, so it is a choice I make with `--smooth K` rather than a default.
