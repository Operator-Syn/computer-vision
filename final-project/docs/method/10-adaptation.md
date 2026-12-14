<!-- Generated from notebooks/01-method.ipynb. Edit the notebook, not this file. -->

# Adaptation cost

The network and the four hand-made descriptors are trained without any frame from the
held-out groups. This step asks the next question: if some of those held-out frames did
come with labels, how many would it take before the model recognises the new groups?

I draw N frames from an adaptation pool, fit on them, and score the result on a set the
draw never touches. The size N goes from zero (the model as it is) to the whole pool, and
each size is run at several draws. The output is one accuracy and one macro-F1 for every
(N, draw), and a mean and spread for every N. The same draw is used for the network and
for the four descriptors, so the two curves can be read side by side.

Nothing in this document is an accuracy result. The numbers are produced after the
recipe is fixed, and the test half is scored once, at the end.

## The split this step reads

The single group split puts whole near-duplicate groups in one of four sets: the training
frames, the validation frames, an adaptation pool of 527 frames from held-out groups, and
a test half of 447 frames from the other held-out groups. No group appears in two sets.
Both halves are drawn from groups the network never trained on, and the split is rebuilt
from the manifest each time rather than stored, so the sweep and the training command
agree on what is held out.

The scored set is the validation half by default, because every setting in this project
was chosen on it and its frames are already spent. The test half is behind `--on test`
and I score it once, after the recipe is fixed. A curve tuned on the test half would be a
second validation set, and the final number would no longer be an estimate of anything.

The draw never reads the validation half, the test half, or the training frames. It reads
only the pool.

## The draw

For a draw seed d:

1. Sort the pool by mask path.
2. Shuffle that list with a generator seeded by d.
3. Take the first N frames.

The adaptation set of size N is therefore a prefix of one permutation. The path sort is
what makes the shuffle reproducible: a shuffle is defined on a list, and the manifest's
order is not part of the experiment.

Because every size takes a prefix of the same permutation, the N=10 set is inside the
N=20 set of the same draw. A curve read down one draw moves for one reason, the frames
added, rather than also changing which frames were sampled at every size. That is the
point of the nesting: a small draw is noisy, and most of the noise would otherwise be the
identity of the sample rather than its size.

Two sizes do not need draws. N=0 is the base model, unchanged. N equal to the pool size is
the same set for every seed, so it runs once. Every other size runs all ten draws by
default.

A small draw can miss a pose entirely. With four classes, five frames may hold two of
them. That is allowed, and it is part of what the curve shows: below a certain number of
labels the sweep stops being able to represent the classes at all. The per-class counts
of every draw are written into the record, so a low point can be read next to the classes
it actually contained.

The default sizes are 0, 5, 10, 20, 40, 80, 160, 320 and 527, and the default is ten
draws (seeds 0 to 9). Both are command-line options. The last default value is the pool
size of this split; on another manifest the size has to be passed explicitly, because the
command refuses a size the pool cannot supply rather than silently shrinking it.

## The descriptors

For each of the four descriptors, the scored frames take the pose of their nearest
template, and the template list is the training frames plus the N drawn frames. Accuracy
and macro-F1 come from the confusion matrix, as in the single-split descriptor run.

The distance matrix between the scored frames and the training frames does not depend on
N, so it is computed once per descriptor and reused for every cell. Only the columns for
the drawn frames are added per cell. The concatenated order is training templates first,
then the drawn frames, so an exact distance tie is broken the same way as in the
descriptor baseline: the earlier template wins.

A test builds the same predictions by brute force from the concatenated template list and
compares the confusion matrices, so the incremental column computation cannot quietly
change the classifier.

## The network

The network curve needs a saved single-split run (`run.json` and `model.pt`). Before
anything is drawn or trained, the sweep rebuilds the test half of the group split from the
manifest, scores the loaded model on every rebuilt frame, and compares the frame count and
the number correct with the run record. The same check stands in front of the replay
viewer, and it refuses a model that was scored on a different partition. A run made with
the session split, or with a purge, does not match and is refused instead of adapted.

Each cell then:

1. Reloads the saved base weights. A cell never continues from the adapted weights of the
   previous cell, so every point on the curve is the base model plus N frames, nothing
   else.
2. Opens the classifier head and the last eight feature blocks. The rest of the backbone
   stays frozen.
3. Fine-tunes for a fixed number of epochs with Adam, a fixed learning rate, and the
   default augmentation, at a batch size of min(32, N).
4. Keeps the last epoch and scores the held-out set.

The command-line defaults are the untuned starting recipe: eight blocks, 10 epochs, a learning rate of 1e-4,
Adam, the default augmentation dose, and the classifier head trained. I did not tune them on the real
validation half while building the harness, because a sweep whose recipe was chosen on the same frames cannot
then use those frames to judge the recipe. I chose the recipe afterwards, on the validation half only
(`scripts/adapt_select.sh`, twelve recipes in two rounds), and scored the test half once for two recipes fixed
beforehand (`scripts/adapt_final.sh`): the validation winner, with a rate of 1e-5 and one block open, and the
defaults above for comparison.

There is no validation split inside a cell. A few dozen frames cannot supply one, and
selecting a checkpoint on ten frames would be selecting noise. The last epoch is kept for
every cell, which makes the recipe identical across N and the curve a statement about the
data rather than about a stopping rule.

Batch-norm layers stay in evaluation mode during adaptation, and that needs its own
paragraph because it is a real choice with a cost. A batch-normalisation layer has two
jobs: normalise activations inside a training step, and carry the running statistics the
model is scored with. With five frames in a batch, the batch statistics swing with which
frames landed in the step, while the score that matters is taken over the whole held-out
set using the running statistics. Freezing both at the base run's values keeps the
normalisation the trained model expects and stops a cell's score depending on the order of
two or three frames. The cost is that a genuine change in the input statistics is not
absorbed by the normalisation. With binary masks that were already cropped, centred and
scaled by ingestion, that cost is small, and it is the same judgement the base recipe made
when it froze the early blocks.

The seed is fixed per cell (the draw seed), so a run is repeatable in its random draws for
the batch order and the augmentation. Deterministic kernels are not forced: two runs may
still differ slightly, which is why every size is repeated over draws and reported with a
spread rather than as one number.

## The record

Both subcommands write `curve.json` into the result directory. The `--out` default is
`runs/adaptation/descriptors` or `runs/adaptation/cnn`, and a directory placed directly in
`runs/` is refused, because `runs/` holds experiment folders and their results sit one
level below.

The record holds:

- `settings`: the subcommand, the manifest, which half was scored, the pool and scored
  frame counts, the sizes and the number of draws.
- `base_run` (network only): the run directory and the accuracy its record holds.
- `methods`: one entry per descriptor, or the single network entry, each with the recipe,
  its per-(N, draw) runs and the summary.
- Each run: N, the draw seed, the number of adaptation frames, the per-class counts of
  the drawn set, accuracy, macro-F1 and the confusion matrix.
- Each summary row: N, the number of draws, the mean accuracy and macro-F1, and their
  sample standard deviations. A size that ran once reports a spread of zero, which says
  there was one cell, not that a rerun would repeat.

The command also prints the table: N, the number of draws, mean accuracy with its
standard deviation, and mean macro-F1 with its standard deviation.

## Running it

From the repository root:

```bash
python -m totbb.training.adapt descriptors
python -m totbb.training.adapt descriptors --descriptor raw_iou --on validation
python -m totbb.training.adapt cnn --base-run runs/single-split/<name>
```

The first runs all four descriptors on the validation half; the second runs one of them;
the third fine-tunes a saved single-split run. The network command refuses a base run
whose own test score cannot be reproduced on the frames this manifest holds out.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--manifest` | `captures/manifest.csv` | manifest of the stored masks |
| `--out` | `runs/adaptation/<subcommand>` | result directory for `curve.json` |
| `--n` | `0 5 10 20 40 80 160 320 527` | adaptation-set sizes |
| `--draws` | 10 | draws per size, seeds 0 to 9 |
| `--on` | `validation` | scored half: `validation` or `test` |
| `--descriptor` | `all` | `raw_iou`, `aligned_iou`, `hu`, `turning_dtw` or `all` |
| `--points` | 32 | turning-angle samples |
| `--band` | 1 | Sakoe-Chiba radius, in samples |
| `--scale` | 40 | square root of the normalised area, in pixels |
| `--base-run` | required for `cnn` | directory with `run.json` and `model.pt` |
| `--unfreeze-blocks` | 8 | trailing feature blocks opened for adaptation |
| `--epochs` | 10 | fine-tuning epochs in one cell |
| `--lr` | 1e-4 | Adam learning rate in one cell |
| `--batch-size` | min(32, N) | samples per step |
| `--device` | `cpu` | compute device |

The descriptor sweep reads 767 scored frames against 3,059 training templates once per
descriptor, then adds one column set per draw. The network sweep runs one fine-tune per
cell, so its cost is the number of cells (72 by default: one at N=0, ten at each
intermediate size, one at the pool size) times the epoch budget.

## Results

The recipe selection on the validation half, the choice of the two recipes and the curves on the test half are
in `docs/course/02-progress.md`, section 2, "Baseline and adaptation". The test half was scored once for each
recipe, with both recipes fixed first.
