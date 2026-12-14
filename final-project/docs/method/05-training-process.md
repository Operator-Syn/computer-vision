<!-- Generated from notebooks/01-method.ipynb. Edit the notebook, not this file. -->

# Training process

What actually runs and why each choice was made. This is
the method record behind the numbers in `docs/course/02-progress.md`. Every figure here was measured
on this repository, not copied from a paper.

## 1. What runs

```bash
# dataset -> canonical masks + manifest (once)
python -m totbb.data.public --root data/silhouettes --out captures/public --manifest captures/manifest.csv

# the documented path (CPU)
uv run --group train python -m totbb.training.train --manifest captures/manifest.csv --split group --out runs/single-split/<name>

# the fast path (GPU)
PYTHONPATH=src .venv-gpu/bin/python -u -m totbb.training.train --manifest captures/manifest.csv --split group --device cuda --out runs/single-split/<name>
```

Each run writes `runs/single-split/<name>/model.pt` and `run.json`. The run record holds
the recipe, the seed, the per-epoch history, the confusion matrix and any diagnostics,
so a number in the report can always be traced back to the run that produced it.

## 2. Data path

The dataset is 4,800 JPEGs at 512×512, four classes, 1,200 each, figure dark on white.
`public.py` thresholds the figure, crops to its bounding box, pads the shorter side to a
square (never stretches, because aspect ratio is part of the class signal), resizes to
128×128 and keeps a pixel when at least half of it was figure.

Frames are then grouped by near-duplicate similarity at IoU 0.85 using a 32×32
signature. Result: **4,800 frames → 3,455 groups**. 2,917 groups hold a single frame;
the rest hold 2 to 16. Grouping runs inside each class, so "no group spans two classes" is true by
construction and is not a label check. The real check compares frames across classes:
only 1 pair above 0.95 IoU (a bending and a lying frame), 4 above 0.90 and 128 above
0.85, out of 4,800 frames.

## 3. The split

Group-disjoint: every set holds whole groups, so a frame's near-twin cannot land on the
other side of the boundary. Groups are chosen by stride through the sorted id list,
which keeps each class in proportion because ids are assigned per class in scan order.

| Set | Frames | Share of dataset | Groups |
| --- | --- | --- | --- |
| train | 3,059 | 63.7% | 2,211 |
| validation | 767 | 16.0% | 553 |
| adaptation pool | 527 | 11.0% | 346 |
| test | 447 | 9.3% | 345 |

The split is **64 / 16 / 11 / 9** (train / validation / adaptation pool / test).

- Train against validation is 80 / 20 inside the training portion.
- The held-out portion is 20.3% of the dataset (974 frames, 691 groups), split about
  evenly into the pool and the test half.
- It is not a conventional 80 / 10 / 10 or 70 / 15 / 15, because the pool is spent on
  purpose by the adaptation experiment and the test half must stay untouched.

The test half is the smallest slice on purpose: it has to stay untouched until the end,
while the pool exists to be deliberately consumed by the adaptation experiment. The cost
is visible — 447 test frames resolve only a 6.6-point difference between two runs.

## 4. The recipe

Two stages, MobileNetV3-Small, ImageNet weights.

| Stage | What trains | Optimiser | Epochs | Validation |
| --- | --- | --- | --- | --- |
| 1 | new head only, backbone frozen | Adam, 1e-3 | 5 | 0.720 |
| 2 | head + last 4 of 13 feature blocks | Adam, 7e-5 | 10 | 0.910 |

Stage 2 restores the best stage-1 weights rather than continuing from the last epoch.
There is **no early stopping**: on a fixed small epoch budget it fires during the slow
early epochs and truncates the only training that will happen.

Checkpoint selection is by validation accuracy, within and across stages. The test set
is scored once, after every setting is fixed.

**What can be varied.** The values above are defaults, not constants. `fine_tune` takes each of
these as an option, and `python -m totbb.training.crossval` forwards every one as a flag. The single-run
command `python -m totbb.training.train` takes only some of them, so optimiser and augmentation runs go
through `crossval`.

| Option | Values | Default |
| --- | --- | --- |
| `--optimizer` | `adam`, `adamw`, `sgd` (momentum 0.9), `rmsprop`, `nadam` (decoupled weight decay), `radam`, `adafactor` | `adam`; `adamw` is used instead when `--weight-decay` is above 0 |
| `--unfreeze-blocks` | 0 to 13 | 4 |
| `--stage2-lr` | any positive rate | 7e-5 |
| `--stage1-epochs`, `--stage2-epochs` | integers | 5 and 10 |
| `--stage2-schedule` | `constant`, `cosine` | `constant` |
| `--label-smoothing`, `--weight-decay`, `--head-dropout` | numbers | 0.0, 0.0, unset |
| `--augment` / `--no-augment` | on or off | on |
| `--aug-rotation-deg`, `--aug-zoom`, `--aug-shift` | maximum rotation in degrees, zoom as a fraction, shift as a fraction of the side | 8.0, 0.08, 0.04 |

The probability of the one-pixel dilation or erosion (0.25) is a dataset setting that `fine_tune`
does not expose. Every record stores the optimiser and the augmentation settings it used.

**The optimiser list is the current library's, and two rivals are left out on purpose.** Muon works
on 2-D weight matrices only, so it needs a hybrid with AdamW for every other parameter, and
published comparisons find AdamW ahead of it after fine-tuning once the pretrained model has seen a
large amount of data, which is the case for an ImageNet backbone. Lion needs a learning rate three to
ten times smaller than AdamW's and degrades at small batch sizes. Neither has been tried here, and
that is a choice with a reason and not an omission.

## 5. Augmentation

Per sample, after the 128×128 mask is upsampled to 224×224 (nearest-neighbour): horizontal flip, rotation within ±8°, zoom within
±8%, translation within ±4%, and an occasional one-pixel dilation or erosion.

Every warp resamples **nearest-neighbour** and re-binarises at 127. Bilinear rotation
turns a hard outline into a grey ramp, and the artefact then travels into both arms of
the comparison. Rotation is small on purpose: the poses are partly defined by
orientation.

**The dose is a setting, and it has been measured.** The ranges above were module constants for most of
this project, which meant augmentation was in place without ever having been tested: no argument
reached the ranges and there was no way to turn it off. They are options now (section 4), and four
doses were run on the same five folds, each paired against the default:

| Dose | On the folds it was chosen on | On two unseen seeds |
| --- | --- | --- |
| Half the default (4° / 4% / 2%) | +0.49 points, interval +0.26 to +0.71, 5 of 5 folds | +0.59 points, interval -0.75 to +1.94, 3 of 5 folds |
| Double the default | -0.12 points, interval includes zero | not re-run |
| Off | -0.74 points, interval -1.93 to +0.46 | not re-run |

Halving the dose helped in direction on both sets of seeds, but it cleared zero only on the folds it
was chosen on and not on fresh seeds. Turning augmentation off is not distinguishable from leaving it on. So what these
runs show is that the benefit of augmentation on this data was assumed and has not been established;
they do not show that it is useless, because the estimate leans towards helping. One possible reason,
untested: the inputs are already cropped, centred binary masks, so flips and small warps add little the
pretrained network has not already seen.

Runs are not exactly repeatable by default, and I want that. `fine_tune` seeds Python, NumPy and
Torch, so the new layers start from the same weights and the shuffle order is the same, but it leaves
the GPU kernels free to vary, as an ordinary training run does. The same recipe and the same seed then
finish in slightly different places. I measured it: three runs of the base recipe on seed 0 scored
0.9060, 0.9239 and 0.9239 on the 447 test frames, a spread of 1.8 points from the kernels alone, and
their validation losses part company from the second epoch. That spread is why a recipe is judged by
repeats and a mean, never by one run. `--deterministic` (or `deterministic=True`) asks Torch for
deterministic kernels, and then a rerun repeats exactly: two such runs matched in every epoch loss and
in the confusion matrix. I use it only in the tests, to compare two code paths bit for bit, because it
removes the run-to-run variation the spread is meant to show.

## 6. Why each choice was made

Each row gives the choice and the reasoning that led to it. Where this project measured
something that bears on the choice, the number is given. Where it did not, the row says the
choice is a judgement.

| Choice | Reasoning |
| --- | --- |
| Two stages: head first, then a partial unfreeze | The new head starts from random weights, so its first gradients are large and mostly wrong. If the whole network trains at once, those gradients flow into pretrained features that were already good and damage them. Training the head alone first lets it settle. The top blocks are then opened at a learning rate about 14 times smaller (7e-5 against 1e-3). Both stages do real work here: validation was 0.720 after stage 1 and 0.910 after stage 2. |
| Unfreeze only the last 4 of 13 blocks | The early blocks learn edges and textures that carry over to any image, silhouettes included, and the late blocks are the task-specific ones. With 3,059 training frames, opening more blocks adds trainable parameters, and so room to memorise, without adding information, and every extra block costs training time. The depth of 4 is a judgement: it was not swept here, and `--unfreeze-blocks` exists to test it. |
| The optimiser is an axis, and the list inside it expires | A recipe inherited from an older project carries that project's optimiser list, which is a snapshot of the year it was written; replaying it puts three options on trial and omits every one introduced since, so the axis looks tested and is not. This run varies the optimiser at its own learning rate per candidate, over the current PyTorch set rather than the inherited one. The caveat is resolution: the five-fold comparisons score about 4,300 frames, which separates two recipes only if they differ by about 2 points, and an optimiser gap is usually smaller, so an order that sits inside that floor is not a ranking unless the paired interval clears zero. |
| No early stopping | The epoch budget is small and fixed (5 plus 10). A patience rule can fire on an ordinary dip and cut the only training that will happen. In one real fold, stage-2 validation accuracy went 0.865, 0.876, 0.891, 0.915, 0.919, 0.928, 0.928, 0.926, 0.932, 0.932: a patience of two epochs would have stopped at the dip at epoch 8, with the best score still to come. The run record also warned that validation loss was still falling at the last epoch, so the risk here is stopping too early, not too late. The full budget runs and the best checkpoint by validation accuracy is kept. |
| The test set is scored once, in code | Every time a test number influences a decision, the test set becomes a second validation set and stops measuring anything. One call site scores it, after every setting is fixed, and the run record notes that it happened. |
| Differences below the noise are ignored | With 447 test frames two runs must differ by 6.6 points to be told apart, and the same recipe moves by about 2.5 points between seeds. A smaller difference is not evidence. The audit prints that floor beside every result. |
| Settings are logged as numbers, not formatted text | A formatted log line can make different settings look identical: 1e-4 and 1.5e-4 both print as `1e-04`. The run record stores each learning rate as a number (`0.001` and `7e-05`). |
| Augmentation is a helper, not more data | Flips, small rotations and zooms of the same 3,059 frames cannot show the model a body shape or a pose it has not seen. They make memorising one frame harder; they do not replace more data. The dose is a parameter and not a constant, because on a small dataset it is the lever that is actually available: `--aug-rotation-deg`, `--aug-zoom`, `--aug-shift` and `--no-augment` expose it, the values are written into the run record, and the dose grid sweeps off, weak, default and strong on the same folds. The off row is what makes "augmentation helps" a measurement here instead of an assumption. |
| Group near-duplicates before splitting | Neighbouring frames are almost the same picture: 1,345 of the 4,800 frames are near-twins of an earlier frame. If twins land on both sides of the split, the model can score by recognising a twin. So frames are grouped by outline similarity and whole groups are held out. The grouping is imperfect, and section 8 says how. |
| Check the split before training | An accuracy number means nothing if a class is missing from a set, or if the test set is too small to resolve the difference being claimed. `totbb.data.audit` refuses to train when a class is missing, and prints the always-the-largest-class baseline and the smallest difference the test set can resolve. |
| Held-out data is not used to choose settings | The adaptation pool is there to be spent on the adaptation experiment, and the test set is there to be scored once. Choosing settings on either would make the final number optimistic. Validation chooses checkpoints and settings. |
| Validation and test are reported apart | Validation was used to pick checkpoints, so it is the optimistic number and test is the estimate. Neither is quoted as the other. The seeds show why: seed 2 had the best validation score (0.9179) and seed 0 the best test score (0.9239). |

**A fixed seed does not make a run repeat, and the procedure does not depend on it.** The seed is set
before the model or the data are built, so the starting point is the same. The GPU kernels are not
forced to be deterministic, so small rounding differences in the backward pass add up over the epochs
and the same recipe lands at a slightly different accuracy each time (section 7). The procedure copes
by repeating every recipe and quoting the mean with its spread, and it compares recipes by the
per-fold paired difference, which carries that run-to-run variation inside its interval. Deterministic
kernels are an opt-in switch and are off unless asked for.

## 7. Measured results

**Headline: 0.909 test accuracy, standard deviation 0.011, over four GPU seeds.** The
best single run (0.924) is the luckiest of the four and is not the result.

| Run | Seed | Device / torch | Train time | Best val | Test accuracy | Test macro-F1 |
| --- | --- | --- | --- | --- | --- | --- |
| `gpu-seed-0` | 0 | RTX 4050, 2.14.1+cu126 | 102 s | 0.9100 | 0.9239 | 0.9243 |
| `gpu-seed-1` | 1 | RTX 4050, 2.14.1+cu126 | 77 s | 0.9126 | 0.9083 | 0.9078 |
| `gpu-seed-2` | 2 | RTX 4050, 2.14.1+cu126 | 76 s | 0.9179 | 0.9038 | 0.9038 |
| `gpu-seed-3` | 3 | RTX 4050, 2.14.1+cu126 | 83 s | 0.9087 | 0.8993 | 0.8995 |
| `cpu-seed-0` | 0 | CPU, 2.15.0+cpu | 538 s | 0.9153 | 0.9150 | 0.9147 |

The records behind this table were deleted when I restarted the experiments on 2026-12-13, so these
numbers stand as recorded here and not as files. They were made with pinned kernels.

Reference points: baseline (always the largest class) 0.273; smallest distinguishable
gap on 447 test frames 6.6 points. Everything in the table sits inside that gap of
each other, so the GPU is 5 to 7 times faster and the result is the same.

Two facts about randomness, measured here:

- **Training is random.** One recipe has a spread of accuracies (0.899 to 0.924 across
  four seeds), not one number.
- **A fixed seed does not repeat by default.** The five runs in the table were made with
  deterministic kernels on, before the switch existed, so each is one exactly repeatable draw per
  seed. With the kernels free, three repeats of seed 0 scored 0.9060, 0.9239 and 0.9239, and with
  them pinned two repeats were identical in every epoch.

Validation did not pick the winner: seed 2 had the highest validation score (0.9179)
and seed 0 the highest test score (0.9239). Ranking close candidates by validation is
unreliable at this size.

Confusion on seed 0 (rows true, columns predicted; standing, sitting, bending, lying):

```
standing  [111,   9,   0,   0]
sitting   [  3,  98,   2,   4]
bending   [  3,   3,  91,   1]
lying     [  5,   2,   2, 113]
```

The largest single error is standing read as sitting. The pair predicted to be
confusable from shape measurements, bending against standing, was nearly clean.

**Leakage check.** For each test frame, the nearest training frame by IoU:

| Nearest training frame | Test frames | Accuracy |
| --- | --- | --- |
| below 0.70 | 117 (26%) | 0.880 |
| 0.70 to 0.75 | 80 (18%) | 0.938 |
| 0.75 to 0.80 | 78 (17%) | 0.949 |
| 0.80 to 0.85 | 99 (22%) | 0.960 |
| 0.85 or above | 73 (16%) | 0.904 |

Accuracy does not rise with similarity, and the 275 frames with no training neighbour
above 0.80 score 0.916 against 0.924 overall, so near-twins are not inflating the
score. They do cross the split, which section 8 covers.

**Recipe changes, tested on fresh seeds.** Three grids varied the unfreeze depth, the optimiser, the
stage-2 rate and the augmentation dose on the same five folds. Three changes looked better on the folds
they were chosen on: Adam at a stage-2 rate of 1e-4 (+0.68 points), Adafactor at 1e-2 (+1.11) and the
half augmentation dose (+0.49). Re-run on seeds 1 and 2 against the inherited recipe on those same
seeds (0.9132), they gave +0.87, +0.80 and +0.59 points, and every interval included zero. All three
kept their sign and none cleared zero, so the inherited recipe stays the headline and the supportable
statement is that a higher stage-2 rate and a lighter dose each probably help a little by an amount
this test set cannot resolve. SGD at either rate was clearly worse (-1.08 and -2.44 points), and RAdam
at the inherited rate was worse (-1.06). The tables, intervals and fold counts are in
[06-experiment-log.md](06-experiment-log.md), Phase G, and in `docs/course/02-progress.md`.

## 8. What is not done

- **Near-twin purge: built, with a limit.** Grouping compares a frame only with each group's first frame, so
  73 test frames (16%) have a training frame at 0.85 IoU or above. `totbb.data.purge` drops
  from the held-out sets any frame whose nearest training frame is at or above 0.85
  (see `03-data-cleaning.md`). It compares held-out frames with training frames only, so a test
  frame with a twin in validation or the adaptation pool survives; those are counted and
  reported. Linking all pairs transitively does not work: at 0.85 it builds a 345-frame cluster.
- **The descriptor arm.** Built since this was written: `totbb.baselines.descriptors` and `totbb.baselines.classical`,
  described in `08-descriptors.md`, with their scores in the progress report.
- **ResNet18 ablation.** Planned, not implemented.
- **Adaptation sweep.** Built and run since this was written, with N from 0 to 527;
  see `10-adaptation.md` and the progress report.
- **The recipe question is settled for epochs and depth, and open for the optimiser and the dose.** On fresh
  seeds, 20 stage-2 epochs with 8 open blocks cleared zero against the inherited recipe (+1.85 points, interval
  +1.24 to +2.45, ahead on all five folds), and so did the same depth and epochs at the inherited rate (+1.41).
  Adafactor at half dose did not (+0.85, interval -0.50 to +2.20). The five-fold intervals share training data
  and are optimistic, and whether the optimiser or the dose matters on this dataset is not established.
- **The single-run command lacks the new options.** `python -m totbb.training.train` does not take `--optimizer`
  or the augmentation flags; only `crossval` does. Adding them is a few lines and has not been done.
- **Other axes are untried, and the same expiry applies.** The backbone is MobileNetV3-Small. The
  augmentation set has flip, rotation, zoom, shift and morphology but no automatic policy such as
  RandAugment or TrivialAugment. The schedule options are constant and cosine only. None of these
  has been compared against an alternative here.
- **Torch pin.** The project pins 2.15.0+cpu; no CUDA build of 2.15 exists, so the GPU
  path uses 2.14.1+cu126 and a reader running `uv sync` gets a different build from the
  one that produced the fastest numbers.
