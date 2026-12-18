# CSC173 Deep Computer Vision Project Progress Report
**Student:** John-Ronan Beira, 2023-0638  
**Date:** 2026-12-15  
**Repository:** https://github.com/Operator-Syn/computer-vision

## Current status

**What this report rests on, and what changed after I first wrote it.** Every accuracy in section 2 above
"The rerun" comes from runs I made with the GPU kernels pinned deterministic, so each seed repeated exactly. That is
not how the procedure I am following behaves: its runs differ from one to the next, and the spread is the
result. I changed the trainer so the kernels are free by default (three repeats of one recipe and one seed
then scored 0.9060, 0.9239 and 0.9239), and when I restarted the experiments I deleted every earlier run
record, 210 runs. The tables below therefore stand as the earlier measurement, with no raw files behind
them, and a rerun will land near them and not on them. I have since rerun the recipe search from
scratch, 24 recipes on three seeds each with the kernels free, and confirmed its leaders on seeds the
search never used (section 2, "The rerun"). Those results replace the earlier recipe comparisons as the
evidence for which recipe to use, and the earlier tables stay as a record of the first measurement. The
comparison the project is named for, the four hand-crafted descriptors against the network, and the
adaptation sweep are in section 2, "Baseline and adaptation".

| Milestone | Status | Notes |
|-----------|--------|-------|
| Pipeline and training tooling | Complete | Ingestion, group split, two-stage trainer, split audit, mask-safe augmentation, near-twin purge, group 5-fold, resumable sweeps and a cached input pipeline, an enforced `runs/` layout, and the whole repository passes `ruff` and `basedpyright` |
| Dataset Preparation | Complete | 4,800 public frames ingested, grouped and split |
| Initial Training | Complete | Four GPU seeds and one CPU run on the single split: 0.909 mean, sd 0.011. Made with pinned kernels; the run records have since been deleted |
| Baseline Evaluation | Complete | The four hand-crafted descriptors, scored once on the same five group folds and the same purge as the network: raw pixel IoU 0.8880, centroid-aligned IoU 0.8891, turning-angle DTW 0.7119, Hu moments 0.5249. The network is ahead of every one on all five folds (section 2, "Baseline and adaptation") |
| Model Fine-tuning | Complete | The rerun crossed epochs, unfreeze depth, optimiser and augmentation dose over 24 recipes on three seeds with the kernels free. Twenty stage-2 epochs and eight open blocks lead; on seeds 3 and 4, which the search never used, the leading recipe scored 0.9364 against 0.9180 for the inherited recipe, ahead on all five folds (+1.85 points, interval +1.24 to +2.45). The optimiser and the augmentation dose do not separate. The earlier one-factor-at-a-time comparisons are kept below as the first measurement |
| Adaptation sweep | Complete | Fine-tuning on N frames from the 527-frame pool, N from 0 to 527, scored once on the 447 test frames. Adapting the usual way (rate 1e-4, eight blocks) lowers accuracy at every N; adapting gently stays within 0.7 points of the unadapted model, which is inside what this test half can resolve. The descriptors barely move (section 2, "Baseline and adaptation") |

## 1. Dataset progress

The dataset is "Silhouettes for Human Posture Recognition", IEEE DataPort, DOI
10.21227/9c9b-3j44, licensed CC BY 4.0. It is also mirrored on Kaggle as
`mexwell/silhouettes-for-human-posture-recognition`. It has four classes of 1,200
frames each: standing, sitting, bending and lying. The figure is dark on a white
background.

- **Total images:** 4,800 ingested at 512 by 512 and reduced to 128 by 128 masks.
- **Preprocessing applied:** threshold the figure as dark, crop to its bounding box, pad to a square, resize to 128 by 128, and keep a pixel when at least half of it was figure. The figure is padded and never stretched, because aspect ratio is part of the class signal.
- **Groups:** frames are grouped by near-duplicate similarity at IoU 0.85 on a 32 by 32 signature. The 4,800 frames fall into 3,455 groups: standing 749, sitting 884, bending 754 and lying 1,068. At IoU 0.80 most sampled frames are still in their own group, so the dataset is varied and not one silhouette duplicated. Frames per group average between 1.3 and 1.5.
- **Split:** group-disjoint, by `split_groups` in `src/totbb/data/dataset.py`. 20% of groups are held out, and that set is divided into an adaptation pool and a test half. Validation is 20% of the remaining groups, chosen by the same stride so each class stays in proportion.

| Set | Frames | Share of dataset | Groups |
| --- | --- | --- | --- |
| Train | 3,059 | 64% | 2,211 |
| Validation | 767 | 16% | 553 |
| Adaptation pool | 527 | 11% | 346 |
| Test | 447 | 9% | 345 |

The split is **64 / 16 / 11 / 9**. Inside the training portion it is 80 / 20 (train
against validation); the held-out portion is 20% of the dataset, split about evenly
into the adaptation pool and the test half.

**What the held-out set can resolve.** Always predicting the largest class scores
0.273 on the test set, and that baseline is quoted beside every result. With 447
test frames, the smallest difference between two runs that can be told apart is
6.6 accuracy points. At the 0.273 baseline, the 95% interval on 447 test frames is 0.234 to 0.316. The 447 frames come from 345 groups, so the honest description is 345
held-out groups, not 447 independent samples.

**Limitations.** The dataset carries no subject and no session metadata, so the
held-out axis is a near-duplicate group and not a person. Generalisation to an
unseen body is untested and is not claimed. The project no longer records its
own data. The camera pipeline still exists and works, but it is not the data
source, and no result here is a webcam deployment accuracy.

**Sample data preview:** not yet produced.

**Other sources.** CAUCAFall was fetched and hash-verified. Its labels are YOLO
bounding boxes and not masks, so it cannot be used as a mask source and is not part
of the experiment. The earlier plan for synthetic silhouettes from Anny renders
depended on the single-participant design. It is not part of the current
experiment.

## 2. Training progress

The full method — data path, split arithmetic, both stages, augmentation, and the
reasoning behind each choice — is in [`05-training-process.md`](docs/method/05-training-process.md).
This section reports what those runs produced. How the work got here, including what
failed, what was retracted and what was measured and found wrong, is in
[`06-experiment-log.md`](docs/method/06-experiment-log.md). The run records these results came from no longer
exist (see the note at the top), and the run names below are the names they had.

**Recipe and why.** Stage 1 trains only a new head with the backbone
frozen (1e-3, 5 epochs); stage 2 unfreezes the last 4 of 13 feature blocks (7e-5, 10
epochs). Both stages select on validation accuracy and the test set is
scored once. The head starts from random weights, so it trains alone first to keep its large
early gradients away from pretrained features that are already good. Only the last blocks
are opened because the early ones are generic and, on 3,059 frames, every extra trainable
block adds room to memorise more than it adds information. There is no early stopping
because the epoch budget is small and fixed, and a patience rule can fire on an ordinary
dip and cut the only training that happens. The unfreeze depth is a judgement and was not
swept; the reasoning for each choice is in section 6 of the training-process document.

**Training curves.** The first run completed on 2026-12-13 and its per-epoch history is saved in
`runs/single-split/gpu-seed-0/run.json`; I did not draw a figure from it. The curve of the final
single-split model is drawn under "The rerun" below.

**Current metrics.** Four GPU runs on the same split and recipe, differing only in
the seed, plus one CPU run:

| Run | Seed | Torch | Train time | Best val | Test accuracy | Test macro-F1 |
|-----|------|-------|-----------|----------|---------------|---------------|
| `runs/single-split/gpu-seed-0` | 0 | 2.14.1+cu126 | 102 s | 0.9100 | 0.9239 | 0.9243 |
| `runs/single-split/gpu-seed-1` | 1 | 2.14.1+cu126 | 77 s | 0.9126 | 0.9083 | 0.9078 |
| `runs/single-split/gpu-seed-2` | 2 | 2.14.1+cu126 | 76 s | 0.9179 | 0.9038 | 0.9038 |
| `runs/single-split/gpu-seed-3` | 3 | 2.14.1+cu126 | 83 s | 0.9087 | 0.8993 | 0.8995 |
| `runs/single-split/cpu-seed-0` | 0 | 2.15.0+cpu | 538 s | 0.9153 | 0.9150 | 0.9147 |

**Result: 0.909 test accuracy, standard deviation 0.011, over four seeds** (range
0.899 to 0.924). Macro-F1 is 0.909 with the same spread. The best single run, 0.924,
was the luckiest of the four and is not the result.

How to read it:

- The baseline is 0.273 (always the largest class). The model is far above it.
- Two runs on 447 test frames must differ by 6.6 points to be told apart. The seed
  spread is 2.5 points, so seed-to-seed differences are noise, and so is the 0.9
  point gap between CPU and GPU.
- The best validation score did not pick the best test score: seed 2 had the highest
  validation (0.9179) and seed 0 the highest test (0.9239). At this size, choosing a
  checkpoint or a recipe on a half-point of validation is not reliable.
- Training is random, so one recipe has a spread of accuracies, not one number. These
  five runs used deterministic kernels, so each seed repeats exactly. With the kernels free, as
  they are by default now, three repeats of seed 0 scored 0.9060, 0.9239 and 0.9239: 1.8 points of
  spread from the same recipe and the same seed.
- The test set was scored once per run, after all settings were fixed.

**Where it fails.** The largest error is standing read as sitting (9 of 120 in the
seed-0 run). Frames whose outline is least like anything in training score lowest:
0.880 when the nearest training frame is below 0.70 IoU, against 0.916 over the 275
test frames with no training neighbour above 0.80. Twins crossing the split are not
what is lifting the score. They exist, though: 73 test frames (16%) have a training
frame at or above 0.85 IoU, because grouping compares a frame only with each group's
first frame. `totbb.data.purge` removes them (see `docs/method/03-data-cleaning.md`), and the 5-fold comparison below shows the effect on accuracy.

**Group 5-fold comparison of recipes.** One split of 447 test frames cannot tell two recipes apart unless they differ by 6.6 points, so every frame was scored once across five group-disjoint, class-balanced folds (960 test frames per fold, 240 per class; the smallest distinguishable gap falls to about 2 points). One seed per configuration, 15 epochs unless stated, near-twin purge at 0.85 IoU on the held-out sets, which leaves 4,127 of the 4,800 frames scored. Source: `runs/cv-*/cv.json`.

| Configuration | Accuracy | Difference from baseline, paired by fold | 95% interval of the difference | Folds better |
| --- | --- | --- | --- | --- |
| baseline | 0.9173 (sd across folds 0.013) | | | |
| 20 stage-2 epochs | 0.9245 | +0.72 points | -0.03 to +1.47 | 4 of 5 |
| all four together | 0.9212 | +0.39 points | +0.18 to +0.60 | 5 of 5 |
| head dropout 0.5 | 0.9196 | +0.23 points | -0.29 to +0.74 | 3 of 5 |
| label smoothing 0.1 | 0.9181 | +0.08 points | -0.46 to +0.63 | 3 of 5 |
| weight decay 0.01 | 0.9180 | +0.07 points | -0.10 to +0.24 | 3 of 5 |
| cosine schedule, 20 epochs | 0.9162 | -0.11 points | -1.05 to +0.82 | 2 of 5 |

"All four together" is 20 epochs, cosine schedule, label smoothing 0.1 and weight decay 0.01.

- **Regularisation barely moves anything.** Only the combined recipe has an interval that excludes zero, and its gain is 0.39 points. None of the single changes is distinguishable from the baseline. The clean train-to-validation gap is already small: 1.97 points for the baseline, so the model is not strongly overfit.
- **Training longer is the largest effect and is not conclusive.** Twenty epochs gains 0.72 points and wins 4 of 5 folds, but its interval reaches -0.03. Validation shows the same ordering (+0.53 points for 20 epochs, t = 2.49), so the two agree on direction, neither on proof.
- **The near-twin leak was not inflating the score.** The same baseline without the purge scores 0.9185 over all 4,800 frames, 0.12 points above the purged 0.9173. The two numbers are scored on different frames, so this is a consistency check and not a controlled comparison.
- **Limits.** The paired intervals treat the five folds as independent, but their training sets overlap, so they are optimistic. Six recipes were compared against one baseline, which raises the chance that one looks better by luck. The recipes were compared on the test folds, so the test number of whichever recipe is chosen is biased upward: so the sweep's own number for the baseline (0.917, seed 0) is not the headline. The confirmation below used fresh seeds, and the headline is the baseline's three-seed mean of 0.915.

**Throughput.** An epoch of 3,059 frames took 3.01 s, of which 2.09 s was the CPU preparing samples and 0.72 s was GPU work, run one after the other with the GPU near 10% utilisation. Four changes, all bit-identical to the old pipeline (checked against the previous trainer, on CUDA, and on a real GPU fold that reproduced its stored history, test metrics and checkpoint selection): a cache of decoded masks, normalisation on the GPU, a background prefetch thread, and shipping uint8 masks with the redundant float32 round trip removed. Measured by the committed script `scripts/profile_input_pipeline.py`, a prefetched epoch fell from about 3.1 s to about 1.2 s (2.5 to 2.7 times) and the data loader from 2.8 s to 0.36 s, with the GPU alone needing 0.83 to 0.86 s. An earlier session measured 3.01 s to 0.90 s (3.3 times) with the GPU alone at 0.64 s: the laptop GPU's clock state moves absolute times by about 30%, so each figure should be read beside that session's GPU-only time, and in both sessions the new pipeline sits 1.4 to 1.5 times above it. A real fold trained in 18.9 s instead of 68.5 s in the earlier session. The CPU is no longer the bottleneck. The augmentation itself was never the main cost, and more threads or processes did not help it. Full tables and the exactness evidence are in [`07-throughput.md`](docs/method/07-throughput.md); two estimates along the way were wrong and are corrected in the experiment log, section F.

**Confirmation on fresh seeds.** `scripts/cv_confirm.sh` ran the baseline, 20 epochs and the combined recipe on seeds 1 and 2, which the selection sweep never used, on the same five folds and the same purge. Each cell is the mean of the five fold accuracies; the difference column pairs the folds and averages the two seeds within a fold.

| Recipe | Seed 0 (the sweep) | Seed 1 | Seed 2 | Mean of three seeds | Difference from baseline, seeds 1 and 2 | 95% interval | Folds better |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.9173 | 0.9136 | 0.9128 | 0.9146 | | | |
| 20 stage-2 epochs | 0.9245 | 0.9197 | 0.9280 | 0.9241 | +1.06 points | -0.82 to +2.95 | 4 of 5 |
| all four together | 0.9212 | 0.9230 | 0.9237 | 0.9226 | +1.02 points | -0.58 to +2.61 | 4 of 5 |

- **The direction held on fresh seeds.** Twenty epochs beat the baseline in all three seeds (+0.72, +0.61 and +1.52 points), so the sweep's winner was not a seed-0 accident. Averaged over three seeds the gap is about one point.
- **It is still not proven.** On seeds 1 and 2 the paired interval runs from -0.82 to +2.95, because one fold (fold 3) moved by 2.5 and 5.0 points. With five folds and a spread that wide, no single comparison clears the noise.
- **The extra regularisers add nothing.** The combined recipe gains 1.02 points against 1.06 for 20 epochs alone. Whatever helps is the longer training; label smoothing, weight decay and the cosine schedule contribute nothing measurable.
- **What is reported.** The baseline recipe's 0.915 (mean over three seeds) is the headline. The 20-epoch recipe is reported beside it as about one point better, replicated in direction in three of three seeds and without a significant interval.

**The recipe's own axes, tested for the first time.** The first sweep held the unfreeze depth, the
optimiser and the stage-2 rate at inherited values and varied only the regularisers. A second grid
varied those three, on the same folds, with the inherited recipe reproduced exactly as its anchor
(0.9173):

| Recipe, against the inherited one | Difference | 95% interval | Folds better | Verdict |
| --- | --- | --- | --- | --- |
| Adam at 1e-4 | +0.68 points | +0.35 to +1.02 | 5 of 5 | distinguishable |
| Unfreeze 8 blocks | +0.84 points | -0.03 to +1.70 | 5 of 5 | not distinguishable |
| Unfreeze 13 blocks | +0.54 points | -0.08 to +1.15 | 4 of 5 | not distinguishable |
| RMSprop 1e-4 and 3e-4 | -0.11 and +0.60 points | both include zero | 3 and 4 of 5 | not distinguishable |
| SGD 1e-3 and 5e-4 | -1.08 and -2.44 points | both exclude zero | 0 of 5 | worse |

One axis mattered: stage 2 at 1e-4 beats 7e-5 by about two thirds of a point on every fold.

A second grid then tried the optimisers that the inherited list did not include:

| Recipe, against the inherited one | Difference | 95% interval | Folds better | Verdict |
| --- | --- | --- | --- | --- |
| Adafactor, stage 2 at 1e-2 | +1.11 points | +0.24 to +1.98 | 5 of 5 | distinguishable |
| Adafactor, stage 2 at 1e-3 | +0.76 points | +0.23 to +1.29 | 5 of 5 | distinguishable |
| NAdamW at 1e-4 and 7e-5 | +0.48 and +0.08 points | both include zero | 3 of 5 | not distinguishable |
| RAdam at 7e-5 | -1.06 points | -1.88 to -0.24 | 0 of 5 | worse |

Both winners raise the stage-2 learning rate and both recipes left at the inherited 7e-5 stay put, so
the two grids agree on one cause: the inherited rate is too low, and the optimiser is secondary to it.
Both were then re-run on seeds 1 and 2 with the inherited recipe as their anchor on those seeds
(0.9132):

| Candidate, against the anchor on unseen seeds | Difference | 95% interval | Folds better | Verdict |
| --- | --- | --- | --- | --- |
| Adam, stage 2 at 1e-4 | +0.87 points | -1.20 to +2.95 | 3 of 5 | not distinguishable |
| Adafactor, stage 2 at 1e-2 | +0.80 points | -0.55 to +2.15 | 4 of 5 | not distinguishable |

Neither correction survived. Adafactor's margin shrank from 1.11 points where it was selected to 0.80
on unseen seeds, and both intervals include zero. The direction held in both, and Adafactor still won
four of five folds, so the best statement the evidence supports is that the inherited stage-2 rate is
somewhat too low and that the size of the correction is not established. The anchor itself moved
between seed sets, 0.9173 against 0.9132, which is a reminder that the recipe's score is a draw too.

**Augmentation, measured for the first time.** Four doses on the same folds, against the dose every
earlier run used:

| Dose, against the default | Difference | 95% interval | Folds better | Verdict |
| --- | --- | --- | --- | --- |
| Half the default | +0.49 points | +0.26 to +0.71 | 5 of 5 | better, distinguishable |
| Double the default | -0.12 points | -0.80 to +0.57 | 3 of 5 | not distinguishable |
| Off | -0.74 points | -1.93 to +0.46 | 1 of 5 | not distinguishable |

The default dose is mildly too strong, and halving it is a cheap half point. On seeds the selection never touched the half dose gained 0.59 points, but its interval, -0.75 to +1.94, includes zero and it won three folds of five rather than all five, so it replicated in direction and not in size, like the recipe candidates. The last row is the one
worth stating plainly: with augmentation switched off the score falls 0.74 points, but the interval
includes zero, so **this experiment cannot show that augmentation helps on this data**. That is not
the same as showing it is useless — the estimate leans its way — and what it does establish is that the
benefit was previously assumed rather than measured. Deeper
unfreezing and the other optimisers do not separate from the inherited values on this data, and SGD
at either rate is clearly worse. The full table with the caveats is in the experiment log.

Every table in this section can be regenerated. The scripts that produced them, what each one runs and
how to read the result are listed in [`04-pipeline.md`](docs/method/04-pipeline.md), under "Sweep and grid
scripts", and the options they vary are in section 4 of [`05-training-process.md`](docs/method/05-training-process.md).

**Three caveats on that table.** The comparison was made on the test folds, so the winner was
selected on the frames it is quoted from and the +0.68 is biased upward. Folds share most of their
training data, so the intervals are optimistic. And seven recipes against one anchor means roughly
one looking good by chance is expected at 95%.

The reported metrics for this task are accuracy, macro-F1 and per-class recall, with a confusion matrix. Mean average precision does not apply: the model performs single-label classification on one silhouette, not object detection.

### The rerun

I reran the recipe search because the first one changed one factor at a time, ran on pinned kernels, and
has no raw records left. The new grid, `scripts/cv_crossed_grid.sh`, crosses four factors: stage-2
epochs (10 or 20), unfreeze depth (4 or 8 blocks), optimiser with its stage-2 rate (Adam at 7e-5, Adam at
1e-4, Adafactor at 1e-2) and augmentation dose (default or half). That is 24 recipes, each on the same
five group folds and on seeds 0, 1 and 2 with the kernels free: 15 runs per recipe, 360 runs, all of
which finished. It was launched from commit `0a790fc` and writes to `runs/crossed-grid/`. The table is a
snapshot of the finished grid, ranked by mean test accuracy over the 15 runs; "vs inherited" is the
difference from the inherited recipe in points.

| Rank | Stage-2 epochs | Blocks open | Optimiser and rate | Dose | Mean accuracy | Sd over runs | vs inherited |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 20 | 8 | Adam 1e-4 | full | 0.9350 | 0.0059 | +2.03 |
| 2 | 20 | 8 | Adafactor 1e-2 | half | 0.9335 | 0.0055 | +1.88 |
| 3 | 20 | 8 | Adam 7e-5 | full | 0.9327 | 0.0084 | +1.80 |
| 4 | 20 | 8 | Adafactor 1e-2 | full | 0.9318 | 0.0049 | +1.71 |
| 5 | 20 | 8 | Adam 1e-4 | half | 0.9306 | 0.0119 | +1.59 |
| 6 | 20 | 4 | Adafactor 1e-2 | half | 0.9304 | 0.0031 | +1.57 |
| 7 | 20 | 4 | Adafactor 1e-2 | full | 0.9301 | 0.0044 | +1.54 |
| 8 | 20 | 8 | Adam 7e-5 | half | 0.9300 | 0.0086 | +1.53 |
| 9 | 10 | 8 | Adafactor 1e-2 | half | 0.9296 | 0.0046 | +1.49 |
| 10 | 20 | 4 | Adam 1e-4 | full | 0.9293 | 0.0085 | +1.46 |
| 11 | 20 | 4 | Adam 1e-4 | half | 0.9274 | 0.0089 | +1.27 |
| 12 | 20 | 4 | Adam 7e-5 | full | 0.9271 | 0.0104 | +1.24 |
| 13 | 10 | 8 | Adam 1e-4 | full | 0.9270 | 0.0090 | +1.23 |
| 14 | 10 | 8 | Adam 1e-4 | half | 0.9264 | 0.0120 | +1.17 |
| 15 | 10 | 8 | Adam 7e-5 | half | 0.9258 | 0.0109 | +1.12 |
| 16 | 20 | 4 | Adam 7e-5 | half | 0.9257 | 0.0101 | +1.11 |
| 17 | 10 | 4 | Adam 1e-4 | half | 0.9246 | 0.0110 | +0.99 |
| 18 | 10 | 8 | Adam 7e-5 | full | 0.9243 | 0.0101 | +0.96 |
| 19 | 10 | 4 | Adafactor 1e-2 | full | 0.9240 | 0.0044 | +0.93 |
| 20 | 10 | 8 | Adafactor 1e-2 | full | 0.9233 | 0.0094 | +0.86 |
| 21 | 10 | 4 | Adam 1e-4 | full | 0.9225 | 0.0106 | +0.78 |
| 22 | 10 | 4 | Adafactor 1e-2 | half | 0.9224 | 0.0051 | +0.78 |
| 23 | 10 | 4 | Adam 7e-5 | half | 0.9199 | 0.0100 | +0.53 |
| 24 | 10 | 4 | Adam 7e-5 | full | 0.9147 | 0.0129 | anchor |

![The 24 recipes ranked by mean accuracy, with the inherited recipe marked](docs/images/recipe-ranking.png)

Figure: the 24 recipes of the table above, one dot each, ranked by mean accuracy; the x axis starts just below the lowest mean and its label says where.

Three things hold across the table. Twenty epochs beat ten in all 12 matched pairs (mean +0.66 points,
from +0.28 to +1.24), and eight open blocks beat four in 11 of 12 (+0.43 on average). The optimiser and
the dose barely separate: the mean over the eight recipes of each optimiser is 92.81 for Adafactor, 92.78
for Adam at 1e-4 and 92.50 for Adam at 7e-5, and 92.68 for the full dose against 92.72 for the half dose.
And the whole table spans 2.03 points, with the top eight within 0.50 of each other, so their order is not
something I would defend.

**What the table cannot say.** I ranked the recipes on the same test folds I am quoting, so the leader is
the best of 24 noisy draws and its number is biased upward. The confirmation below is what answers that.

**Confirmation on fresh seeds.** I repeated the inherited recipe and three of the leading arms on seeds 3
and 4, which the grid never used (40 runs, `scripts/cv_confirm_crossed.sh`), and compared each arm with the
inherited recipe fold by fold.

| Arm | Mean accuracy | Gain over the inherited recipe | 95% interval | Folds ahead |
| --- | --- | --- | --- | --- |
| Inherited recipe (10 epochs, 4 blocks, Adam 7e-5, full dose) | 0.9180 | anchor | | |
| 20 epochs, 8 blocks, Adam 1e-4, full dose | 0.9364 | +1.85 | [+1.24, +2.45] | 5/5 |
| 20 epochs, 8 blocks, Adam 7e-5, full dose | 0.9321 | +1.41 | [+0.85, +1.97] | 5/5 |
| 20 epochs, 8 blocks, Adafactor 1e-2, half dose | 0.9265 | +0.85 | [-0.50, +2.20] | 4/5 |

The leader held: it scored 0.9364 on the new seeds against 0.9350 in the grid. Most of the gain comes from
the epochs and the depth, because the arm that keeps the inherited rate also clears zero (+1.41). The
Adafactor arm does not: its interval includes zero, so I dropped it. The intervals come from five folds
that share training data, so they are optimistic; I trust the direction and the rough size of the lead,
not its exact value. The final recipe is 20 stage-2 epochs, 8 open blocks, Adam at 1e-4 and the full dose.

**The final single-split model.** I trained the final recipe once on the single group split (seed 0, no
purge) to serve the demo and the adaptation curve: accuracy 0.9329, macro-F1 0.9322, 447 frames, validation 0.927. It is one run, and on this test half two
runs must differ by about 6.6 points before the difference means anything. I also chose the recipe on folds
that cover these frames, so the five-fold figure of 0.9364 is the one to quote. The trainer warned that
validation loss was lowest at the last epoch, so 20 epochs had not converged; I have not tested more.

![Training and validation accuracy per epoch of the final single-split model](docs/images/training-curve.png)

Figure: training and validation accuracy per epoch of the final single-split model, with a dashed line where the backbone is unfrozen.

### Baseline and adaptation

**The four descriptors.** Each descriptor is a one-nearest-neighbour rule over the training frames only,
described in `docs/method/08-descriptors.md`. I scored them once, on the same five group folds with the
same 0.85 near-twin purge as the network: 4,127 frames in 3,306 groups. Nothing in them is random, so one
seed is enough, and the spread below is spread over folds. I fixed their settings on the validation half
before this scoring.

| Descriptor | Accuracy (mean over 5 folds) | Sd over folds | Macro-F1 | Pooled accuracy, 95% interval |
| --- | --- | --- | --- | --- |
| Raw pixel IoU | 0.8880 | 0.0079 | 0.8861 | 0.8881 [0.8781, 0.8973] |
| Centroid-aligned, scale-normalised IoU | 0.8891 | 0.0078 | 0.8871 | 0.8890 [0.8791, 0.8982] |
| Turning-angle signature with DTW | 0.7119 | 0.0193 | 0.7118 | 0.7119 [0.6979, 0.7255] |
| Hu moments (`cv2.matchShapes` formula) | 0.5249 | 0.0233 | 0.5233 | 0.5248 [0.5096, 0.5400] |

Always predicting the largest class scores 0.273 on the single split, so the Hu moments are above chance
and a long way from useful. Raw and aligned IoU are level. The stored masks were already cropped and scaled
when I ingested the dataset, so my alignment step had little left to fix; that is a limit of my
preprocessing and not evidence that alignment does not matter.

![Pooled confusion matrix of the final network recipe](docs/images/confusion-network.png)

Figure: the pooled confusion matrix of the final network recipe on the five folds and the two fresh seeds, rows the true pose and columns the predicted one.

![Pooled confusion matrix of raw pixel IoU](docs/images/confusion-raw-iou.png)

Figure: the same matrix for raw pixel IoU.

![Pooled confusion matrix of the turning-angle signature with DTW](docs/images/confusion-turning-dtw.png)

Figure: the same matrix for the turning-angle signature with DTW.

**Network against descriptors, fold by fold.** Each network figure is that fold's mean over the two fresh
seeds, compared with the descriptor's score on the same fold.

| Network | Descriptor | Network accuracy | Descriptor accuracy | Network ahead by | 95% interval | Folds ahead |
| --- | --- | --- | --- | --- | --- | --- |
| inherited recipe | raw IoU | 0.9180 | 0.8880 | +3.00 | [+1.96, +4.03] | 5/5 |
| inherited recipe | aligned IoU | 0.9180 | 0.8891 | +2.89 | [+1.75, +4.02] | 5/5 |
| inherited recipe | turning-angle DTW | 0.9180 | 0.7119 | +20.61 | [+17.95, +23.27] | 5/5 |
| inherited recipe | Hu moments | 0.9180 | 0.5249 | +39.31 | [+35.82, +42.80] | 5/5 |
| final recipe | raw IoU | 0.9364 | 0.8880 | +4.84 | [+3.54, +6.15] | 5/5 |
| final recipe | aligned IoU | 0.9364 | 0.8891 | +4.74 | [+3.29, +6.18] | 5/5 |
| final recipe | turning-angle DTW | 0.9364 | 0.7119 | +22.46 | [+19.51, +25.40] | 5/5 |
| final recipe | Hu moments | 0.9364 | 0.5249 | +41.16 | [+37.57, +44.74] | 5/5 |

The network is ahead of every descriptor on all five folds. The honest size of the lead over the strongest
descriptor, raw IoU, is about 3 points for the inherited recipe and about 5 for the final one. A plain
nearest-neighbour over silhouette overlap reaches 0.888, so the network buys a few points on this dataset
and not a different league. The intervals use five folds that share training data and are optimistic.

**The adaptation sweep.** The sweep fine-tunes the single-split model on N frames from the 527-frame
adaptation pool and scores it on the 447 test frames, described in `docs/method/10-adaptation.md`.
Draws are nested (the N=10 set lies inside the N=20 set), ten draws for every N below 527, one at 527
where every draw is the whole pool. N=0 is the unchanged model. Two recipes were fixed on the validation
half before any test frame was scored. I chose recipe A from twelve candidates in two rounds, and the
winner of the first round sat on the edge of its grid, so I extended the grid downward until the best
choice approached "change the model as little as possible".

| Recipe (rate, epochs, blocks) | Mean over N | N=10 | N=40 | N=160 |
| --- | --- | --- | --- | --- |
| 1e-5, 10, 1 | 0.9241 | 0.9244 | 0.9244 | 0.9235 |
| 3e-5, 10, 1 | 0.9225 | 0.9231 | 0.9222 | 0.9222 |
| 1e-5, 10, 4 | 0.9192 | 0.9209 | 0.9187 | 0.9179 |
| 3e-5, 10, 4 | 0.9109 | 0.9153 | 0.9022 | 0.9153 |
| 1e-4, 10, 4 | 0.9058 | 0.8966 | 0.9074 | 0.9135 |
| 1e-4, 20, 4 | 0.9053 | 0.8935 | 0.9061 | 0.9161 |
| 1e-4, 10, 8 | 0.8990 | 0.8796 | 0.9057 | 0.9118 |
| 1e-4, 20, 8 | 0.8966 | 0.8779 | 0.9044 | 0.9074 |
| 3e-4, 10, 4 | 0.8693 | 0.8540 | 0.8492 | 0.9048 |
| 3e-4, 20, 8 | 0.8679 | 0.8179 | 0.8774 | 0.9083 |
| 3e-4, 10, 8 | 0.8643 | 0.8292 | 0.8792 | 0.8844 |
| 3e-4, 20, 4 | 0.8634 | 0.8179 | 0.8661 | 0.9061 |

Recipe A is the first row (rate 1e-5, ten epochs, one trailing block open). Recipe B is the harness's
provisional recipe (rate 1e-4, ten epochs, eight blocks), kept to show what adapting the usual way costs.
On the validation half the base model scores 0.927, but its checkpoint was chosen on that half, so the
figure is slightly optimistic. The test half, scored once:

| Method | N=0 | N=5 | N=10 | N=20 | N=40 | N=80 | N=160 | N=320 | N=527 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Network, recipe A (rate 1e-5, 1 block) | 0.9329 | 0.9333 | 0.9331 | 0.9333 | 0.9336 | 0.9340 | 0.9367 | 0.9398 | 0.9374 |
| Network, recipe B (rate 1e-4, 8 blocks) | 0.9329 | 0.8519 | 0.8801 | 0.8966 | 0.9116 | 0.9170 | 0.9210 | 0.9208 | 0.9150 |
| Raw pixel IoU | 0.8747 | 0.8747 | 0.8747 | 0.8745 | 0.8756 | 0.8770 | 0.8767 | 0.8794 | 0.8814 |
| Aligned IoU | 0.8546 | 0.8550 | 0.8553 | 0.8553 | 0.8559 | 0.8535 | 0.8528 | 0.8546 | 0.8546 |
| Hu moments | 0.5280 | 0.5277 | 0.5271 | 0.5277 | 0.5284 | 0.5277 | 0.5260 | 0.5260 | 0.5302 |
| Turning-angle DTW | 0.7092 | 0.7089 | 0.7089 | 0.7098 | 0.7110 | 0.7134 | 0.7150 | 0.7199 | 0.7271 |

| Spread over draws (sd) | N=0 | N=5 | N=10 | N=20 | N=40 | N=80 | N=160 | N=320 | N=527 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Network, recipe A | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.004 | 0.002 | 0.000 |
| Network, recipe B | 0.000 | 0.065 | 0.028 | 0.017 | 0.008 | 0.006 | 0.011 | 0.009 | 0.000 |

Adapting the usual way lowers accuracy: recipe B loses 8.10 points at N=5, with a spread over draws of
0.065, and 5.28 at N=10, recovers as N grows, and never reaches the unchanged model (its best is 0.9210, at
N=160). Recipe A stays within 0.11 points of the unchanged model up to N=80 and reaches 0.9398 at N=320,
+0.69 points; at N=527 it is +0.45. Those gains are far inside the 6.6 points this test half can resolve, so
I report a direction and not a size: gentle adaptation did not hurt and may help a little, and I could not
show that it does. The descriptors move even less: from N=0 to N=527 raw IoU changes by +0.67, aligned IoU by
+0.00, Hu moments by +0.22 and turning-angle DTW by +1.79 points. Recipe A is ahead of every
descriptor at every N. Recipe B is too, except at N=5, where its 0.8519 falls below raw IoU (0.8747) and
aligned IoU (0.8550).

![Accuracy against the number of adaptation frames for two network recipes and four descriptors](docs/images/adaptation-curves.png)

Figure: mean accuracy on the 447 test frames against the number of adaptation frames N, with a band of one standard deviation over the draws; the right panel repeats the two network curves on a zoomed y axis.

**What I do not know.** Everything here is one base model, one seed and one split. I think adaptation does
not help because the pool comes from the same dataset as the training frames, so the model already
generalises to it and a few frames mostly add noise, but I have not tested that. On this single split
aligned IoU (0.8546) sits below raw IoU (0.8747), while the two are level on five folds, so I take the
shape of the curves from this split and the comparison between methods from the five folds.

### The recorded demo

I recorded a replay of the final single-split model with
`python -m totbb.inference.demo replay --run-dir runs/single-split/final --manifest captures/manifest.csv --count 48 --fps 1 --no-window --record docs/demo/replay.mp4`.
The video, [`docs/demo/replay.mp4`](docs/demo/replay.mp4), holds 48 held-out frames at 1 frame per second, 960 by 540,
48 seconds. Each frame shows the silhouette, the true pose, the unsmoothed prediction with its calibrated confidence,
right or wrong, and the running accuracy; no smoothed line is drawn. The command printed `played 48 held-out frames, raw
accuracy 43/48 (0.896)`. That is the accuracy of those 48 frames only. The same model scores 0.9329 on all 447
test frames (`runs/single-split/final/run.json`), and the 48 are interleaved by pose, so they are a short
sample and not an estimate. I re-recorded the video on 12-18 from the calibrated model at one frame per second so the readout can be read: the accuracy is still
43/48, every confidence dropped, and frame 06 (index 5, true sitting, predicted lying) shows 0.9549 instead of the
raw 0.9952 (probabilities [0.0177, 0.0255, 0.0018, 0.9549]; the video overlay reads `lying 0.955`), still above
the 0.80 cutoff and still wrong. Before it draws a frame the replay rebuilds the held-out frames and refuses a model
that was not scored on them (`docs/method/09-demo.md`). The model weights are not in the repository, so the
recording can be re-made only on a machine that has trained the model. I claim no accuracy on a webcam.

## 3. Pipeline and environment measurements

The first table measures the live camera pipeline, which is not the data source. It was measured on the development machine, 2026-12-05:

| Measurement | Value |
| --- | --- |
| Delivered frame rate | 15.07 fps in every camera mode except 1280×720 YUYV, which gives 9.99 |
| Frame interval | 66 ms |
| Segmentation and extraction | 2.6 ms median, 8.4 ms worst |
| Share of the frame budget used | 3.9% |

Full pipeline, measured end to end: 15.4 frames per second delivered. The camera, not the code, sets the ceiling.

The live viewer can also label the person it sees:
`python -m totbb.camera.live --model runs/single-split/final` normalises each accepted silhouette the way the
training masks were normalised, scores it with the saved model, and draws the smoothed pose and its
confidence on the preview. That label is a demo, not a measured result. The model was trained on
public-dataset silhouettes; a webcam mask is noisier and is shot from another angle, and I have not
measured its accuracy on a webcam. Every frame that can show a label also says
`demo, not a measured result`.

The viewer also withholds a label in two cases. If the accepted
silhouette's bounding box comes within two pixels of a frame edge, it withholds the pose and draws
`step back, body cut off`, because limbs lost to the crop make the remaining shape unreliable. The live preview does not fit its own calibration; `predict` reads the temperature stored in the run record, so the percentages shown are calibrated. If the confidence is below a cutoff it draws `unsure` with the percentage
instead of a pose; `--min-confidence` changes the cutoff, and the default is 0.80.

**Confidence calibration.** The saved model's confidence is temperature-scaled: `predict` divides the logits
by a temperature stored in the run record before the softmax. I fitted one temperature, `T = 1.595407`, on the
767 validation frames by minimising the negative log-likelihood of `softmax(logits / T)` (deterministic
bisection over `beta = 1/T`, no scipy), and stored it in `runs/single-split/final/run.json` as
`"calibration": {"method": "temperature", "temperature": 1.595407, "fit_on": "validation", "frames": 767}`.
The exported copy in `results/single-split/final/run.json` holds the same block, and the record is otherwise
unchanged. `load_model` defaults to `T = 1.0` when the block is absent, and `predict` skips the division at
1.0. Accuracy and predictions are unchanged: test 0.9329 (447 frames, 30 mistakes) and validation 0.9270 (767
frames, 56 mistakes), and the argmax prediction is identical on all 767 validation frames.

**What calibration changed.** On the validation half (the fit half), NLL fell from 0.2303 to 0.1995, ECE from
0.0438 to 0.0240, and the calibrated mean confidence is 0.9299; I did not record the pre-calibration mean
confidence for validation. On the test half, which was never used to fit, NLL fell from 0.2173 to 0.1861, ECE
from 0.0362 to 0.0164, mean confidence from 0.9690 to 0.9382, and maximum confidence from 1.000000 to
0.999993; the 250 test frames previously above 0.999 now average 0.9957.

**The cutoff tables.** `scripts/confidence_table.py` scores the saved model with the calibrated confidence,
unsmoothed, and counts what each cutoff keeps. On the test half (`--on test`, the default):

`uv run python scripts/confidence_table.py --run-dir runs/single-split/final --manifest captures/manifest.csv --on test --cutoffs 0.5,0.6,0.7,0.75,0.8,0.85,0.9,0.95`

| Cutoff | Frames kept | Share kept | Mistakes removed | Accuracy among kept |
| --- | --- | --- | --- | --- |
| 0.50 | 446 | 99.8% | 1 | 0.9350 |
| 0.60 | 436 | 97.5% | 7 | 0.9472 |
| 0.70 | 415 | 92.8% | 14 | 0.9614 |
| 0.75 | 406 | 90.8% | 17 | 0.9680 |
| 0.80 | 397 | 88.8% | 20 | 0.9748 |
| 0.85 | 383 | 85.7% | 23 | 0.9817 |
| 0.90 | 361 | 80.8% | 26 | 0.9889 |
| 0.95 | 326 | 72.9% | 28 | 0.9939 |

Overall accuracy on those 447 frames is 0.9329. At 0.80 the cutoff keeps 397 frames (88.8%), and 97.5% of
the kept frames are correct (0.9748); 20 of the 30 mistakes are hidden and 10 remain above the cutoff.
At 0.95, 28 of the 30 mistakes are hidden but two survive, with kept accuracy 0.9939 over 326 frames.

On the validation half (`--on validation`):

`uv run python scripts/confidence_table.py --run-dir runs/single-split/final --manifest captures/manifest.csv --on validation --cutoffs 0.5,0.6,0.7,0.75,0.8,0.85,0.9,0.95`

| Cutoff | Frames kept | Share kept | Mistakes removed | Accuracy among kept |
| --- | --- | --- | --- | --- |
| 0.50 | 759 | 99.0% | 4 | 0.9315 |
| 0.60 | 729 | 95.0% | 14 | 0.9424 |
| 0.70 | 699 | 91.1% | 29 | 0.9614 |
| 0.75 | 687 | 89.6% | 34 | 0.9680 |
| 0.80 | 669 | 87.2% | 39 | 0.9746 |
| 0.85 | 642 | 83.7% | 47 | 0.9860 |
| 0.90 | 610 | 79.5% | 50 | 0.9902 |
| 0.95 | 550 | 71.7% | 53 | 0.9945 |

Validation accuracy is 0.9270 over 767 frames (56 mistakes). At 0.80 the cutoff keeps 669 frames (87.2%),
removes 39 of the 56 mistakes, and reaches 0.9746 accuracy among kept frames.

The script's default cutoffs are 0.50, 0.60, 0.70, 0.80, 0.90 and 0.95; the `--cutoffs` arguments shown
add the 0.75 and 0.85 rows to the tables above.

**The default cutoff and its caveats.** `--min-confidence` stays at 0.80. I picked 0.80 from the test-half
table before calibration, so the choice was not made on validation; after calibration the validation table is
consistent with it, but that was not its basis. Three caveats apply. First, the temperature was fitted on the
validation half, which is also the half I used to choose the checkpoint, so the fit is mildly optimistic; the
test half was never used to fit. Second, calibration does not change which pose is predicted: accuracy is
unchanged, and a confident label can still be wrong, as the surviving test mistakes at 0.95 and the ten above
the 0.80 default show. Third, none of this gives the training half data it did not see; all these numbers are
on held-out frames. They are dataset numbers on the held-out frames, not webcam numbers, and I claim no webcam
accuracy.

**Environment.** Every dependency is pinned and reproducible from a clean clone.

| Component | Version |
| --- | --- |
| CPython | 3.12.16, pinned in `.python-version` |
| opencv-python | 5.1.0 |
| numpy | 2.5.5 |
| torch | 2.15.0+cpu |
| torchvision | 0.29.2+cpu |

Reproducing the state:

```bash
git clone https://github.com/Operator-Syn/computer-vision && cd computer-vision/final-project
uv sync                    # runtime: camera, segmentation, normalisation
uv sync --group train      # training
uv run pytest
uv run python -m totbb.camera.probe --frames 90
```

PyTorch is pinned to the CPU-only wheels in `pyproject.toml`. This workload is 128×128 masks through MobileNetV3-Small, where the CUDA build adds several gigabytes of NVIDIA libraries and changes no result. It changes the time, though: the same run took 538 s on the CPU and about 100 s on the GPU. No CUDA build of torch 2.15 exists (the CUDA 12.6 index stops at 2.14.1), so the GPU runs use a separate `.venv-gpu` with torch 2.14.1; see `docs/method/04-pipeline.md`.


## 4. Challenges encountered and solutions

| Issue | Status | Resolution |
|-------|--------|------------|
| Camera advertises 30 fps at 640×480 and 1280×720 but delivers 15.07 at both | Resolved | Measured all four modes with `v4l2-ctl`; chose 1280×720 MJPEG, which costs no frame rate and gives four times the pixels |
| OpenCV ships no wheels for the system Python 3.14 | Resolved | Pinned CPython 3.12.16 in `.python-version`; dependencies locked in `uv.lock` |
| No public dataset labels the four original target poses | Superseded | The self-recording plan was abandoned because I cannot film myself. The project now uses a public dataset with four different posture classes: standing, sitting, bending and lying |
| `legs_apart` expected to be unreliable | Superseded | The original poses are no longer used; the classes are now those of the public dataset |
| Auto-exposure shifts when a person enters frame and breaks segmentation | Mitigated | Recording and the live viewer both lock the exposure for the length of a session; the reference is a per-pixel median of 25 empty-scene frames, frozen afterwards, with an explicit recalibrate key. A large lighting change between sittings is not covered |
| The default PyTorch install pulled the CUDA build: 2.5 GB of NVIDIA wheels, an hour of downloading and nothing installed | Resolved | Pinned the CPU-only wheel index in `pyproject.toml` and relocked; the install then took minutes and the venv is 1.7 GB instead of several |
| Mendeley serves the CAUCAFall archive only through a short-lived signed URL | Resolved | The bare S3 object returns 403 AccessDenied. The documented endpoint 302s to a signature that expires in 300 seconds, so the file has to be fetched in one unbroken request and cannot be resumed |
| A truncated download reported success | Resolved | The first attempt wrote a 263-byte S3 error document and exited 0. Transfers are now checked against the published SHA-256 and by file size rather than by exit code |
| Held-out axis is a group, not a person | Open | The dataset has no subject or session metadata. Group-disjoint splitting removes near-duplicate leakage, but generalisation to an unseen body is untested and is stated as a limitation rather than claimed |
| Self-recording plan abandoned | Resolved | I cannot film myself, so the plan to record one participant across two sittings was dropped and the public silhouette dataset replaced it. The camera pipeline is kept as a reference |
| Near-duplicate frames would leak across a split | Resolved | Frames are grouped at IoU 0.85 and whole groups are held out |
| Held-out distance measured the camera, not the classifier | Superseded | Normalisation removes scale, so the same pose at two distances comes out nearly identical (IoU above 0.95). A held-out session replaced it, then the public dataset |
| Validation and test frames sat one frame (67 ms) from training frames | Resolved | Striding through a take put near-identical frames across the split. Held-out frames are now contiguous blocks with a 10-frame gap |
| A run that looked like learning was memorisation | Resolved | On 48 frames training reached 1.000 by epoch 2 while validation stayed at 0.250; now a named warning in the run record |
| The first public dataset tried was unusable | Resolved | Ceiling camera, cluttered office, small person, one sequence mixing two postures; replaced by the silhouette dataset |
| First similarity analysis read the silhouettes inverted | Resolved | The figure is dark on white; caught by looking at the images, then redone |
| The first headline number was the luckiest seed | Resolved | 0.924 was reported as the result; four seeds give 0.909, sd 0.011 |
| The "chance" interval was centred on 50% | Resolved | 0.455 to 0.547 is the interval at 50% accuracy; around the 0.273 baseline it is 0.234 to 0.316 |
| "No group spans two classes" was quoted as a label check | Resolved | Grouping runs inside each class, so it cannot fail; the real check finds 1, 4 and 128 cross-class pairs above 0.95, 0.90 and 0.85 IoU |
| The fold check certified folds the purge then changed | Resolved | It printed 960 frames and 0.0 class skew while 788 to 855 were scored with up to 4.8 points of skew; verification now runs after the purge |
| A cross-check rejected correct runs | Resolved | It compared accuracy at 1e-9 but the trainer rounds to 4 decimals; found on the first real fold, fixed with a test |
| Three of the recipe's own axes were never varied | Resolved | The eight-recipe sweep varied regularisation only and held the unfreeze depth, optimiser and stage-2 rate at inherited values, so the trainer's line "the optimiser is not tuned, Adam is fixed" was an untested inheritance written as a conclusion. Those three axes are now in a grid on the same folds |
| The optimiser list had expired | Resolved | Adam, RMSprop and SGD were offered; the library also ships NAdam, RAdam, Adafactor and Muon. Seven options are now reachable, and Muon and Lion are excluded with a written reason rather than silently |
| The augmentation dose was a module constant | Resolved | Every operation was present, so coverage was read as compliance, but no argument reached the ranges and the trainer could not switch augmentation off. Rotation, zoom, shift and on/off are parameters now, recorded per run, with four doses compared in section 2 |
| A procedure written as prose was not applied | Resolved | A compliance checker (`scripts/check_training_procedure.py`) now inspects the trainer and recorded runs and exits non-zero on a missing capability, record field, seed list, baseline, single test-scoring site or forced determinism; 19 of 19 against this repository, including that `runs/` is laid out one folder per experiment and that the code refuses anything else |
| A notebook edit reformatted 6,247 lines | Resolved | Re-serialising 7 MB of notebook JSON reformatted the whole file for a three-cell change; reverted, then redone on the JSON text after proving which serialiser settings reproduce the file byte for byte |
| The GPU was idle most of each epoch | Resolved | 70% of an epoch was CPU data preparation, mostly redundant float conversion; a mask cache, uint8 transfer, device-side normalisation and a prefetch thread, all bit-identical, take an epoch from about 3.1 s to about 1.2 s (3.01 s to 0.90 s in an earlier GPU state) |
| I made every run repeat exactly, and the procedure does not | Resolved | I pinned deterministic kernels and wrote that a rerun reproduces a number. The procedure I am following leaves the kernels free, so repeats differ and the spread over them is the result. The trainer now leaves them free unless `--deterministic` is passed, the checker fails a trainer that forces them, and three repeats of one recipe and seed scored 0.9060, 0.9239 and 0.9239 |
| The records behind the reported numbers were deleted | Open | When I restarted the experiments I deleted every run record, 210 runs and 1.3 GB. The tables stand as I recorded them and cannot be re-read from files. A rerun cannot reproduce them exactly now that the kernels are free; I expect it to land within a point or two |
| A running sweep script was edited by a bulk rename | Resolved | Restored in place with no damage; an in-use check now runs before bulk edits and long jobs run from a frozen checkout |
| Recipes were compared on the test folds | Mitigated | The winner's number was selected on test; fresh seeds 1 and 2 kept the direction (+1.06 points) but not a significant interval, so the baseline stays the headline |
| The four hand-crafted descriptors have no numbers | Resolved | Scored once on the same folds as the network: 0.8880, 0.8891, 0.7119 and 0.5249; the network is ahead on all five folds against each |
| The rerun's records existed only on this machine | Resolved | The tables in section 2 were generated from the saved records by `scripts/results_tables.py`, and the small ones could be committed so the numbers can be re-read. `scripts/export_records.py` copies the four small record file names (`run.json`, `cv.json`, `curve.json`, `fingerprint.json`) from `runs/` into `results/` with the same relative paths, and that folder is committed: 888 files, with the working-tree prefix removed from the copies. `runs/` itself is still not in the repository, and neither are the weights or anything else bigger |
| Dataset provenance is thin | Open | The IEEE record is the citable source; the Kaggle copy credits a stock photo in its acknowledgement. Stated in the proposal |
| The live viewer labelled any silhouette, however poor | Resolved | In my first recording with a model loaded the camera was close: the silhouette's bounding box touched the top and bottom of the frame, the mask held only a torso, and the labels switched between standing and sitting at confidences from 41% to 86%. The viewer now withholds the label when the silhouette touches the frame edge and says `unsure` below a cutoff (README, "Running"). The cutoff comes from the held-out table in section 3, and the camera position that avoids the cut-off is in [`01-pose-guide.md`](docs/camera/01-pose-guide.md) |
| A stray fragment after the caption | Resolved | The dark outline behind the caption was drawn wider than the letters, so its last letters poked out past the text. The outline is now a ring of one-pixel offsets at the fill's own thickness, shared by the viewer and the recorder's countdown |

## 5. Next steps

- [x] Ingest the public dataset: 4,800 frames, 3,455 groups
- [x] Build the group-disjoint split
- [x] Add the split audit: independent groups, chance baseline, noise floor
- [x] Add the two-stage trainer
- [x] Run `python -m totbb.data.audit` on the real manifest (baseline 0.273; 447 test frames resolve 6.6 points)
- [x] Train MobileNetV3-Small and score the test set once (four seeds, mean 0.909)
- [x] Remove near-twin leakage and compare recipes on five group folds
- [x] Confirm the best recipe on seeds 1 and 2 (direction held; interval still includes zero)
- [x] Remove the CPU bottleneck (epoch about 3.1 s to about 1.2 s, bit-identical; parallel augmentation measured and did not help)
- [x] Analyse the unfreeze and optimiser grid (one distinguishable result: stage 2 at 1e-4)
- [x] Confirm the stage-2 rate, the optimiser and the half dose on seeds never used for selection (direction held, none cleared zero)
- [x] Analyse the current-optimiser and augmentation-dose grids
- [x] Rerun the crossed grid (24 recipes) with the kernels free and three seeds each, then confirm the leaders on fresh seeds (done; 20 epochs and 8 blocks lead and held on seeds 3 and 4)
- [ ] Buy resolution for the recipe question: more held-out frames or more seeds per recipe, since another sweep on the same frames adds only another biased estimate
- [x] Evaluate the four hand-crafted descriptors on the identical test frames and folds
- [x] Run the adaptation sweep (N from 0 to 527, ten draws; done)
- [x] Plot the adaptation curves and the descriptor comparison
- [x] Write the training curves and the confusion matrix to `docs/images/` and link them above
- [x] Withhold the live label when the silhouette touches the frame edge, and show `unsure` below `--min-confidence`
- [x] Add the optional interactive launcher (`python -m totbb tui`)
- [ ] Write the report
