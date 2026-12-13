# Training process

What actually runs, why each choice was made, and where the choice came from. This is
the method record behind the numbers in `docs/course/02-progress.md`. Every figure here was measured
on this repository, not copied from a paper.

## 1. What runs

```bash
# dataset -> canonical masks + manifest (once)
python -m totbb.public --root data/silhouettes --out captures/public --manifest captures/manifest.csv

# the documented path (CPU)
uv run --group train python -m totbb.train --manifest captures/manifest.csv --split group --out runs/<name>

# the fast path (GPU)
PYTHONPATH=src .venv-gpu/bin/python -u -m totbb.train --manifest captures/manifest.csv --split group --device cuda --out runs/<name>
```

Each run writes `runs/<name>/model.pt` and `runs/<name>/run.json`. The run record holds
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

## 5. Augmentation

Per sample, after the 128×128 mask is upsampled to 224×224 (nearest-neighbour): horizontal flip, rotation within ±8°, zoom within
±8%, translation within ±4%, and an occasional one-pixel dilation or erosion.

Every warp resamples **nearest-neighbour** and re-binarises at 127. Bilinear rotation
turns a hard outline into a grey ramp, and the artefact then travels into both arms of
the comparison. Rotation is small on purpose: the poses are partly defined by
orientation.

Augmentation does not make a run irreproducible. Two seeded runs of this pipeline
produced identical epoch histories with augmentation enabled; what breaks
reproducibility is seeding without deterministic kernels.

## 6. Provenance: what came from where

| Choice | Source | Note |
| --- | --- | --- |
| Two stages: frozen head, then partial unfreeze | priority 1 (`activity`) | Frozen warmup alone reached 0.882 validation there; unfreezing added ~1.8 points |
| Unfreeze only the tail | priority 1 | 30 of 156 layers beat 154 of 156 at less than half the time; our 4 of 13 blocks is the same shape of choice |
| No early stopping | priority 1 | Cost accuracy in every trial where it fired |
| Test scored once, counted in code | priority 1 | They incremented a `TEST_RUNS` counter and printed it; ours is one call site plus a one-shot record |
| Ignore sub-noise differences | priority 1 | Their replicate spread was ~10 images of 551; ours is measured directly at 6.6 points on 447 frames |
| Log hyperparameters at full precision | priority 1 | Their trial table printed `1e-04` for both 1e-4 and 1.5e-4 |
| Augmentation is a helper, not more data | priority 1 | Their regularised 10-photo/class run never approached the 2,568-image run |
| Group near-duplicates before splitting | priority 99 (`more-than-meets-the-ai`) | "Group duplicates and related versions before splitting"; generalised here to an IoU cluster id |
| Per-class support gate before training | priority 99 | Their readiness gate; ours is `totbb.audit`, which refuses a split missing a class |
| Held-out data is not used for selection | priority 99 | Pool exists to be spent, test does not |
| Report validation and test apart | priority 99 | Neither is quoted as the other |

Where the two sources disagreed, priority 1 won, as instructed. The clearest case:
priority 99 treats a fixed seed as sufficient for reproducibility, and priority 1's own
files show the same seed printing 0.889 and 0.904 until operation-level determinism was
enabled.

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

Reference points: baseline (always the largest class) 0.273; smallest distinguishable
gap on 447 test frames 6.6 points. Everything in the table sits inside that gap of
each other, so the GPU is 5 to 7 times faster and the result is the same.

Two facts about randomness, measured here:

- **Training is random.** One recipe has a spread of accuracies (0.899 to 0.924 across
  four seeds), not one number.
- **A fixed seed repeats exactly.** Seed 1 was run twice on the GPU: identical test
  accuracy, identical confusion matrix, identical per-epoch losses.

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
score. They do cross the split, which is the open fix in section 8.

## 8. What is not done

- **Near-twin purge.** Grouping compares a frame only with each group's first frame, so
  73 test frames (16%) have a training frame at 0.85 IoU or above. The fix is to drop
  from the held-out sets any frame whose nearest training frame is at or above 0.85.
  Not implemented. Linking all pairs transitively does not work: at 0.85 it builds a
  345-frame cluster.
- **The descriptor arm.** No module exists under `src/`, so the comparison that the
  project is about has no numbers yet.
- **ResNet18 ablation.** Planned, not implemented.
- **Adaptation sweep.** The pool is defined and held out, but the N-frames experiment has
  not been run and the values of N are not fixed.
- **Torch pin.** The project pins 2.15.0+cpu; no CUDA build of 2.15 exists, so the GPU
  path uses 2.14.1+cu126 and a reader running `uv sync` gets a different build from the
  one that produced the fastest numbers.
