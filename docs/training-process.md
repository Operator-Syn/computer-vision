# Training process

What actually runs, why each choice was made, and where the choice came from. This is
the method record behind the numbers in `progress.md`. Every figure here was measured
on this repository, not copied from a paper.

## 1. What runs

```bash
# corpus -> canonical masks + manifest (once)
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

The corpus is 4,800 JPEGs at 512×512, four classes, 1,200 each, figure dark on white.
`public.py` thresholds the figure, crops to its bounding box, pads the shorter side to a
square (never stretches, because aspect ratio is part of the class signal), resizes to
128×128 and re-binarises at 127.

Frames are then grouped by near-duplicate similarity at IoU 0.85 using a 32×32
signature. Result: **4,800 frames → 3,455 groups**. 2,917 groups hold a single frame;
the rest hold 2 to 16. No group spans two classes, which is the check that the labels
are internally consistent.

## 3. The split

Group-disjoint: every set holds whole groups, so a frame's near-twin cannot land on the
other side of the boundary. Groups are chosen by stride through the sorted id list,
which keeps each class in proportion because ids are assigned per class in scan order.

| Set | Frames | Share of corpus | Groups |
| --- | --- | --- | --- |
| train | 3,059 | 63.7% | 2,211 |
| validation | 767 | 16.0% | 553 |
| adaptation pool | 527 | 11.0% | 346 |
| test | 447 | 9.3% | 345 |

Read the percentages carefully, because "80/20" only describes one seam of it:

- **Train versus validation is exactly 80/20** within the training portion.
- **20.3% of the corpus is held out entirely** (974 frames, 691 groups), and that
  held-out block is split roughly evenly into the adaptation pool and the test half.
- So the whole corpus is **64 / 16 / 11 / 9**, not 80/20.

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

Per sample, on the canonical mask: horizontal flip, rotation within ±8°, zoom within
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

| Run | Device / torch | Train time | Best val | Test accuracy | Test macro-F1 |
| --- | --- | --- | --- | --- | --- |
| `real-01` | CPU, 2.15.0+cpu | 538 s (36.6 s/epoch) | 0.9153 | 0.9150 | 0.9147 |
| `real-gpu` | RTX 4050, 2.14.1+cu126 | 102 s (7.0 s/epoch) | 0.9100 | 0.9239 | 0.9243 |

Baseline (always the largest class): 0.273. Smallest distinguishable gap on 447 test
frames: 6.6 points. The two runs differ by 0.89 points, which is inside that floor, so
the device changes the cost by 5.3 times and the result not at all.

The runs also reproduce the validation/test inversion seen in the source material: the
run with the better validation score (0.9153) had the worse test score (0.9150), and the
one with the lower validation score (0.9100) tested higher (0.9239). At this scale,
ranking close candidates by validation is close to a coin toss, and the report should
say so rather than presenting the better of two numbers.

Confusion on the GPU run (rows true, columns predicted, order standing / sitting /
bending / lying):

```
standing  [111,   9,   0,   0]
sitting   [  3,  98,   2,   4]
bending   [  3,   3,  91,   1]
lying     [  5,   2,   2, 113]
```

The largest single error is `standing` read as `sitting`, which is plausible: both are
upright-ish in outline and the corpus contains seated figures at similar scale. The
pair predicted to be confusable from shape measurements, `bending` versus `standing`,
turned out nearly clean.

## 8. What is not done

- **The descriptor arm.** No module exists under `src/`, so the comparison that the
  project is about has no numbers yet.
- **Seed spread.** Every figure above comes from seed 0. Two devices agreeing is not two
  seeds agreeing.
- **ResNet18 ablation.** Planned, not implemented.
- **Adaptation sweep.** The pool is defined and held out, but the N-frames experiment has
  not been run and the values of N are not fixed.
- **Torch pin.** The project pins 2.15.0+cpu; no CUDA build of 2.15 exists, so the GPU
  path uses 2.14.1+cu126 and a reader running `uv sync` gets a different build from the
  one that produced the fastest numbers.
