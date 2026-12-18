<!-- Generated from notebooks/01-method.ipynb. Edit the notebook, not this file. -->

# Pipeline

This is the whole path from download to run record, with the exact command for each stage.
In: the public dataset as JPEGs (see [data-acquisition.md](02-data-acquisition.md)).
Out: `runs/single-split/<name>/model.pt` and `run.json` for a single run, and `runs/<experiment>/cv-<name>/` for a cross-validation configuration.

```text
download -> ingest and clean -> manifest -> audit -> split -> train -> run record -> documentation
            (public.py)         (csv)      (audit.py) (dataset.py) (train.py        (run.json)
                                                                    + augment.py)
```

## Stages and commands

Run everything from the repository root.

| Stage | Module | Command |
| --- | --- | --- |
| Download | none (see 02-data-acquisition.md) | one Hypertext Transfer Protocol (HTTP) GET, then unzip into `data/silhouettes/` |
| Ingest and clean | `src/totbb/data/public.py` | `python -m totbb.data.public --root data/silhouettes --out captures/public --manifest captures/manifest.csv` |
| Audit | `src/totbb/data/audit.py` | `uv run python -m totbb.data.audit --manifest captures/manifest.csv` |
| Train, central processing unit (CPU) | `src/totbb/training/train.py` | `uv run --group train python -m totbb.training.train --manifest captures/manifest.csv --split group --out runs/single-split/<name>` |
| Train, graphics processing unit (GPU) | `src/totbb/training/train.py` | `PYTHONPATH=src .venv-gpu/bin/python -u -m totbb.training.train --manifest captures/manifest.csv --split group --device cuda --out runs/single-split/<name>` |
| Cross-validate | `src/totbb/training/crossval.py` | `PYTHONPATH=src .venv-gpu/bin/python -u -m totbb.training.crossval --manifest captures/manifest.csv --k 5 --seeds 0 --device cuda --purge 0.85 --resume --out runs/<experiment>/cv-<name>` |
| Sweep or grid | `scripts/cv_*.sh` | see "Sweep and grid scripts" below |
| Procedure check | `scripts/check_training_procedure.py` | `python scripts/check_training_procedure.py .` (exits non-zero when a required step is missing) |
| Tests | `tests/` | `uv run --group train pytest` |

The split is not a separate command. `audit` and `train` both call `dataset.split_groups` (or `dataset.split`) on the manifest, and the split is deterministic, so both see the same partition.

## Directory roles

| Directory | Holds | In git |
| --- | --- | --- |
| `data/` | raw downloads and extracted datasets | no |
| `captures/` | canonical masks and `manifest.csv`, which the model consumes | no |
| `runs/` | model weights, run records and cross-validation results, one folder per experiment (see Layout of `runs/`) | no |

All three are listed in `.gitignore`. The repository holds the code that rebuilds them.

## Environments

| Environment | torch | Used for |
| --- | --- | --- |
| `.venv`, locked by `uv.lock` | 2.15.0+cpu | the documented CPU path and the tests |
| `.venv-gpu`, built separately with `uv`; not part of `uv.lock` | 2.14.1+cu126 (plus numpy and opencv-python) | the RTX 4050 runs, started with `PYTHONPATH=src` |

No Compute Unified Device Architecture (CUDA) build of torch 2.15 exists, so the GPU environment is a separate one. A reader who runs `uv sync` gets a different torch from the one behind the fastest runs. `pyproject.toml` pins torch and torchvision to the CPU wheel index.

The `train` dependency group is `anny`, `torch` and `torchvision`. `anny` is unused: no code imports it.

## Split

`--split` takes `group` (default) or `session`, in both `train` and `audit`.

| Mode | Function | How it holds data out |
| --- | --- | --- |
| `group` | `split_groups` | Sorts the group ids (the manifest `session` column). With fractions 0.2 and 0.2 the stride is 5. Every 5th group is held out. The held-out groups alternate between the adaptation pool and the test set. Of the rest, every 5th group is validation and the others are training. |
| `session` | `split` | For camera data. Holds out one recording session (the newest unless named) and cuts every take into contiguous blocks with a 10-frame gap (`GAP_FRAMES`), because frames of one take are near duplicates. Needs at least two sessions. |

Group mode raises `ValueError` if fewer than 10 groups exist, or if any fraction is outside (0, 1). The two fractions are function arguments and have no command-line flag.

On the real manifest, group mode gives train 3,059, validation 767, adaptation pool 527 and test 447 frames (2,211, 553, 346 and 345 groups), as recorded in `progress.md`.

Two flags do not do what a reader might expect. In session mode, `train` has no `--test-session`, so it always holds out the newest session; `audit` does have `--test-session`. The `--seed` flag does not change the split in either mode, which is deterministic; it seeds training.

## Audit

`audit.py` imports no deep-learning framework, so it runs without the `train` group. It prints, for each of train, validation, adaptation pool and test: frames, independent "takes", frames per take and the per-class counts. In group mode a take is a (group, class) pair, so frames per take is frames per group. It then prints the always-the-largest-class baseline, a 95% interval, and the smallest gap two runs can tell apart.

Gates that make it exit 1 (and make `train` refuse to start):

- the train or test set is empty;
- the train or test set has no take for some class;
- the validation set has no take for some class.

The adaptation pool is not gated. Exit code 0 means every gate passed.

Two things to read carefully:

- The printed interval is the 95% Wilson score interval around the always-the-largest-class baseline, which is what chance scores on this test set: 0.273 on 447 frames gives 0.234 to 0.316. (An earlier version centred it on 0.5, which is not chance for four classes, and printed 0.455 to 0.547. That was a bug and is fixed.)
- The smallest distinguishable gap is `1.96 * sqrt(2 * 0.25 / n)`, which is 6.6 points at n = 447.

`train` also prints a note when that gap is 0.2 or more.

## Training

The full recipe and the reasoning behind it are in [training-process.md](05-training-process.md). What matters for the pipeline:

- **Input.** The 128x128 mask is read as grayscale, upsampled to 224x224 with nearest-neighbour and scaled to 0 to 1. The dataset hands the batch over as uint8 (a quarter of the bytes), and the compute device (`normalise_batch`) turns it into float32 by a 256-entry table, replicates it to 3 channels and normalises it with the ImageNet mean and standard deviation. The table is built with numpy's own division because CUDA division by a CPU scalar can differ in the last bit. The old code also converted each mask to float32 and back before augmenting; that round trip is the identity for all 256 grey levels, so it is skipped. Measurements and how to reproduce them: [07-throughput.md](07-throughput.md). Decoded, resized, un-augmented masks are cached in memory (`MaskCache`, bounded at 512 MiB, per process). Augmentation is never cached: it draws fresh on every sample and every epoch. This pipeline is bit-identical to the one before it: the same tensors for the same seed, checked against the old `train.py` and on CUDA, and a real GPU fold reproduced its earlier history, test metrics and checkpoint selection exactly.
- **Augmentation** (`augment.py`) runs on the training set only, after the upsample, so it works on the 224x224 image. Horizontal flip (probability 0.5), rotation within 8 degrees, zoom within 8%, shift within 4%, and a one-pixel dilation or erosion with probability 0.25. Warps use nearest-neighbour and the result is re-binarised to 0 and 255. The generator is seeded from `--seed`.
- **Stages.** Stage 1 trains the head only (Adam, 1e-3, 5 epochs). Stage 2 restores the best stage-1 weights, unfreezes the last 4 of 13 feature blocks, and trains with Adam at 7e-5 for 10 epochs. No early stopping. Checkpoints are chosen by validation accuracy. The test set is scored once at the end.
- **Warnings** written to the run record and printed: training accuracy at or above 0.99 while validation never passed 0.30 (memorisation), and fewer than 32 training frames.

| Flag | Default |
| --- | --- |
| `--manifest` | `captures/manifest.csv` |
| `--out` | `runs/single-split/train` |
| `--seed` | 0 |
| `--unfreeze-blocks` | 4 (allowed 0 to 13) |
| `--stage1-epochs` | 5 |
| `--stage2-epochs` | 10 |
| `--stage2-lr` | 7e-5 |
| `--batch-size` | 32 |
| `--device` | `cpu` |
| `--split` | `group` |
| `--label-smoothing` | 0.0 |
| `--weight-decay` | 0.0; above 0 switches both stages to AdamW |
| `--head-dropout` | unset; the model's own dropout is left as it is |
| `--stage2-schedule` | `constant`; `cosine` anneals stage 2 only |
| `--purge` | 0.0, off; a value in (0, 1] removes near-twins at or above that IoU |
| `--purge-drop` | `heldout`; `train` removes the training twins instead |
| `--no-pretrained` | off; trains from random weights |
| `--smoke` | off; synthetic shapes instead of the manifest |

**The optimiser and the augmentation dose are not in this table.** `python -m totbb.training.train` takes only the flags above. `fine_tune` accepts more, and `python -m totbb.training.crossval` reads its signature and forwards every option as a flag, so these exist there and nowhere else: `--optimizer` (`adam`, `adamw`, `sgd`, `rmsprop`, `nadam`, `radam`, `adafactor`), `--augment` and `--no-augment`, `--aug-rotation-deg`, `--aug-zoom` and `--aug-shift`. Defaults and what each is for are in [05-training-process.md](05-training-process.md), section 4. I have not added them to the single-run command, so a single run with a different optimiser goes through `crossval` or calls `fine_tune` directly.

**`--smoke` works with the default split.** Smoke records are two synthetic sessions, not near-duplicate groups, so smoke mode always uses the session split. Before this was fixed, `python -m totbb.data.audit --smoke` and `python -m totbb.training.train --smoke` stopped with `ValueError: need at least 10 groups for a group split, found 2`.

## Cross-validation, purge and resume

One split of 447 test frames cannot separate recipes that differ by less than 6.6 points, so recipes are compared with class-stratified group 5-fold (`crossval.py`): every frame is scored once, 960 test frames per fold, 240 per class, and the smallest distinguishable gap falls to about 2 points. Groups are dealt to folds largest first, by frame count, so the folds come out the same size.

```bash
PYTHONPATH=src .venv-gpu/bin/python -u -m totbb.training.crossval \
    --manifest captures/manifest.csv --k 5 --seeds 0 --device cuda \
    --purge 0.85 --resume --out runs/<experiment>/cv-<name> [--stage2-epochs 20 ...]
```

- **`--purge 0.85`** removes held-out frames whose nearest training frame is at or above 0.85 IoU (73 of 447 test frames on the single split; 788 to 855 of 960 survive per fold). The folds are verified again after the purge, and `--dry-run --purge 0.85` prints the post-purge sizes and class shares without training. `python -m totbb.data.purge` shows what each mode would remove and re-measures the survivors with an independent comparator.
- **`--resume`** reuses a finished (fold, seed) run only when its `fingerprint.json` matches: the effective recipe, the seed, the purge setting, the fold and the exact frames. Anything else stops with a message naming the fold and what differs, never a silent rerun and never a silent splice. A killed sweep is resumed by running its script again. Runs made before fingerprints existed have none and are refused; delete them.
- **The headline numbers** in `cv.json` are recomputed from each confusion matrix, and a fit that reports a different value raises.
- **Sweeps and grids** are listed in the next section. Compare configurations by the per-fold paired difference from a baseline, not by mean against mean.
- **Two configurations at once.** `JOBS=2 scripts/cv_sweep.sh` (or `cv_confirm.sh`) runs two configurations side by side. It finishes the same work noticeably sooner than running them one after the other and gives identical accuracies, most likely because one run leaves the GPU idle while it starts up, builds its folds and evaluates (not measured separately). Two is the limit on this machine: each run holds about 1.8 GB of memory and the desktop leaves roughly 4 GB free, and the script waits for free memory before it launches another. I do not quote a speed-up figure for it: the gain depends on how much of a run is fixed overhead, so it looks different for a short test recipe and for the real one.
- **Run long jobs from a frozen checkout.** Start them from a `git worktree` of the exact commit with `captures/`, `runs/` and `.venv-gpu` linked in, so editing the working tree cannot reach a running job, and so the job's numbers map to one commit:

```bash
git worktree add ../run-<name> HEAD
ln -s "$PWD/captures" "$PWD/runs" "$PWD/.venv-gpu" ../run-<name>/
cd ../run-<name> && bash scripts/cv_confirm.sh    # in the background
```

## Sweep and grid scripts

Every script runs the configurations it names on the same five folds, passes `--resume`, and takes
`JOBS` (how many configurations run at once, default 1), `RUNS` (the output folder, default
`runs/<experiment>`, shown in the table) and `MIN_FREE_MB` (it waits for that much free memory before launching another). They are
meant to run one after another on the one GPU, from a frozen checkout, in the background.

| Script | What it runs | Seeds | Configurations | Writes to |
| --- | --- | --- | --- | --- |
| `cv_sweep.sh` | Regularisation: label smoothing, weight decay, head dropout, a cosine schedule, 20 stage-2 epochs, and the purge on and off | 0 | 8 | `runs/regularisation-sweep/` |
| `cv_confirm.sh` | The baseline, 20 epochs and the combined recipe again | 1 and 2 | 3 | `runs/regularisation-confirm/` |
| `cv_trial_grid.sh` | The recipe's own axes: unfreeze depth 4, 8 and 13; Adam at 1e-4; SGD at 1e-3 and 5e-4; RMSprop at 1e-4 and 3e-4 | 0 | 8 | `runs/trial-grid/` |
| `cv_optimizer_grid.sh` | The optimisers added later: NAdamW at 7e-5 and 1e-4, RAdam at 7e-5, Adafactor at 1e-3 and 1e-2 | 0 | 5 | `runs/optimizer-grid/` |
| `cv_aug_doses.sh` | Augmentation off, half the default dose, the default and double | 0 | 4 | `runs/augmentation-dose/` |
| `cv_confirm_leaders.sh` | The inherited recipe, Adam at 1e-4 and Adafactor at 1e-2 again | 1 and 2 | 3 | `runs/confirm-recipe/` |
| `cv_confirm_dose.sh` | The default dose and the half dose again | 1 and 2 | 2 | `runs/confirm-dose/` |

The unfreeze-depth-4 configuration in `cv_trial_grid.sh` is the inherited recipe itself, so it serves
as the anchor for that grid and for the optimiser and dose grids. It reproduced the earlier baseline at
exactly 0.9173, which is the check that adding the new options changed nothing for runs that do not use
them. The first grid, 40 runs, took 19.3 minutes at two configurations at a time.

**Each optimiser has its own learning-rate range.** SGD with momentum 0.9 at Adam's 7e-5 barely moves,
so a shared rate would measure the step size and report it as the optimiser. The grids pair each
optimiser with the range it is normally used in.

**A confirmation runs the baseline again.** A candidate re-run on new seeds with no baseline on those
same seeds is a second single measurement and not a paired comparison, so each `cv_confirm_*` script
includes the inherited setting as its anchor.

**Reading the result.** The scripts print mean accuracy per configuration, but the comparison to quote
is the paired one: `python scripts/paired_cv_diff.py runs/<experiment> --baseline <name>` gives the
per-fold difference, a 95% interval and how many folds improved, and it labels a configuration
distinguishable only when the interval excludes zero. Its limits apply to every table built from it:
the folds share most of their training data, so the intervals are optimistic; several configurations
against one baseline means one will look good by chance; and a recipe chosen on the test folds carries a
biased number, which is why the confirmation scripts exist.

**Checking the code against the procedure.** `python scripts/check_training_procedure.py .` inspects the
trainer and the newest run record, and exits non-zero when a required step is missing: an axis the
entry point does not expose, an augmentation dose fixed in a constant, a recipe field absent from the
record, no seed list, no always-the-largest-class baseline, a test set reachable from more than one call
site, deterministic kernels forced by default, a loose result or file at the top of `runs/`, or a layout rule the code does not enforce. It reports 19 of 19 checks passing here. It exists because a procedure
written only as prose was read and then not applied: the sweep that came first varied the regularisers
and left the unfreeze depth, the optimiser and the stage-2 rate at inherited values, and nothing failed.

## Layout of `runs/`

`runs/` holds one folder per experiment, and every cross-validation experiment has the same shape inside:

```text
runs/
  single-split/             the first runs, on the single group split
    gpu-seed-0 ... gpu-seed-3, cpu-seed-0     one folder each: model.pt and run.json
  regularisation-sweep/     the eight-configuration regularisation sweep
  regularisation-confirm/   its confirmation on seeds 1 and 2
  trial-grid/               unfreeze depth, optimiser and stage-2 rate
  optimizer-grid/           NAdamW, RAdam and Adafactor
  augmentation-dose/        augmentation off, half, default and double
  confirm-recipe/           the two recipe candidates again on seeds 1 and 2
  confirm-dose/             the half dose again on seeds 1 and 2
```

Inside a cross-validation experiment:

```text
runs/trial-grid/
  cv-grid-unf4/             one folder per configuration
    cv.json                 the recipe, the per-fold results and the pooled confusion matrix
    fold0/seed0/            one folder per fold and seed: run.json, model.pt, fingerprint.json
  logs/
    run.log                 the script's own output
    cv-grid-unf4.log        one log per configuration
  summary.txt               what the script printed at the end
```

**The layout is enforced, not only defaulted.** A script default that points at the right folder does
not stop `--out runs/cv-x` from recreating the flat layout, which is how `runs/` reached 84 entries, so
three things hold it in place:

- *The code refuses.* `totbb.training.layout` rejects an output directory that is `runs/` itself or sits directly
  inside it. `python -m totbb.training.train`, `python -m totbb.training.crossval`, `fine_tune` and `cross_validate` all
  apply it before doing any work, and the commands exit with status 2 and a message that names the shape
  to use. The rule is narrow on purpose: only a path directly inside a folder named `runs` is refused, so
  scratch folders and test directories are untouched.
- *The scripts share one launcher.* All seven source `scripts/lib/grid.sh`, which holds the scheduling
  and the layout once. A script sets `EXPERIMENT` (and `SEEDS` when it is not 0) and calls `launch`, and
  the library refuses `RUNS=runs`. Before the library, the same code was copied into every script, and a
  bug fixed in three of them survived in the fourth.
- *The checker fails.* `scripts/check_training_procedure.py` reports a loose result or file at the top of
  `runs/`, and a layout rule that the code does not enforce.

A new experiment is therefore a short script:

```bash
EXPERIMENT=my-experiment
source "$(dirname "$0")/lib/grid.sh"
launch first-config --purge 0.85
wait
```

Point `paired_cv_diff.py` at one experiment folder, since it compares the
configurations inside it. `runs/` is gitignored, so reorganising it is not protected by git: moving a
folder does not break `--resume`, because a fingerprint holds the recipe, the seed, the purge setting and
the frames and no path, but record what you moved.

**A resume can be refused for a good reason.** The fingerprint includes the whole resolved recipe, so
adding an option to `fine_tune` changes the recipe of every later run even when the default leaves the
behaviour unchanged. Runs finished before the augmentation settings were added lack those four keys, and
`--resume` on them stops with "what differs: recipe" and names the fold. They are still valid results,
they just cannot be resumed under the newer code, and the refusal is the check doing its job.

## Run record

A run's `run.json` holds the recipe (backbone, pretrained flag, unfreeze depth, learning rates, epochs, batch size, seed, input size, torch version), the selection rule and best validation accuracy, test loss, accuracy, macro F1 score (the mean of the per-class harmonic mean of precision and recall) and confusion matrix, the per-epoch history and the diagnostics list. A run record may also hold a `calibration` block (`method`: `temperature`, the fitted `temperature`, `fit_on: validation`, and `frames`: 767); `load_model` defaults to `T = 1.0` when the block is absent, and `predict` divides the logits by `T` before the softmax, skipping that division at 1.0. `model.pt` is the state dictionary of the selected checkpoint. A record also stores the optimiser and the augmentation settings (`recipe.optimizer`, and `recipe.augment` with `on`, `rotation_deg`, `zoom` and `shift`), so a grid row can be read back later. In a cross-validation `cv.json`, `recipe` holds only the options typed on the command line, and `effective_recipe` holds the resolved recipe with every value, defaults included; read the second when you need to know what actually ran. Every record also carries `diagnostics_clean` (training and validation accuracy with augmentation off, and the gap in points), `recipe` entries for the regularisation settings, and `pipeline` (cache hits and misses). The layout of `runs/` is described above, and the results are in `progress.md`.

## Seeding and reproducibility

`seed_everything` seeds Python, NumPy and Torch. It leaves the GPU kernels free to vary unless `--deterministic` is passed (`python -m totbb.training.train`, and `python -m totbb.training.crossval`, which forwards it), so two runs of one recipe and one seed finish with slightly different accuracies: three repeats of seed 0 scored 0.9060, 0.9239 and 0.9239 on the single split. With `--deterministic` a rerun repeats exactly, and the tests use it to compare two code paths bit for bit. Because every run is one draw, a recipe is quoted as the mean over repeats with its spread, and recipes are compared by the per-fold paired difference. The record stores `recipe.deterministic`, so a number can be traced to the mode that produced it. See `progress.md`.

## The live camera code

`capture`, `background`, `silhouette`, `normalise`, `live`, `probe`, `clip` and `extract` form a separate webcam pipeline: empty-scene model, foreground segmentation, largest region, the same crop-pad-resize normaliser. It was built for the abandoned self-recording plan. It is not the data source and no stage above reads its output. By its docstring, `extract` writes a manifest in the same schema, so `dataset.read_manifest` could read camera data, and `--split session` exists for that case. The only live module the public path shares in spirit is `normalise` (see the duplicate note in [data-cleaning.md](03-data-cleaning.md)). No result in this project is a webcam accuracy.
