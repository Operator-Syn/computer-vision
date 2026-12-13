# Pipeline

This is the whole path from download to run record, with the exact command for each stage.
In: the public corpus as JPEGs (see [data-acquisition.md](02-data-acquisition.md)).
Out: `runs/<name>/model.pt` and `runs/<name>/run.json`, one per training run.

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
| Ingest and clean | `public.py` | `python -m totbb.public --root data/silhouettes --out captures/public --manifest captures/manifest.csv` |
| Audit | `audit.py` | `uv run python -m totbb.audit --manifest captures/manifest.csv` |
| Train, central processing unit (CPU) | `train.py` | `uv run --group train python -m totbb.train --manifest captures/manifest.csv --split group --out runs/<name>` |
| Train, graphics processing unit (GPU) | `train.py` | `PYTHONPATH=src .venv-gpu/bin/python -u -m totbb.train --manifest captures/manifest.csv --split group --device cuda --out runs/<name>` |
| Tests | `tests/` | `uv run --group train pytest` (86 pass; I ran them) |

The split is not a separate command. `audit` and `train` both call `dataset.split_groups` (or `dataset.split`) on the manifest, and the split is deterministic, so both see the same partition.

## Directory roles

| Directory | Holds | In git |
| --- | --- | --- |
| `data/` | raw downloads and extracted corpora | no |
| `captures/` | canonical masks and `manifest.csv`, which the model consumes | no |
| `runs/` | model weights and run records | no |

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

On the real manifest, group mode gives train 3,059, validation 767, adaptation pool 527 and test 447 frames (2,211, 553, 346 and 345 groups), as recorded in `docs/course/02-progress.md`.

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

Full recipe and its sources are in [training-process.md](05-training-process.md). What matters for the pipeline:

- **Input.** The 128x128 mask is read as grayscale, upsampled to 224x224 with nearest-neighbour, scaled to 0 to 1, replicated to 3 channels and normalised with the ImageNet mean and standard deviation.
- **Augmentation** (`augment.py`) runs on the training set only, after the upsample, so it works on the 224x224 image. Horizontal flip (probability 0.5), rotation within 8 degrees, zoom within 8%, shift within 4%, and a one-pixel dilation or erosion with probability 0.25. Warps use nearest-neighbour and the result is re-binarised to 0 and 255. The generator is seeded from `--seed`.
- **Stages.** Stage 1 trains the head only (Adam, 1e-3, 5 epochs). Stage 2 restores the best stage-1 weights, unfreezes the last 4 of 13 feature blocks, and trains with Adam at 7e-5 for 10 epochs. No early stopping. Checkpoints are chosen by validation accuracy. The test set is scored once at the end.
- **Warnings** written to the run record and printed: training accuracy at or above 0.99 while validation never passed 0.30 (memorisation), and fewer than 32 training frames.

| Flag | Default |
| --- | --- |
| `--manifest` | `captures/manifest.csv` |
| `--out` | `runs/train` |
| `--seed` | 0 |
| `--unfreeze-blocks` | 4 (allowed 0 to 13) |
| `--stage1-epochs` | 5 |
| `--stage2-epochs` | 10 |
| `--stage2-lr` | 7e-5 |
| `--batch-size` | 32 |
| `--device` | `cpu` |
| `--split` | `group` |
| `--no-pretrained` | off; trains from random weights |
| `--smoke` | off; synthetic shapes instead of the manifest |

**`--smoke` works with the default split.** Smoke records are two synthetic sessions, not near-duplicate groups, so smoke mode always uses the session split. Before this was fixed, `python -m totbb.audit --smoke` and `python -m totbb.train --smoke` stopped with `ValueError: need at least 10 groups for a group split, found 2`.

## Run record

`runs/<name>/run.json` holds the recipe (backbone, pretrained flag, unfreeze depth, learning rates, epochs, batch size, seed, input size, torch version), the selection rule and best validation accuracy, test loss, accuracy, macro F1 score (the mean of the per-class harmonic mean of precision and recall) and confusion matrix, the per-epoch history and the diagnostics list. `model.pt` is the state dictionary of the selected checkpoint. `runs/` also holds `gpu-seed-1`, `gpu-seed-2` and `gpu-seed-3` records; their results are not summarised in the other docs and are not quoted here.

## Seeding and reproducibility

`seed_everything` seeds Python, NumPy and Torch and requests deterministic algorithms with `warn_only=True`, so a nondeterministic operation warns and does not stop the run. A seeded rerun matches exactly: seed 1 was run twice on the GPU on the real data and gave the same test accuracy, the same confusion matrix and the same per-epoch losses. Different seeds do not match: four seeds of the same recipe scored 0.899 to 0.924 (mean 0.909, standard deviation 0.011), so a single run is one draw and the result is quoted as the mean. See `docs/course/02-progress.md`.

## The live camera code

`capture`, `background`, `silhouette`, `normalise`, `live`, `probe`, `clip` and `extract` form a separate webcam pipeline: empty-scene model, foreground segmentation, largest region, the same crop-pad-resize normaliser. It was built for the abandoned self-recording plan. It is not the data source and no stage above reads its output. By its docstring, `extract` writes a manifest in the same schema, so `dataset.read_manifest` could read camera data, and `--split session` exists for that case. The only live module the public path shares in spirit is `normalise` (see the duplicate note in [data-cleaning.md](03-data-cleaning.md)). No result in this project is a webcam accuracy.
