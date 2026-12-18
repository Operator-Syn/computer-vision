# Repository map: totbb (Think Outside the Bounding Box)

Scope: the project in `final-project/`, a Python 3.12 package `totbb` under `final-project/src/totbb/`, built with `uv`
and `pytest`, formatted and checked with `ruff` and `basedpyright`. The git root holds `README.md`, `LICENSE`,
`final-project/`, the static project site source in `site/`, and the Pages deployment in
`.github/workflows/pages.yml`.

Path rules for this file, which `.agents/skills/onboarding/scripts/check_repository_map.py` enforces:

- Every path is written relative to the git root, in a code span. A path that does not exist, or a glob that matches
  nothing, fails the check.
- Paths under `final-project/runs/`, `final-project/captures/`, `final-project/data/`, `final-project/.venv/` and
  `final-project/.venv-gpu/` are local-only and git-ignored. They are allowed here but are never checked.
- A span ending in `/` indexes a whole folder. Source modules, documents, scripts and top-level tests must be indexed
  one by one; test folders, `final-project/results/` and `final-project/docs/images/` may be indexed as folders.
- This file holds routes and boundaries, not status. Test counts, results, open work and dates belong in the live
  checkout and in `final-project/progress.md`.

## Where to start for a task

Commands run from `final-project/`; that folder is what its own documents call "the repository root".

| Need | Start here | Follow with |
| --- | --- | --- |
| What the project is, claims and does not claim | `final-project/README.md`, `README.md` | `final-project/docs/method/01-method-overview.md`, `final-project/proposal.md` |
| Update or publish the project site | `site/index.html`, `.github/workflows/pages.yml` | `site/assets/css/site.css`, `site/assets/js/site.js`, `README.md`, `final-project/README.md` |
| Present the project site in a talk | `final-project/docs/demo/01-presentation-script.md` | `site/index.html`, `final-project/docs/demo/replay.mp4` |
| Install, Python version, tool configuration | `final-project/pyproject.toml`, `final-project/.python-version` | `final-project/uv.lock`, `final-project/.gitignore`, `final-project/docs/method/04-pipeline.md` (Environments) |
| Find or run a command | `final-project/src/totbb/__main__.py` | `final-project/tests/test_main.py`, the module the command names (see Commands below) |
| Ingest the public dataset, masks, manifest | `final-project/src/totbb/data/public.py`, `final-project/src/totbb/data/normalise.py` | `final-project/docs/method/02-data-acquisition.md`, `final-project/docs/method/03-data-cleaning.md`, `final-project/tests/data/test_normalise.py` |
| Split, audit, purge near-duplicates | `final-project/src/totbb/data/dataset.py`, `final-project/src/totbb/data/audit.py`, `final-project/src/totbb/data/purge.py` | `final-project/docs/method/04-pipeline.md` (Split, Audit), `final-project/tests/data/test_dataset.py`, `final-project/tests/data/test_audit.py`, `final-project/tests/data/test_purge.py`, `final-project/tests/test_split_record.py` |
| Train one model | `final-project/src/totbb/training/train.py`, `final-project/src/totbb/training/augment.py` | `final-project/docs/method/05-training-process.md`, `final-project/tests/training/test_train.py`, `final-project/tests/training/test_augment.py`, `final-project/tests/training/test_prefetch.py`, `final-project/tests/training/test_pipeline_equivalence.py` |
| Cross-validate, sweep, compare recipes | `final-project/src/totbb/training/crossval.py`, `final-project/scripts/lib/grid.sh` | `final-project/scripts/cv_*.sh`, `final-project/scripts/paired_cv_diff.py`, `final-project/docs/method/04-pipeline.md` (Cross-validation, Sweep and grid scripts), `final-project/tests/training/test_crossval.py` |
| Where run output may be written | `final-project/src/totbb/training/layout.py` | `final-project/tests/training/test_layout.py`, `final-project/docs/method/04-pipeline.md` (Layout of the runs folder) |
| Check the trainer against the procedure | `final-project/scripts/check_training_procedure.py` | `final-project/tests/scripts/test_check_training_procedure.py`, `final-project/docs/method/04-pipeline.md` |
| Adaptation cost on held-out frames | `final-project/src/totbb/training/adapt.py` | `final-project/scripts/adapt_select.sh`, `final-project/scripts/adapt_final.sh`, `final-project/docs/method/10-adaptation.md`, `final-project/tests/training/test_adapt.py` |
| Hand-crafted descriptors and the nearest-neighbour baseline | `final-project/src/totbb/baselines/descriptors.py`, `final-project/src/totbb/baselines/classical.py` | `final-project/docs/method/08-descriptors.md`, `final-project/tests/baselines/test_descriptors.py`, `final-project/tests/baselines/test_classical.py` |
| Load a saved run and score a frame | `final-project/src/totbb/inference/predict.py`, `final-project/src/totbb/inference/calibration.py` | `final-project/tests/inference/test_predict.py`, `final-project/tests/inference/test_calibration.py`, `final-project/src/totbb/training/train.py` (what a run writes) |
| Fit and record the confidence temperature | `final-project/scripts/fit_temperature.py` | `final-project/src/totbb/inference/calibration.py`, `final-project/src/totbb/inference/predict.py`, `final-project/tests/scripts/test_fit_temperature.py` |
| Replay demo and its held-out check | `final-project/src/totbb/inference/demo.py` | `final-project/docs/method/09-demo.md`, `final-project/docs/demo/replay.mp4`, `final-project/tests/inference/test_demo.py` |
| Interactive launcher for every command | `final-project/src/totbb/interface/tui.py` | `final-project/tests/interface/test_tui.py`, `final-project/src/totbb/__main__.py`, `final-project/README.md` |
| Live camera preview, label and log | `final-project/src/totbb/camera/live.py` | `final-project/src/totbb/camera/capture.py`, `final-project/src/totbb/camera/background.py`, `final-project/src/totbb/camera/silhouette.py`, `final-project/src/totbb/camera/probe.py`, `final-project/tests/camera/`, `final-project/docs/camera/01-pose-guide.md` |
| Record raw takes, derive masks from them | `final-project/src/totbb/data/clip.py`, `final-project/src/totbb/data/extract.py` | `final-project/docs/camera/02-recording-plan.md`, `final-project/tests/data/test_clip.py`, `final-project/tests/data/test_extract.py` |
| Training speed, where an epoch's time goes | `final-project/docs/method/07-throughput.md` | `final-project/scripts/profile_input_pipeline.py` |
| Saved records, results tables, figures | `final-project/docs/method/11-results-records.md` | `final-project/scripts/export_records.py`, `final-project/scripts/results_tables.py`, `final-project/scripts/make_figures.py`, `final-project/results/`, `final-project/docs/images/`, `final-project/tests/scripts/test_export_records.py`, `final-project/tests/scripts/test_figures.py` |
| What a confidence cutoff hides and keeps on the held-out frames | `final-project/scripts/confidence_table.py` | `final-project/src/totbb/inference/demo.py`, `final-project/src/totbb/inference/predict.py`, `final-project/tests/scripts/test_confidence_table.py` |
| Read or explain a figure | `final-project/docs/method/12-reading-the-figures.md` | `final-project/docs/images/`, `final-project/scripts/make_figures.py` |
| Look up a measured number or a past decision | `final-project/progress.md` | `final-project/docs/method/06-experiment-log.md`, `final-project/results/` |
| Edit a method document, or change how the documents are produced | `final-project/notebooks/01-method.ipynb`, `final-project/notebooks/README.md` | `final-project/scripts/export_method_docs.py`, `final-project/scripts/setup_notebook_filters.py`, `final-project/scripts/nbstripout_safe.py`, `final-project/tests/scripts/test_export_method_docs.py`, `final-project/tests/scripts/test_setup_notebook_filters.py` |
| Add, move or rename a module | `final-project/tests/test_layout_areas.py`, `final-project/src/totbb/__main__.py` | the area package under `final-project/src/totbb/`, `final-project/tests/test_main.py` |
| Edit a document | `final-project/README.md` (its Layout section lists every document) | the document's own folder under `final-project/docs/` |

## Commands

`python -m totbb <command>` forwards to the module below as `__main__`. The table is `MODULES` in
`final-project/src/totbb/__main__.py`; the checker fails when a command is missing from this list.

| Command | Module |
| --- | --- |
| `adapt` | `final-project/src/totbb/training/adapt.py` |
| `audit` | `final-project/src/totbb/data/audit.py` |
| `classical` | `final-project/src/totbb/baselines/classical.py` |
| `clip` | `final-project/src/totbb/data/clip.py` |
| `crossval` | `final-project/src/totbb/training/crossval.py` |
| `demo` | `final-project/src/totbb/inference/demo.py` |
| `extract` | `final-project/src/totbb/data/extract.py` |
| `live` | `final-project/src/totbb/camera/live.py` |
| `probe` | `final-project/src/totbb/camera/probe.py` |
| `public` | `final-project/src/totbb/data/public.py` |
| `purge` | `final-project/src/totbb/data/purge.py` |
| `train` | `final-project/src/totbb/training/train.py` |
| `tui` | `final-project/src/totbb/interface/tui.py` |

## Source and test layout

Six areas under `final-project/src/totbb/`, each a docstring-only package. Tests mirror them.

| Area | Source folder | Tests | Remaining modules |
| --- | --- | --- | --- |
| Data | `final-project/src/totbb/data/` | `final-project/tests/data/` | `final-project/src/totbb/data/__init__.py` |
| Training | `final-project/src/totbb/training/` | `final-project/tests/training/` | `final-project/src/totbb/training/__init__.py` |
| Baselines | `final-project/src/totbb/baselines/` | `final-project/tests/baselines/` | `final-project/src/totbb/baselines/__init__.py` |
| Inference | `final-project/src/totbb/inference/` | `final-project/tests/inference/` | `final-project/src/totbb/inference/__init__.py` |
| Camera | `final-project/src/totbb/camera/` | `final-project/tests/camera/` | `final-project/src/totbb/camera/__init__.py` |
| Interface | `final-project/src/totbb/interface/` | `final-project/tests/interface/` | `final-project/src/totbb/interface/__init__.py` |

Package root: `final-project/src/totbb/__init__.py`. Scripts are tested in `final-project/tests/scripts/`.

## Boundaries and pitfalls

Each of these is visible in the checkout; open the cited file before relying on it.

- **Run from `final-project/`.** Its README says every command runs there. The git-root `README.md` is a pointer plus a
  one-line-per-module table.
- **Local-only data.** `final-project/runs/`, `final-project/captures/` and `final-project/data/` are git-ignored
  (`final-project/.gitignore`). A fresh clone has none of them. Tests that need the manifest skip without it
  (`final-project/tests/training/test_adapt.py`).
- **The manifest's `session` column is the near-duplicate group id** on the public data; the split keeps whole groups on
  one side (`final-project/docs/method/03-data-cleaning.md`, `final-project/src/totbb/data/dataset.py`).
- **The test half is scored once and the split is deterministic.** `--seed` changes training, not the split
  (`final-project/docs/method/04-pipeline.md`).
- **Training is not deterministic by default.** `--deterministic` is opt-in, and the procedure checker fails a trainer
  that forces it. Quote a recipe as a mean over repeats and compare by the per-fold paired difference
  (`final-project/docs/method/04-pipeline.md`, `final-project/scripts/paired_cv_diff.py`).
- **`cv.json` has two recipe fields.** `recipe` holds only the options typed on the command line; read
  `effective_recipe` for what ran (`final-project/docs/method/04-pipeline.md`, Run record).
- **Run folders are laid out by rule.** Results go in `runs/<experiment>/...`, never directly in `final-project/runs/`;
  `final-project/src/totbb/training/layout.py` refuses it, and the sweep scripts share `final-project/scripts/lib/grid.sh`.
- **The method documents are generated.** The twelve `final-project/docs/method/*.md` files are exported from
  `final-project/notebooks/01-method.ipynb`: edit the notebook, then run `final-project/scripts/export_method_docs.py`.
  A hand edit to a document is reported by its `--check` mode and by `final-project/tests/scripts/test_export_method_docs.py`.
  The notebook is committed without outputs through a git filter that each clone registers once with
  `final-project/scripts/setup_notebook_filters.py` (`final-project/notebooks/README.md`).
- **Heavy jobs.** The sweep and adaptation scripts and `final-project/scripts/profile_input_pipeline.py` train on a CUDA
  device from a separate environment (`final-project/.venv-gpu/`, documented in
  `final-project/docs/method/04-pipeline.md`). Training, cross-validation and adaptation are long runs.
- **The live label is a demo, not a result.** `final-project/src/totbb/camera/live.py` draws the caption
  `demo, not a measured result` on every labelled frame, and the README claims no webcam accuracy. Keep both.
- **Plans differ from what was built.** `final-project/proposal.md` planned a self-recorded dataset; the
  project used a public dataset (`final-project/docs/method/02-data-acquisition.md`). The camera and recording documents
  under `final-project/docs/camera/` describe a reference pipeline, not the data source.
- **Weights are not in the repository.** `final-project/results/` holds the small JSON records only; the model file is a
  release asset (`final-project/docs/method/11-results-records.md`, `final-project/README.md`).
- **Image files are ignored outside `final-project/docs/`** (`final-project/.gitignore`), so a new figure under `final-project/docs/images/`
  is tracked and one anywhere else is not.
- **Test basenames must be unique.** There is no `conftest.py` and no test `__init__.py`; the layout test enforces it
  (`final-project/tests/test_layout_areas.py`). A new module also goes into that file's area tables, and a new command into
  `COMMANDS` and `MODULES` in `final-project/src/totbb/__main__.py`.
- **An ignore rule can hide a new source file.** `final-project/.gitignore` anchors its rule as `/data/`, so it only
  matches `final-project/data/`. A personal rule such as a bare `data` in `.git/info/exclude` also matches
  `final-project/src/totbb/data/`: a file created there sits on disk, passes local tests, and is missing from a clone.
  `git status --short --ignored` shows it; the checker fails on ignored source files.
- **Documents are named with two digits, a hyphen and a name, inside purpose folders**; the `final-project/docs/` root holds no markdown. A few documents
  lag the code (for example the Layout list in `final-project/README.md` stops at document 11), so verify against the
  tree.

## Quality gate

`ruff` (line length 120) and `basedpyright` (standard mode, over `src`, `tests` and `scripts`) are configured in
`final-project/pyproject.toml`; `pytest` runs `final-project/tests/` with `src` on the path. The training dependencies
(`torch`, `torchvision`) are a separate `uv` group, so an environment without them cannot import the training modules.
