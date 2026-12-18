# Think Outside the Bounding Box

A study of four body postures recognised from binary silhouettes: standing, sitting, bending and lying. Four
hand-crafted shape descriptors are compared against a fine-tuned CNN on the same held-out frames. CSC173 Deep
Computer Vision, MSU-IIT.

The Python project is in [`final-project/`](final-project/): the code, the tests, the documents, the saved records
and the recorded demo. Start with [`final-project/README.md`](final-project/README.md), which has the results, the
demo and how to run it, and run every command from that folder.

## What each source file does

The package is [`final-project/src/totbb/`](final-project/src/totbb/). The fuller per-file listing, with the
`scripts/` folder, is under "Layout" in [`final-project/README.md`](final-project/README.md).

| Area | File | Purpose |
| --- | --- | --- |
| Data (`data/`) | `public.py` | Ingest the public silhouette dataset into canonical masks and a manifest |
| | `normalise.py` | Crop, pad and resize to the canonical 128x128 mask |
| | `dataset.py` | Manifest reading, the session split and the group-disjoint split |
| | `audit.py` | What a split can and cannot support: effective sample size, chance baseline, noise floor |
| | `purge.py` | Remove near-twin frames that straddle the train and held-out boundary |
| | `clip.py`, `extract.py` | Record raw video takes, then derive labelled masks from them offline |
| Training (`training/`) | `train.py` | Two-stage transfer fine-tuning, one-shot test, run record |
| | `augment.py` | Mask-safe augmentation |
| | `crossval.py` | Group k-fold cross-validation, resumable |
| | `adapt.py` | Adaptation cost: how many labelled frames from new groups a trained model needs |
| | `layout.py` | Where run output may be written |
| Baselines (`baselines/`) | `descriptors.py` | The four hand-made shape descriptors, each a distance between two masks |
| | `classical.py` | One-nearest-neighbour pose classification over those descriptors |
| Inference (`inference/`) | `predict.py` | Load a saved run and score one silhouette frame |
| | `calibration.py` | Single-temperature calibration of the network's confidence, fitted on validation frames |
| | `demo.py` | Replay a saved run over its own held-out frames, refusing a mismatch |
| Live camera (`camera/`) | `capture.py` | Camera frame source, warm-up, measured rate |
| | `background.py` | Empty-scene model and foreground segmentation |
| | `silhouette.py` | Largest-blob silhouette extraction |
| | `live.py` | Interactive preview beside the extracted silhouette |
| | `probe.py` | Headless measurement of the capture and segmentation stages |
| Interface (`interface/`) | `tui.py` | Interactive launcher: pick a command, fill its options, see and run the exact command |

The model weights are attached to the [latest release](https://github.com/Operator-Syn/computer-vision/releases/latest).
The code is released under the GNU General Public License, version 3 or later, in [`LICENSE`](LICENSE).

## Project site

The project site's source lives in [`site/`](site/) in this repository: the page, CSS, JS, images, replay frames
and replay video. [`.github/workflows/pages.yml`](.github/workflows/pages.yml) publishes `site/` to GitHub Pages
on pushes to `main` that touch `site/` or the workflow, and can also be run by hand with `workflow_dispatch`.
The site address is [https://operator-syn.github.io/computer-vision/](https://operator-syn.github.io/computer-vision/).
