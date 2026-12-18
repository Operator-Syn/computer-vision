<!-- Generated from notebooks/01-method.ipynb. Edit the notebook, not this file. -->

# Results records and figures

The experiments write their results into `runs/`. That folder is not kept in version control: it holds model
weights of a few gigabytes, and the working copy is not the place for them. Two small scripts separate the
part worth keeping from the part that can be regenerated. This page describes both, and the rule that keeps
the figures honest.

The rule is simple: a figure draws numbers that are already in a record. It does not re-score a model, does
not recompute a metric and does not fill a gap with an estimate. If a record is missing, the script stops
instead of drawing an empty plot.

## Keeping the records

A record is one of four small JSON files a run leaves behind: `run.json`, `cv.json`, `curve.json` or
`fingerprint.json`. Everything else in `runs/` is output I can regenerate: model weights, logs, tables,
thumbnails. I keep the four names and nothing else.

A calibrated run's `run.json` also holds a `calibration` block with the temperature fitted on the validation frames, and `predict` applies it when scoring a frame.

To copy them into the repository:

```bash
.venv/bin/python scripts/export_records.py --runs runs --out results
```

The copy keeps the relative path of each file, so `runs/descriptors/cv-raw_iou/cv.json` becomes
`results/descriptors/cv-raw_iou/cv.json`, and the two trees can be read side by side. The command prints how
many files it copied and how many bytes they hold. Running it again copies nothing that is already there and
says so, which makes it safe to run before every commit.

The copy also rewrites the folder the command is run from. Some records hold that folder as an absolute path,
because a run was given its input that way; the prefix is replaced with nothing, so a record naming
`/home/…/runs/single-split/final` is written with `runs/single-split/final` instead. I decode the record as
UTF-8, replace the prefix and encode it again, and nothing else in the file changes, byte for byte. A record
that is not valid UTF-8 is refused instead of copied raw. If a copied record still names an absolute path
under a home directory, the command copies it unchanged and prints one warning line with the first such file
and how many there are: that path belongs to no working tree, so I keep the record faithful and decide about
it before publishing.

To see what would be copied without touching the folder:

```bash
.venv/bin/python scripts/export_records.py --runs runs --out results --dry-run
```

The dry run prints each relative path and the total, and writes nothing.

The script refuses a `--runs` or `--out` that resolves outside the folder it is run from. It resolves symlinks
and `..` before deciding, and it does not follow a symlink inside `runs/` that points elsewhere. That way a
record outside the results tree cannot be copied in by mistake, and a link cannot make the script read or
write somewhere it was not pointed at. If a folder cannot be written, for example because it is read-only,
the command prints one line naming the file it could not copy and the reason, exits with status 2, and leaves
no half-written record behind.

## Regenerating the figures

The figures in `docs/images/` are drawn from the records by one command, run from the repository root:

```bash
.venv/bin/python scripts/make_figures.py --root . --out docs/images
```

The script creates `docs/images/` if it is not there, then writes six files with fixed names. It reads every
record it needs before it draws anything, so a missing record leaves the folder untouched: the command prints
the missing path and exits with status 2. Running it again overwrites the six files.

## What each figure draws

| File | Record it reads | What it shows |
| --- | --- | --- |
| `confusion-network.png` | `runs/confirm-crossed/cv-conf-e20-u8-adam-1e4/cv.json`, key `pooled_confusion_matrix` | Pooled confusion matrix of the final network recipe, rows the true pose and columns the predicted one. Colour is the share of the true pose and each cell also shows the raw count. The title names the method and the recipe it read from the record: stage-2 epochs, open blocks, optimiser and learning rate. Under the title come the frame count and, where the record pools several seeds, the seed count and the prediction total. |
| `confusion-raw-iou.png` | `runs/descriptors/cv-raw_iou/cv.json` | The same matrix for raw pixel IoU. The title calls it a descriptor and gives the descriptor's name from the record, then the frame count. |
| `confusion-turning-dtw.png` | `runs/descriptors/cv-turning_dtw/cv.json` | The same matrix for the turning-angle signature, aligned by dynamic time warping. Its title gives that descriptor's name from the record. |
| `adaptation-curves.png` | `runs/adaptation/cnn-a-lr1e-5-u1-test/curve.json`, `runs/adaptation/cnn-b-lr1e-4-u8-test/curve.json`, `runs/adaptation/descriptors-test/curve.json` | Two panels. The left one shows mean accuracy against the number of adaptation frames N, for the two network recipes and the four descriptors, with a band of one sample standard deviation over the draws. The right one repeats only the two network curves, with the y axis zoomed to their values and a margin; its title says the axis is zoomed. The full range hides how much the two network recipes differ, and the narrow panel shows it. |
| `recipe-ranking.png` | `runs/crossed-grid/cv-*/cv.json`, key `accuracy_mean` | One dot per recipe, ranked by mean accuracy with the best at the top. The inherited recipe is drawn in a second colour and labelled. The x axis starts just below the lowest mean rather than at zero, because the recipes lie in a narrow band and a zero-based axis would draw them as a row of identical bars; the axis label states the value the axis starts at, taken from the data. |
| `training-curve.png` | `runs/single-split/final/run.json`, key `history` | Training and validation accuracy per epoch for the final model. A dashed line marks where the backbone was unfrozen. |

Reading the data and drawing it are separate steps in the script. The reading functions return the series and
can be checked without touching a canvas; the drawing functions take the series and a path. A test can
therefore assert that a plotted mean equals the value in the record. Each figure is also held to its own
record: the tests build one synthetic record for every source, with different values in each, and each test
changes a single source record to prove that one figure and no other changes. The confusion titles and the
ranking axis label are built by their own functions, so a test can read the text the figure will carry
without inspecting the image.

## Why the figures compute nothing

A figure is a second place where a number can go wrong. If the figure recomputed an accuracy from individual
predictions while the text quoted the pooled value, the two would drift, and the drift would be invisible
until someone compared them. So the figures read only the fields the run recorded: the pooled matrix, the
per-N mean and spread, the cross-validated mean, the epoch history. When a record needs a quantity it does
not hold, the answer is a new record, not a calculation inside the plot.
