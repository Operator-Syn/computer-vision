<!-- Generated from notebooks/01-method.ipynb. Edit the notebook, not this file. -->

# Data cleaning

This step turns the raw silhouette images (Joint Photographic Experts Group, JPEG) into 128x128 binary masks, groups near-duplicate frames, and writes a manifest.
In: `data/silhouettes/<class>/*.jpg` (see [data-acquisition.md](02-data-acquisition.md)).
Out: `captures/public/<class>/NNNNN.png` and `captures/manifest.csv` (comma-separated values, CSV), 4,800 rows.

All of it is `src/totbb/data/public.py`:

```bash
python -m totbb.data.public --root data/silhouettes --out captures/public --manifest captures/manifest.csv
```

Run it from the repository root. The manifest stores mask paths exactly as `--out` was given (`captures/public/standing/00000.png`), and `train` and `audit` read them without a root, so they resolve against the current directory.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--root` | `data/silhouettes` | dataset folder, one directory per class |
| `--out` | `captures/public` | where masks are written |
| `--manifest` | `captures/manifest.csv` | manifest to write |
| `--threshold` | 0.85 | grouping intersection over union (IoU) |

The command prints a JavaScript Object Notation (JSON) summary: frames and groups per class, totals, the manifest path and the threshold.

## The steps, in order

| # | Step | What the code does |
| --- | --- | --- |
| 1 | Skip bad files | `cv2.imread` as grayscale. A file that does not decode is skipped, and so is a frame with no figure pixels. None were skipped here: 1,200 kept per class. |
| 2 | Threshold | The figure is the DARK region: pixel `< 127` is foreground. Polarity is an explicit constant (`FIGURE_IS_DARK`), because live camera masks are the opposite. |
| 3 | Crop | Crop to the bounding box of the foreground. |
| 4 | Pad to a square | Pad the shorter side with zeros, centred. Never stretch, because aspect ratio is part of the class signal: a lying figure stays long. |
| 5 | Resize | 128x128 with `cv2.INTER_AREA`. |
| 6 | Re-binarise | Back to 0 or 255. |
| 7 | Signature | Resize the mask to 32x32 with `INTER_AREA`, threshold at 127, flatten to 1,024 floats. |
| 8 | Group | Greedy near-duplicate grouping at IoU 0.85, per class (below). |
| 9 | Write | Portable Network Graphics (PNG) masks and the manifest. |

Details that matter when reading the code:

- Only `.jpg`, `.jpeg` and `.png` files are read, matched case-insensitively, in sorted filename order, without recursion into subdirectories.
- A missing class directory raises `FileNotFoundError`. It means the wrong root was passed, not an empty dataset.
- Step 6 is `(resized > 0) * 255` on an area-resized 0/1 image. A pixel survives when its rounded value is 1, which is roughly when at least half of it was covered. Other docs say "re-binarise at 127". The live normaliser does threshold at 127 on a 0/255 image; this path does not. I have not measured whether the two rules give different masks.
- Before writing, the importer deletes every `*.png` already in `captures/public/<class>/`, so a re-run replaces the masks and never mixes old and new.
- Mask filenames are `NNNNN.png`, numbered by position in the sorted list of kept files. The manifest does not record the source filename, so tracing a mask back to its JPEG means repeating the sorted order.
- The summary's `frames` is the count kept. The `ingest` docstring says it reports skipped frames, but the returned dictionary has no skipped count. The only evidence that nothing was skipped is 1,200 kept per class from 1,200 source files per class.

## A first-pass bug

The first similarity measurement assumed a bright figure. In this dataset 76% to 90% of each frame is above 127, so it compared background with background and produced meaningless numbers. Looking at the images and the pixel statistics (mean 193 to 230, 76% to 90% of pixels above 127) exposed it. Lesson: look at the data before trusting a metric.

## Near-duplicate grouping

Frames of one posture are often close copies, and a copy in test next to its twin in training measures memorisation. So frames are grouped before splitting.

How `group_frames` works:

- The first frame of a group is its representative.
- A new frame is compared with every representative, and it joins the most similar one if the IoU is strictly above the threshold. Otherwise it starts a new group. (The docstring says "the first group it is similar enough to"; the code takes the best match.)
- Order matters, so the importer sorts files first. The result is deterministic for a given dataset.
- Grouping runs separately for each class, so a group cannot hold two classes by construction. The "0 groups with more than one class" figure below is therefore true by design. It does not test whether two classes share near-identical silhouettes across the class boundary.
- Group ids are numbered across classes in scan order (standing, sitting, bending, lying) and stored in the manifest as `g000000`, `g000001`, and so on.

Measured on this dataset:

| Measurement | Value |
| --- | --- |
| Byte-identical files (SHA-256) | 1 pair in 4,800 (4,799 distinct hashes). Not removed. No code in the repository computes hashes. |
| Groups at IoU 0.85 | 3,455 from 4,800 frames |
| Groups per class | standing 749, sitting 884, bending 754, lying 1,068 |
| Frames in a group of 2 or more | 1,883 (39%) |
| Groups containing more than one class | 0 (true by construction; grouping runs per class) |
| Cross-class pairs above 0.95 / 0.90 / 0.85 IoU | 1 / 4 / 128, out of 4,800 frames (the real label-consistency check) |
| Frames skipped at ingestion (unreadable or blank) | 0 |
| Distinct shapes in a 60-frame sample at IoU 0.80 | standing 48, sitting 58, bending 50, lying 59 |
| Mean IoU within a class, 128x128, right polarity | 0.34 to 0.50 |
| Mean IoU across classes | 0.19 to 0.30 |

The 0.80 sample shows the set is varied and not one silhouette repeated. The within-class against across-class IoU shows the classes are separable by shape overlap.

Group size distribution (size: groups):

| Size | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Groups | 2,917 | 293 | 83 | 48 | 30 | 20 | 23 | 10 | 10 | 2 | 7 | 5 | 3 | 2 | 1 | 1 |

I recomputed the group count, the 1,883 figure and this distribution from `captures/manifest.csv`, and they match.

## Known weakness: twins can escape across the split

Grouping compares a frame only with each group's first frame. A frame close to a later member of a group can fail to match, start its own group, and so land on the other side of the split from its twin. The test set shows how much this happens. Each test frame was compared with its nearest training frame:

| Nearest training frame, IoU | Test frames | Share | graphics processing unit (GPU) run accuracy |
| --- | --- | --- | --- |
| below 0.70 | 117 | 26.2% | 0.880 |
| 0.70 to 0.75 | 80 | 17.9% | 0.938 |
| 0.75 to 0.80 | 78 | 17.4% | 0.949 |
| 0.80 to 0.85 | 99 | 22.1% | 0.960 |
| 0.85 or above | 73 | 16.3% | 0.904 |

Accuracy on the 275 test frames with no training neighbour above 0.80 is 0.916, against 0.924 overall. So the leak is not inflating the score. The accuracy is lowest where neighbours are far away and not where they are close. The script that produced this table is not in the repository.

Linking every pair above a threshold, transitively (connected components), was tried and it chains:

| IoU | Groups | Largest group |
| --- | --- | --- |
| 0.95 | 4,365 | 11 |
| 0.90 | 3,731 | 23 |
| 0.85 | 3,208 | 345 |
| 0.80 | 2,565 | 769 |

At 0.85 one group would hold 345 frames, so the transitive version is not a usable replacement. The code keeps the greedy grouping.

The fix is to purge from the held-out sets any frame whose nearest training frame is at or above 0.85 IoU, or alternatively the training frames that have a twin there. `totbb.data.purge` does both (`python -m totbb.data.purge --manifest captures/manifest.csv --threshold 0.85`) and then re-measures the survivors with an independent comparator. On the real split, `heldout` mode removes 73 test frames (447 to 374) and `train` mode removes 307 training frames. `crossval` and `train` take it as `--purge 0.85`. Purging does not remove a test frame's twins in validation or in the adaptation pool; it measures them and reports the count.

## One transform in two places

`public.canonicalise` repeats the crop, pad and resize logic of `normalise.canonical_mask`. The code in `public.py` does not import `normalise`. It is a known duplicate. The two exist because their inputs differ:

| | `public.canonicalise` | `normalise.canonical_mask` |
| --- | --- | --- |
| Input | raw 2-D grayscale image, figure dark | a live `Silhouette`, mask already 0/255 foreground |
| Thresholds the figure | yes, `< 127` | no |
| Empty figure | returns all zeros | raises `ValueError` |
| Padding | NumPy, centred | `cv2.copyMakeBorder`, centred, remainder to bottom and right |
| Re-binarise | `> 0` on a 0/1 image | `THRESH_BINARY` at 127 on 0/255 |
| Output size | 128 (`CANONICAL_SIZE`) | 128 (`DEFAULT_SIZE`) |

The shared idea is the one that keeps the comparison fair: both paths produce an aspect-preserving 128x128 binary mask. If one changes, change the other.

## The manifest

`captures/manifest.csv` has 4,800 rows plus a header and uses `\r\n` line endings. Columns:

| Column | Value here |
| --- | --- |
| `participant` | `public` for every row |
| `session` | the near-duplicate group id (for example `g000000`), not a recording session |
| `distance_m` | `0.0` |
| `pose` | one of the four class names |
| `frame_index` | position in the sorted kept list for that class |
| `path` | mask path as given to `--out` |
| `captured_at` | time of the ingestion run, identical on every row |
| `frame_width`, `frame_height`, `canonical_size` | all 128 (the mask size, not the 512 source size) |

`session` holds the group id so that `dataset.split_groups` can hold out whole groups without knowing where they came from. `dataset.read_manifest` requires `path`, `participant`, `pose` and `frame_index`, and raises `ValueError` on an unknown pose.
