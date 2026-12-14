<!-- Generated from notebooks/01-method.ipynb. Edit the notebook, not this file. -->

# Hand-made shape descriptors

In this step I score four classical shape descriptors on the same pose-recognition task as the fine-tuned network. Each descriptor is a distance between two binary masks, and each classifier is one-nearest-neighbour: a test frame takes the pose of the training frame with the smallest distance. Nothing is fitted and nothing is random, so a descriptor run needs one seed.

I want to see how far hand-made shape features get on 128x128 silhouettes, and where they fail, before I read the network's result.

## The masks the descriptors start from

Every descriptor reads the same stored masks as the network, so I can compare them on identical frames: `captures/public/<class>/NNNNN.png`, 128x128 pixels, foreground 255 and background 0. Ingestion already cropped each figure to its bounding box, padded the shorter side with zeros to a square, and resized to 128x128. The stored mask is therefore already centred and scaled once.

"Raw" in descriptor 1 below means no extra alignment on top of that stored mask. It does not mean the untouched photograph. My manifest records only the mask path, not the source image, so a variant that resizes the original photograph straight to 128x128 cannot be built from it alone; I would have to change ingestion to keep the source filename, and I did not.

A mask is read as grayscale and everything above 127 is foreground. A mask of another size is resized to 128x128 with nearest-neighbour sampling, which does not happen with this dataset.

## The classifier

For a test frame, I compute the distance to every training frame and take the smallest. The test frame receives that training frame's pose. Ties go to the first training frame in the order given, which the split fixes, so a run repeats exactly. The training frames are the only templates; validation frames are never templates.

Accuracy and macro-averaged F1 are computed from the 4x4 confusion matrix (true pose by predicted pose), whose entries sum to the number of scored frames.

## 1. Raw pixel IoU

The distance is one minus the intersection over union of the two stored masks:

$$\text{distance}(A, B) = 1 - \frac{|A \cap B|}{|A \cup B|}$$

There is no alignment, no centring and no scaling beyond what ingestion did. The descriptor is sensitive to where the figure sits and how large it is within the stored frame, which is exactly what the second descriptor removes. Two empty masks count as identical (distance 0); one empty mask against a non-empty one has distance 1.

Pairs are computed in blocks: a block of query rows is turned into single-precision floats, multiplied against a block of reference rows, and the intersection and union come from that product and the two pixel counts. Intersections are integers below 16,384, which single precision represents exactly.

## 2. Centroid-aligned, scale-normalised IoU

Each mask is normalised once, when it is prepared, not once per pair:

1. Find the centroid of the foreground pixels: the mean row and the mean column.
2. Move the centroid to the centre of the image.
3. Scale about the centroid so that the square root of the foreground area equals 40 pixels.

The scale factor is `40 / sqrt(area)`, and nearest-neighbour sampling keeps the result binary. I chose the constant 40 because it was the best of 32, 36, 40, 48 and 64 on the validation half. It is close to the smallest square root of area in the training masks (37.3 pixels): all but four of the 3,059 training masks shrink slightly, and those four grow by at most 7%, so a few pixels at the image edge may be lost. The normalised foreground area is 1,600 pixels, up to rounding at the edge.

The distance is then one minus the intersection over union of two normalised masks, as in descriptor 1. This removes translation and uniform scale. It does not remove rotation, reflection or a change in pose.

## 3. Hu-moment distance

The largest outer contour is taken with `cv2.findContours` in external mode and without polygon approximation, choosing the contour with the largest area. The seven Hu moments are computed from the contour's points, once per mask.

The distance is the one `cv2.matchShapes(a, b, cv2.CONTOURS_MATCH_I1, 0)` gives for those two contours. For each of the seven moments, when both magnitudes are above 0.00001, the term is

$$\left| \frac{1}{m_A} - \frac{1}{m_B} \right|, \qquad m = \operatorname{sign}(h) \log_{10}|h|$$

and the seven terms are summed. When exactly one of the two shapes has all seven moments zero, the distance is the largest float64 value, which is the rule OpenCV applies. A mask with no foreground has all moments zero.

Computing the moments once per mask means every pair costs one numpy expression per moment rather than one call into OpenCV. A test checks the vectorised distance against `cv2.matchShapes` on random contours to within 1e-9.

Hu moments are invariant to translation, rotation and scale. The descriptor therefore ignores where the figure is and how big it is, but it also throws away most of the shape: two different outlines can share moments, and the seventh moment is close to zero for many simple shapes and is excluded by the threshold.

## 4. Turning-angle signature with dynamic time warping

The largest outer contour is resampled at 32 points equally spaced along its length, one sample for every four pixels of the 128-pixel side. The sequence starts at the contour's topmost point, and at the leftmost of those when several share the top row. Starting from a geometric feature rather than the contour's stored first point makes the signature independent of where the contour tracing began.

At each sample the turning angle is the change in direction between the segment ending there and the segment before it, wrapped into $(-\pi, \pi]$. The signature is the sequence of 32 angles.

The distance between two signatures is the dynamic-time-warping cost with the absolute difference of angles as the cell cost, a Sakoe-Chiba band of radius 1 sample, and the total divided by the number of cells on the optimal warping path. The band is the narrowest one that still allows the path to shift by a single sample, which absorbs a small difference in where the contour was sampled. Dividing by the path length makes the cost per matched sample comparable between paths of different lengths.

The recurrence is evaluated a whole row at a time across all pairs at once. Within one row, the term that comes from the cell to the left is a prefix minimum, so the row is computed in a logarithmic number of vectorised passes rather than one pass per column. Pairs are processed in blocks so memory stays bounded. A test checks the vectorised result against a plain scalar implementation of the same recurrence on random angle sequences.

Turning angles are unchanged when the whole figure is rotated, because only differences of directions are used. Mirroring the figure reverses the sign of every angle and is not handled. The start-point rule fixes where the sequence begins but does not search for the best cyclic shift, so a shape whose topmost point moves to a different part of the outline is compared from a different place.

## Running it

All commands run from the repository root.

Cross-validation, which is the default mode:

```bash
python -m totbb.baselines.classical --manifest captures/manifest.csv --descriptor raw_iou
python -m totbb.baselines.classical --manifest captures/manifest.csv --descriptor all
```

A run with `--k 5 --purge 0.85` builds five group-disjoint folds with the same function I use for the network, removes near-twins from the held-out sets with the same purge, and writes `runs/descriptors/cv-<descriptor>/cv.json`. The folds and the purge are therefore identical to the network's, so a difference between a descriptor and the network is not a difference of partition. `--descriptor all` runs the four descriptors one after another.

Single split, which scores one descriptor once on the validation or test half of the group split used by the training command:

```bash
python -m totbb.baselines.classical --manifest captures/manifest.csv --descriptor hu --single-split --on validation
python -m totbb.baselines.classical --manifest captures/manifest.csv --descriptor turning_dtw --single-split --on test
```

The single-split mode prints accuracy, macro-averaged F1 and the confusion matrix, and writes nothing. The cross-validation mode prints a per-fold summary and the pooled result, and writes the JSON record.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--manifest` | `captures/manifest.csv` | manifest of the stored masks |
| `--descriptor` | required | `raw_iou`, `aligned_iou`, `hu`, `turning_dtw` or `all` |
| `--k` | 5 | folds in cross-validation |
| `--purge` | 0.85 | drop near-twins at or above this IoU (0 turns it off) |
| `--purge-drop` | `heldout` | remove twins from the held-out sets, or from training |
| `--out` | `runs/descriptors` | cross-validation root; each descriptor writes `cv-<descriptor>` beneath it |
| `--single-split` | off | score one split instead of cross-validating |
| `--on` | `validation` | which held-out half the single split scores |
| `--points` | 32 | turning-angle samples |
| `--band` | 1 | Sakoe-Chiba radius, in samples |
| `--scale` | 40 | square root of the normalised area, in pixels |

## Fixed parameters

Nothing here is fitted, and the only seed is 0 because no step draws a random number. I fixed the three numeric parameters by a stated rule:

| Parameter | Value | Rule |
| --- | --- | --- |
| turning-angle samples | 32 | one sample for every four pixels of the 128-pixel side; this also scored best on the validation half against 16, 24, 48 and 64 |
| DTW band | 1 sample | the narrowest band that allows a one-sample shift; wider bands scored lower on the validation half |
| scale constant | 40 pixels | chosen on the validation half against 32, 36, 48 and 64; near the smallest training square root of area (37.3 pixels), so almost every mask shrinks |

The cross-validation record stores the descriptor's name and every parameter with it, so I can trace a stored result to the settings that produced it.

## Known limits

- Descriptors 1 and 2 compare silhouette overlap pixel by pixel and are sensitive to the pose's exact outline.
- Descriptor 3 is invariant to rotation and scale, which can make different poses look alike.
- Descriptor 4 uses only the outer contour, so fore-aft detail and interior shape are lost.
- None of the descriptors is rotation-invariant through descriptor 1 or 2, and descriptor 4 is not mirror-invariant.
- I score the test frames once, at the end. I made every choice above from a stated rule or checked it on the validation half, and I did not score the test half while building them.

## Results

The five-fold scores, the paired comparison with the network and the adaptation curve are in
`docs/course/02-progress.md`, section 2, "Baseline and adaptation". They were produced once, after every
setting above was fixed.
