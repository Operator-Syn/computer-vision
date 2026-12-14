<!-- Generated from notebooks/01-method.ipynb. Edit the notebook, not this file. -->

# Reading the figures

I drew six figures from the saved records (`scripts/make_figures.py`). This page shows each one and says what to
read off it, what it does not show, and which numbers in the report it matches. Every number below is in
[`docs/course/02-progress.md`](../course/02-progress.md) or in a saved `run.json`; I did not take any from the
pictures alone.

Two words recur. A **fold** is one of the five group-disjoint splits I scored on, so no person or take appears in
both training and scoring. A **pooled** figure adds the predictions of all five folds into one table.

## 1. Training curve

![Training and validation accuracy per epoch of the final single-split model](../images/training-curve.png)

This is the final model, trained once on the single group split. The x axis is the epoch, 25 in all: epochs 1 to 5
are stage 1, where only the new classifier head learns and the backbone is frozen, and epochs 6 to 25 are stage 2,
where the last eight blocks of the backbone are open as well. The dashed vertical line is the moment the backbone
is unfrozen. The blue line is accuracy on the training frames and the orange line is accuracy on the validation
half.

What to read:

- **Stage 1 is slow and then stalls.** Validation accuracy goes from 0.690 at epoch 1 to 0.719 at epoch 5. A frozen
  backbone can only re-weight features it already has, and they are not tuned to silhouettes.
- **The jump at the line.** The first epoch after unfreezing takes validation from 0.719 to 0.798, and it reaches
  0.901 by epoch 10. This is the step where the network starts to change its own features.
- **It levels off.** From about epoch 14 validation accuracy sits between 0.915 and 0.927. It ends at 0.927 at epoch
  25 (training 0.978).
- **The gap between the lines** is about 5 points at the end. The model fits the training frames better than the
  frames it has not seen, which is normal; it is not a collapse.

What it does not show: validation accuracy here is not the test result. The test accuracy of this model is 0.9329
on 447 frames, and it is a separate number. The trainer also warned that validation loss was lowest at the last
epoch, so 20 stage-2 epochs may not have converged. I did not test longer runs.

## 2. Recipe ranking

![The 24 recipes ranked by mean accuracy, with the starting recipe marked](../images/recipe-ranking.png)

I tried 24 training recipes: 10 or 20 stage-2 epochs, 4 or 8 open blocks, three optimiser settings, and a full or
half dose of augmentation (how hard the training frames are rotated, zoomed and shifted). Each row is one recipe and each dot is its mean accuracy over the five folds. The best
is at the top. The red dot at the bottom is the recipe I started from (10 epochs,
4 blocks, Adam at 7e-5, full dose).

What to read:

- **The spread is small.** The top dot is 0.9350 and the bottom is 0.9147, a span of 2.03 points. The axis does not
  start at zero; its label says it starts at 0.913. Without that stretch the dots would sit almost on top of each
  other.
- **Epochs and depth explain the order.** The top rows are almost all 20-epoch, 8-block recipes. 20 epochs beat 10
  in all 12 matched pairs, and 8 blocks beat 4 in 11 of 12.
- **The recipe I started from is last.** That is why I changed it.
- **The top of the list is not an order.** The top eight lie within 0.50 points of each other, so which of them is
  first is not something I would defend.

What it does not show: I ranked the recipes on the same folds I quote, so the best dot is the best of 24 noisy
draws and its height is biased upward. This is why I repeated the leaders on two fresh seeds. The leader scored
0.9364 there against 0.9350 here.

## 3. Pooled confusion matrix of the network

![Pooled confusion matrix of the final network recipe](../images/confusion-network.png)

A confusion matrix says which poses get mixed up, and not only how often the model is wrong. Each row is the true
pose and each column is the pose the model said. The number in a cell is a count of frames. The colour is the
share of that row, so a dark cell is a large fraction of a pose's frames, and the colour bar goes from 0 to 1.
The title says what is pooled: 4,127 frames, each predicted at two seeds, 8,254 predictions.

What to read:

- **The diagonal is the correct frames.** 1,726 of 1,832 standing, 1,967 of 2,120 sitting, 1,802 of 1,938 bending
  and 2,235 of 2,364 lying. That is 93.7 per cent of the pooled predictions (the 0.9364 in the report is the mean
  over folds, so the two differ in the last digit).
- **Lying is the easiest** (94.5 per cent of its frames), and the model rarely calls anything else lying: 96.7 per
  cent of the frames it labels lying really are.
- **The largest mix-ups are standing and sitting.** 68 sitting frames were called standing and 65 standing frames
  were called sitting, and the other cells off the diagonal are smaller.
- **Nothing is badly broken.** No off-diagonal cell is above 68, and no pose falls below 92 per cent.

## 4. Pooled confusion matrix of raw pixel IoU

![Pooled confusion matrix of raw pixel IoU](../images/confusion-raw-iou.png)

This is the same matrix for the strongest hand-made descriptor: a one-nearest-neighbour rule that gives a frame the
pose of the training silhouette it overlaps most. It is scored once on the same 4,127 frames, so the counts are
about half of the network's and cannot be compared cell by cell; compare the shares.

What to read:

- **The diagonal is still the dominant colour**, 88.8 per cent of frames in all, 4.8 points below the network.
- **Sitting suffers most.** 110 of 1,060 sitting frames (10.4 per cent) became standing. Recall for sitting is
  84.3 per cent, against 92.8 per cent for the network.
- **Lying is still the best pose** at 93.0 per cent.

The reading is that the simple overlap rule already separates the four poses on this dataset, and the network's lead
is a few points and not a different league.

## 5. Pooled confusion matrix of the turning-angle signature

![Pooled confusion matrix of the turning-angle signature with DTW](../images/confusion-turning-dtw.png)

The same matrix for a descriptor that compares the outline's turning angle along the contour, aligned with dynamic
time warping, instead of comparing pixels. Its accuracy is 0.7119.

What to read:

- **The diagonal fades.** The colour on it is lighter than in the two figures above, which is the visual form of
  its lower accuracy.
- **Everything leaks into standing.** 243 sitting frames, 132 bending frames and 142 lying frames were called
  standing. Of the frames labelled standing, only 58.5 per cent really are standing.
- **Sitting is worst.** 64.2 per cent of sitting frames are right, and 22.9 per cent are called standing.

A contour-only description throws away the filled area, so it has little to separate a sitting body from a standing
one. I suspect that is the reason, but I did not test it.

## 6. Adaptation curves

![Accuracy against the number of adaptation frames for two network recipes and four descriptors](../images/adaptation-curves.png)

This asks how many labelled frames from new groups a trained model needs before it improves. The x axis is N, the
number of adaptation frames given to the model, from 0 (the unchanged model) up to 527 (the whole adaptation pool).
The y axis is accuracy on the 447 test frames. A line is the mean over ten draws of N frames, and the pale band is
one standard deviation over those draws. At 527 every draw is the whole pool, so there is one run and no band.

**Left panel, all methods.** The lines are nearly flat, and each method keeps its place:

- the network at about 0.93 (recipe A, a gentle rate of 1e-5 with one open block, in blue; recipe B in orange),
- raw IoU at about 0.875,
- aligned IoU at about 0.855,
- turning-angle DTW at about 0.71,
- Hu moments at about 0.53.

The descriptors barely respond to the extra frames. From N=0 to N=527, raw IoU moves by 0.67 points, aligned IoU by
0.00, Hu moments by 0.22 and turning-angle DTW by 1.79. On this single split aligned IoU sits below raw IoU, while the
two are level on five folds; I take the shape of the curves from this split and the comparison between methods from
the five folds.

**Right panel, the two networks only.** It is the same two lines on a zoomed y axis so the difference shows.

- **Recipe A (blue) barely moves.** It stays within 0.11 points of the unchanged model up to N=80 and ends at 0.9374.
  The best point is 0.9398 at N=320.
- **Recipe B (orange) drops first.** With the usual higher rate and eight open blocks, 5 frames take the model from
  0.9329 to 0.8519, and the band under that point is wide (a standard deviation of 0.065), because which five frames
  you draw matters a lot. It recovers as N grows and peaks at 0.9210, and never gets back to the unchanged model.

What it shows is that adapting the usual way with a few frames can make a good model worse, and that adapting
gently does no harm. What it does not show is that gentle adaptation helps. The +0.69 points at N=320 is far inside
the roughly 6.6 points two runs must differ by on a test half of 447 frames, so I report a direction and not a size.
The shape of these curves comes from one base model, one seed and one split.
