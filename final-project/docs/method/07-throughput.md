<!-- Generated from notebooks/01-method.ipynb. Edit the notebook, not this file. -->

# Throughput: where an epoch's time goes, and what did not help

The question was whether the CPU limits training speed and whether more CPU parallelism or
batching would help. The answer, measured: the CPU was the limit, parallelising the
augmentation would not have helped, and the cost was redundant per-sample work that
batching and a smaller transfer removed. Nothing here changes a result; the pipelines are
bit-identical. The history of how this was worked out, including two wrong explanations on
the way, is in [`06-experiment-log.md`](06-experiment-log.md), section F.

## How to reproduce every number below

```bash
PYTHONPATH=src .venv/bin/python     scripts/profile_input_pipeline.py scaling
PYTHONPATH=src .venv-gpu/bin/python scripts/profile_input_pipeline.py components
```

Use an idle machine. All times are the best of four repetitions, for the 3,059 training
frames of the single group split, in batches of 32, one RTX 4050 laptop GPU, 16 CPU cores.
The GPU-only figure is measured on resident random data, so it contains no input work.

## What an epoch is made of

The same epoch under three input pipelines, measured twice in one session. Each cell is
"run 1 / run 2". Times are seconds per epoch.

| Pipeline | `__getitem__` for all samples | Whole loader pass | Copy to GPU and convert | Epoch, no prefetch | Epoch, prefetch 2 |
| --- | --- | --- | --- | --- | --- |
| original | 2.56 / 2.37 | 2.76 / 2.78 | 0.35 / 0.32 | 3.07 / 3.66 | 3.11 / 3.15 |
| cached | 0.52 / 0.51 | 0.80 / 0.74 | 0.18 / 0.19 | 1.76 / 1.64 | 1.45 / 1.41 |
| packed | 0.28 / 0.27 | 0.36 / 0.36 | 0.10 / 0.10 | 1.37 / 1.33 | 1.22 / 1.17 |

GPU work alone: 0.83 s (run 1) and 0.86 s (run 2).

- **original** is the first pipeline: every sample is read from disk, resized, turned into a
  three-channel float32 tensor and normalised on the CPU.
- **cached** keeps decoded masks in memory and does the channel repeat and normalisation on
  the GPU, but still builds a float32 image per sample.
- **packed** is the current pipeline: masks travel as uint8 and become float32 on the GPU.

Reading it: the loader fell from 2.8 s to 0.36 s per epoch (about 7.7 times) and a prefetched
epoch from about 3.1 s to about 1.2 s (2.5 to 2.7 times). A prefetched epoch is now 1.4 to
1.5 times the GPU-only time, where the original was about 3.7 times it. The loader, at 0.36
s, is shorter than the GPU's work plus the copy (about 0.95 s), so the CPU is no longer the
bottleneck. The remaining gap is the loader's own work failing to overlap with training, and it
is now measured: the same epoch with its batches precomputed, so no decoding and no
augmentation, takes 0.90 s against 1.38 s for the real pipeline. A thread carrying no work at
all costs about 0.01 s, so the thread is not the expense; the producer's work is, and almost
none of it is hidden behind the GPU. Worker processes, which would escape the shared
interpreter, did not improve it (1.16 to 1.28 s with one to three persistent workers), and
neither did changing the OpenCV or PyTorch thread counts (1.24 to 1.30 s at every setting).

**The absolute seconds move between sessions; the ratios hold.** An earlier session measured
the GPU alone at 0.64 s and a packed prefetched epoch at 0.90 s against 3.01 s for the
original (3.3 times). The committed script, run later, gives 0.83 to 0.86 s and 1.17 to 1.22
s. The GPU is a laptop part whose clocks depend on its power state (it idled at 210 MHz of a
3,105 MHz maximum before one of these runs), so its own work took about 30% longer. Relative
to the GPU-only floor measured in the same run, the packed pipeline sits 1.4 to 1.5 times
above it in both sessions. Quote the pipeline's epoch beside that session's GPU-only time,
not as a bare number.

## What each change was, and why it is exact

1. **Cache decoded masks.** A bounded in-memory cache (`MaskCache`, 512 MiB, per process)
   holds the decoded, resized, un-augmented mask. Augmented output is never cached, because
   that would turn a fresh augmentation each epoch into a fixed one. The loader went from
   about 2.8 s to about 0.77 s.
2. **Normalise on the GPU.** The repeat to three channels and the mean and standard
   deviation arithmetic move to the device, keeping the operation order, so the result is
   bit-identical.
3. **Ship uint8 and skip a redundant round trip.** The old code converted each mask to
   float32 and back to uint8 before every augmentation, then to float32 again, none of it
   depending on the random draw. The round trip is the identity for all 256 grey levels
   (an exhaustive test pins that premise), so it is skipped. Items travel as uint8, a
   quarter of the bytes through collation and the copy, and become float32 on the device by a
   256-entry table built with numpy's own division. The table, not `x.float() / 255.0`,
   because PyTorch can divide by a CPU scalar on the GPU by multiplying with the reciprocal,
   which can differ in the last bit. The loader went from about 0.77 s to about 0.36 s.
4. **Prefetch one batch ahead on a background thread.** One thread, one generator, the same
   order, so the random stream is untouched. On its own it took a warm epoch from 1.32 s to
   1.08 s in the earlier session.

Evidence of exactness: tensors for the same seed are `torch.equal` to the old per-sample code
over a full epoch with and without augmentation; the trainer's history, test metrics and
checkpoint selection hash identically to the previous `train.py`; the table conversion is
checked on CUDA over 256 augmented samples; and a real GPU fold reproduced the stored result of
the original sweep exactly (15 epochs, accuracy 0.9343). Tests:
`tests/training/test_pipeline_equivalence.py` and `tests/training/test_prefetch.py`.

## Parallelising the augmentation did not help

The augmentation (rotation, zoom, shift, flip, optional dilation or erosion) is a small
`cv2.warpAffine` on a 224 by 224 mask. Measured alone it costs about 0.2 s per epoch, 0.06
to 0.07 ms per sample, which is a quarter or less of the original `__getitem__`. Its scaling
over more workers, speed-up against one thread (below 1.00 is slower):

| Workers | Thread pool | Process pool |
| --- | --- | --- |
| 2 | 1.40 times | 0.62 times |
| 4 | 1.19 times | 0.59 times |
| 8 | 1.15 times | 0.81 times |

An earlier run of the same measurement gave 1.08 to 1.32 times for threads and 0.68 to 0.94
for processes. Across runs threads reach at best about 1.4 times, and processes were slower
than a single thread every time, because each worker has to pickle every augmented mask back
to the parent and the work per sample is too small to pay for that. So worker processes
(`num_workers > 0`) and GPU augmentation were not built. Worker processes could be made exact
by drawing the random parameters in the parent in order and applying them in the workers,
since every draw in `augment.py` depends only on earlier draws and never on the image, but
the measurement says there is nothing to gain. GPU augmentation cannot be exact, because
`cv2.warpAffine` and `grid_sample` use different pixel conventions.

## What "batching" meant here

- **Batch size was not varied.** Changing it changes the optimiser's steps, so it would
  change the results; it is a training choice, not a speed knob here.
- **Collation and sampling are not free, and they scale with bytes.** The loader pass minus
  the time of calling `__getitem__` for every sample is the cost of shuffling and stacking
  32 masks into a batch. It measured 0.20 and 0.41 s per epoch for the original float32
  batches, 0.29 and 0.23 s for the cached float32 batches, and 0.08 and 0.09 s for uint8
  batches. Stacking a quarter of the bytes is the main reason the uint8 batches are cheaper
  to assemble.
- **What helped was batching the conversion**: doing the float conversion and the channel
  repeat once per batch on the GPU, and moving a quarter of the bytes to get there, instead
  of per sample on the CPU.

## What is left, and what was not tried

The `levers` mode of the profiling script takes one epoch apart with the batches precomputed,
so each remaining step is priced on its own (seconds per epoch, 3,059 frames, one run):

| Step | Time | What it adds |
| --- | --- | --- |
| GPU work on one fixed random batch | 0.80 | the floor |
| uint8 table conversion, data already on the device | 0.85 | 0.05 |
| plus a pageable host-to-device copy | 0.95 | 0.11 |
| pinned memory, non-blocking copy | 0.95 | no gain |

Read beside the real pipeline's 1.38 s, that leaves about 0.43 s of the loader's work running in
series with training.

- **Pinned memory was measured twice and the two runs disagree.** In the first it made the epoch
  slower (1.25 s against 1.18 s); in the second it made it faster (1.27 against 1.38). The sign
  is not stable, so it is not a lever worth adopting here, and neither figure is quoted as a
  gain.
- **The GPU's own work, 0.80 to 0.86 s per epoch, is the floor** for this model and batch size.
- **The loader's un-overlapped work is the only remaining gap**, about 0.43 s. Hiding it needs
  the augmentation to stop competing with the training loop, which threads and worker processes
  both failed to do. Left alone deliberately: at the current speed a 15-epoch fold trains in
  about 20 s, so a five-fold, eight-recipe sweep is minutes of compute. Further speed-ups are not
  where the project's remaining work is: the four hand-crafted descriptors still have no
  numbers.

## Limits of these measurements

- One machine, one GPU, one batch size, one image size (224 by 224 from 128 by 128 masks).
- Best of four repetitions, so they describe an undisturbed run, not an average.
- The GPU's clock state was not controlled and moved the absolute figures by about 30%
  between sessions.
- The process-pool figure uses `fork`; a different start method would add start-up cost.
