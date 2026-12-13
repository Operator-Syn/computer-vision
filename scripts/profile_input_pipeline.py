#!/usr/bin/env python3
"""Measure where an epoch of training time goes, and whether more CPU parallelism would help.

Two measurements, both on the real training frames of `captures/manifest.csv`:

  scaling     CPU only. How the augmentation warp scales over threads and over processes.
  components  Needs CUDA. The same epoch under three input pipelines, split into loader time,
              host-to-device copy plus conversion, GPU work, and the real overlapped epoch.

Run it on an idle machine (a loaded desktop inflates every number, which is how an early
estimate here came out four times too high), from the repository root:

    PYTHONPATH=src .venv/bin/python     scripts/profile_input_pipeline.py scaling
    PYTHONPATH=src .venv-gpu/bin/python scripts/profile_input_pipeline.py components

Every figure is the best of several repetitions, because the minimum is the least disturbed
by other work. The GPU-only floor is measured on resident random data, so it contains no
input work at all.

The three pipelines compared in `components`:

  original   per-sample float32 tensors, three channels, normalised on the CPU, no cache
  cached     decoded masks cached, normalised on the device, still float32 per sample
  packed     the same cache, uint8 per sample, converted on the device by a table

All three give bit-identical batches; `tests/test_pipeline_equivalence.py` proves it.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable

import numpy as np

MANIFEST = "captures/manifest.csv"
BATCH = 32


def best_of(fn: Callable[[], object], reps: int = 4) -> float:
    """Return the fastest wall-clock time of `fn` over `reps` runs, in seconds."""
    fastest = float("inf")
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        fastest = min(fastest, time.perf_counter() - start)
    return fastest


def train_records():
    """Return the training records of the single group split."""
    from totbb.dataset import read_manifest, split_groups

    return split_groups(read_manifest(MANIFEST)).train


_MASKS: list[np.ndarray] = []
_BATCHES: list[list[int]] = []


def _work(batch_index: int):
    """Augment one batch with its own generator. Module level so a process pool can pickle it."""
    from totbb.augment import augment_mask

    rng = np.random.default_rng(batch_index)
    return [augment_mask(_MASKS[i], rng) for i in _BATCHES[batch_index]]


def scaling() -> None:
    """Time the augmentation warp sequentially, over threads and over processes."""
    import multiprocessing as mp
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    from totbb.train import INPUT_SIZE

    records = train_records()
    masks = [
        cv2.resize(cv2.imread(str(r.path), cv2.IMREAD_GRAYSCALE), (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_NEAREST)
        for r in records
    ]
    batches = [list(range(i, min(i + BATCH, len(masks)))) for i in range(0, len(masks), BATCH)]
    _MASKS[:] = masks  # forked workers inherit these; nothing large is sent through the pool
    _BATCHES[:] = batches
    work = _work

    sequential = best_of(lambda: [work(b) for b in range(len(batches))])
    print(f"{len(masks)} masks in {len(batches)} batches of {BATCH}; {cv2.getNumberOfCPUs()} cores")
    print(f"\naugmentation warp, one thread: {sequential:.3f} s per epoch ({1000 * sequential / len(masks):.3f} ms per sample)\n")
    print(f"{'workers':>8s} {'threads s':>10s} {'x':>6s} {'processes s':>12s} {'x':>6s}")
    context = mp.get_context("fork")
    for workers in (2, 4, 8):
        with ThreadPoolExecutor(workers) as pool:
            threads = best_of(lambda: list(pool.map(work, range(len(batches)))))
        with context.Pool(workers) as pool:
            processes = best_of(lambda: pool.map(work, range(len(batches))))
        print(f"{workers:8d} {threads:10.3f} {sequential / threads:6.2f} {processes:12.3f} {sequential / processes:6.2f}")
    print("\n'x' is speed-up over one thread; below 1.00 means slower. The process pool includes the cost of")
    print("pickling every augmented mask back to the parent, which the real loader would also pay.")


def components() -> None:
    """Split an epoch of each input pipeline into its parts and time the real epoch."""
    import torch
    from torch.utils.data import DataLoader

    from totbb.train import MaskCache, MaskDataset, build_model, normalise_batch, prefetch

    if not torch.cuda.is_available():
        sys.exit("components needs CUDA; run it with the GPU environment (.venv-gpu)")
    device = "cuda"
    records = train_records()
    steps = (len(records) + BATCH - 1) // BATCH
    cache = MaskCache()

    variants = {
        "original": lambda: MaskDataset(records, augment=True, seed=0),
        "cached": lambda: MaskDataset(records, augment=True, seed=0, raw=True, cache=cache),
        "packed": lambda: MaskDataset(records, augment=True, seed=0, raw=True, packed=True, cache=cache),
    }
    raw_inputs = {"original": False, "cached": True, "packed": True}
    list(DataLoader(variants["packed"](), batch_size=BATCH))  # warm the cache before timing anything

    def make_model():
        model = build_model(2).to(device).train()
        optimiser = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], 1e-4)
        return model, optimiser

    def step(model, optimiser, inputs, labels):
        optimiser.zero_grad()
        torch.nn.functional.cross_entropy(model(inputs), labels).backward()
        optimiser.step()

    def gpu_alone() -> float:
        model, optimiser = make_model()
        inputs = torch.randn(BATCH, 3, 224, 224, device=device)
        labels = torch.randint(0, 4, (BATCH,), device=device)
        for _ in range(3):
            step(model, optimiser, inputs, labels)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(steps):
            step(model, optimiser, inputs, labels)
        torch.cuda.synchronize()
        return time.perf_counter() - start

    def epoch(name: str, depth: int) -> float:
        model, optimiser = make_model()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for inputs, labels in prefetch(DataLoader(variants[name](), batch_size=BATCH, shuffle=True), depth):
            inputs = normalise_batch(inputs, device) if raw_inputs[name] else inputs.to(device)
            step(model, optimiser, inputs, labels.to(device))
        torch.cuda.synchronize()
        return time.perf_counter() - start

    for _ in range(6):  # a laptop GPU idles at low clocks; busy it for a few seconds before timing
        gpu_alone()
    floor = min(gpu_alone() for _ in range(4))
    print(f"{len(records)} training frames, {steps} batches of {BATCH}; {torch.cuda.get_device_name(0)}")
    print(f"\nGPU work alone on resident data: {floor:.3f} s per epoch\n")
    print(f"{'pipeline':10s} {'getitem s':>10s} {'loader s':>9s} {'copy+convert s':>15s} {'epoch, no prefetch':>19s} {'epoch, prefetch 2':>18s}")
    for name in variants:
        dataset = variants[name]()
        getitem = best_of(lambda: [dataset[i] for i in range(len(dataset))])
        loader = best_of(lambda: list(DataLoader(variants[name](), batch_size=BATCH, shuffle=True)))
        batches = list(DataLoader(variants[name](), batch_size=BATCH, shuffle=True))

        def copy_and_convert():
            for inputs, labels in batches:
                normalise_batch(inputs, device) if raw_inputs[name] else inputs.to(device)
                labels.to(device)
            torch.cuda.synchronize()

        copy_and_convert()
        transfer = best_of(copy_and_convert)
        epoch(name, 0)  # not timed: warms cudnn and the allocator for this variant
        plain = min(epoch(name, 0) for _ in range(4))
        threaded = min(epoch(name, 2) for _ in range(4))
        print(f"{name:10s} {getitem:10.3f} {loader:9.3f} {transfer:15.3f} {plain:19.2f} {threaded:18.2f}")
    print(f"\nfloor with the loader fully hidden: about max(loader, copy+convert+GPU), never below {floor:.2f} s")


def main(argv: list[str]) -> int:
    """Run the chosen measurement."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("scaling", "components"))
    args = parser.parse_args(argv)
    {"scaling": scaling, "components": components}[args.what]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
