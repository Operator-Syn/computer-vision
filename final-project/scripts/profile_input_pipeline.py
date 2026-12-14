#!/usr/bin/env python3
"""Measure where an epoch of training time goes, and whether more CPU parallelism would help.

Four measurements, all on the real training frames of `captures/manifest.csv`:

  scaling      CPU only. How the augmentation warp scales over threads and over processes.
  components   Needs CUDA. The same epoch under three input pipelines, split into loader time,
               host-to-device copy plus conversion, GPU work, and the real overlapped epoch.
  levers       Needs CUDA. What is left above the GPU floor and which knobs move it: the main
               thread's own chain, pinned memory, producer threads, worker processes, OpenCV
               and torch thread counts.
  concurrency  Needs CUDA. Whether two training runs at once beat one after the other.

Run it on an idle machine (a loaded desktop inflates every number, which is how an early
estimate here came out four times too high), from the repository root:

    PYTHONPATH=src .venv/bin/python     scripts/profile_input_pipeline.py scaling
    PYTHONPATH=src .venv-gpu/bin/python scripts/profile_input_pipeline.py components
    PYTHONPATH=src .venv-gpu/bin/python scripts/profile_input_pipeline.py levers
    PYTHONPATH=src .venv-gpu/bin/python scripts/profile_input_pipeline.py concurrency

Every figure is the best of several repetitions, because the minimum is the least disturbed
by other work. The GPU-only floor is measured on resident random data, so it contains no
input work at all.

The three pipelines compared in `components`:

  original   per-sample float32 tensors, three channels, normalised on the CPU, no cache
  cached     decoded masks cached, normalised on the device, still float32 per sample
  packed     the same cache, uint8 per sample, converted on the device by a table

All three give bit-identical batches; `tests/training/test_pipeline_equivalence.py` proves it.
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
    from totbb.data.dataset import read_manifest, split_groups

    return split_groups(read_manifest(MANIFEST)).train


_MASKS: list[np.ndarray] = []
_BATCHES: list[list[int]] = []


def _work(batch_index: int):
    """Augment one batch with its own generator. Module level so a process pool can pickle it."""
    from totbb.training.augment import augment_mask

    rng = np.random.default_rng(batch_index)
    return [augment_mask(_MASKS[i], rng) for i in _BATCHES[batch_index]]


def scaling() -> None:
    """Time the augmentation warp sequentially, over threads and over processes."""
    import multiprocessing as mp
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    from totbb.training.train import INPUT_SIZE

    records = train_records()
    masks = []
    for r in records:
        mask = cv2.imread(str(r.path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"cannot read mask {r.path}")
        masks.append(cv2.resize(mask, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_NEAREST))
    batches = [list(range(i, min(i + BATCH, len(masks)))) for i in range(0, len(masks), BATCH)]
    _MASKS[:] = masks  # forked workers inherit these; nothing large is sent through the pool
    _BATCHES[:] = batches
    work = _work

    sequential = best_of(lambda: [work(b) for b in range(len(batches))])
    print(f"{len(masks)} masks in {len(batches)} batches of {BATCH}; {cv2.getNumberOfCPUs()} cores")
    print(
        f"\naugmentation warp, one thread: {sequential:.3f} s per epoch "
        f"({1000 * sequential / len(masks):.3f} ms per sample)\n"
    )
    print(f"{'workers':>8s} {'threads s':>10s} {'x':>6s} {'processes s':>12s} {'x':>6s}")
    context = mp.get_context("fork")
    for workers in (2, 4, 8):
        with ThreadPoolExecutor(workers) as pool:
            threads = best_of(lambda: list(pool.map(work, range(len(batches)))))
        with context.Pool(workers) as pool:
            processes = best_of(lambda: pool.map(work, range(len(batches))))
        print(
            f"{workers:8d} {threads:10.3f} {sequential / threads:6.2f} {processes:12.3f} {sequential / processes:6.2f}"
        )
    print("\n'x' is speed-up over one thread; below 1.00 means slower. The process pool includes the cost of")
    print("pickling every augmented mask back to the parent, which the real loader would also pay.")


def components() -> None:
    """Split an epoch of each input pipeline into its parts and time the real epoch."""
    import torch
    from torch.utils.data import DataLoader

    from totbb.training.train import MaskCache, MaskDataset, build_model, normalise_batch, prefetch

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
    print(
        f"{'pipeline':10s} {'getitem s':>10s} {'loader s':>9s} {'copy+convert s':>15s} "
        f"{'epoch, no prefetch':>19s} {'epoch, prefetch 2':>18s}"
    )
    for name in variants:
        dataset = variants[name]()
        getitem = best_of(lambda dataset=dataset: [dataset[i] for i in range(len(dataset))])
        loader = best_of(lambda name=name: list(DataLoader(variants[name](), batch_size=BATCH, shuffle=True)))
        batches = list(DataLoader(variants[name](), batch_size=BATCH, shuffle=True))

        def copy_and_convert(batches=batches, name=name):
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


def levers() -> None:
    """Find which knobs move the time left above the GPU floor, and which do not."""
    import cv2
    import torch
    from torch.utils.data import DataLoader

    from totbb.training.train import MaskCache, MaskDataset, build_model, normalise_batch, prefetch

    if not torch.cuda.is_available():
        sys.exit("levers needs CUDA; run it with the GPU environment (.venv-gpu)")
    device = "cuda"
    records = train_records()
    steps = (len(records) + BATCH - 1) // BATCH
    cache = MaskCache()

    def dataset():
        return MaskDataset(records, augment=True, seed=0, raw=True, packed=True, cache=cache)

    batches = list(DataLoader(dataset(), batch_size=BATCH, shuffle=True))
    pinned = [(x.pin_memory(), y.pin_memory()) for x, y in batches]
    resident = [(x.to(device), y.to(device)) for x, y in batches]

    def make():
        model = build_model(2).to(device).train()
        return model, torch.optim.Adam([p for p in model.parameters() if p.requires_grad], 1e-4)

    def step(model, optimiser, inputs, labels):
        optimiser.zero_grad()
        torch.nn.functional.cross_entropy(model(inputs), labels).backward()
        optimiser.step()

    def synced(fn: Callable[[], object]) -> Callable[[], float]:
        def timed() -> float:
            torch.cuda.synchronize()
            start = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            return time.perf_counter() - start

        return timed

    def best(timed: Callable[[], float], reps: int = 5) -> float:
        timed()
        return min(timed() for _ in range(reps))

    model, optimiser = make()
    for _ in range(6):  # a laptop GPU idles at low clocks; busy it before timing
        for inputs, labels in resident[:25]:
            step(model, optimiser, normalise_batch(inputs, device), labels)

    fixed_x = torch.randn(BATCH, 3, 224, 224, device=device)
    fixed_y = torch.randint(0, 4, (BATCH,), device=device)

    def chain(source, nonblocking: bool = False, copy: bool = True):
        for inputs, labels in source:
            if copy:
                inputs, labels = (
                    inputs.to(device, non_blocking=nonblocking),
                    labels.to(device, non_blocking=nonblocking),
                )
            step(model, optimiser, normalise_batch(inputs, device), labels)

    def epoch(source_factory, nonblocking: bool = False):
        model_, optimiser_ = make()
        for inputs, labels in source_factory():
            inputs, labels = inputs.to(device, non_blocking=nonblocking), labels.to(device, non_blocking=nonblocking)
            step(model_, optimiser_, normalise_batch(inputs, device), labels)

    print(f"{len(records)} training frames, {steps} batches of {BATCH}\n")
    print("The main thread's own chain, batches precomputed (no loader at all):")
    floor = best(synced(lambda: [step(model, optimiser, fixed_x, fixed_y) for _ in range(steps)]))
    converted = best(synced(lambda: chain(resident, copy=False)))
    pageable = best(synced(lambda: chain(batches)))
    nonblocking = best(synced(lambda: chain(pinned, nonblocking=True)))
    for label, value in (
        ("GPU step on one fixed random float batch", floor),
        ("+ uint8 table conversion (data already on the GPU)", converted),
        ("+ pageable host-to-device copy", pageable),
        ("pinned memory with a non-blocking copy", nonblocking),
    ):
        print(f"  {label:55s} {value:.3f} s")

    print("\nThe real loader, one training epoch each:")
    rows = {
        "thread prefetch 2, pageable copy (current)": lambda: epoch(
            lambda: prefetch(DataLoader(dataset(), batch_size=BATCH, shuffle=True), 2)
        ),
        "thread prefetch 2, pin_memory and non-blocking": lambda: epoch(
            lambda: prefetch(DataLoader(dataset(), batch_size=BATCH, shuffle=True, pin_memory=True), 2),
            nonblocking=True,
        ),
        "precomputed batches through the thread": lambda: epoch(lambda: prefetch(iter(batches), 2)),
        "precomputed batches, no thread": lambda: epoch(lambda: iter(batches)),
    }
    for label, fn in rows.items():
        print(f"  {label:55s} {best(synced(fn)):.3f} s")

    print("\nThread settings with the thread prefetch pipeline:")
    default_cv2, default_torch = cv2.getNumThreads(), torch.get_num_threads()
    for count in (default_cv2, 4, 2, 1):
        cv2.setNumThreads(count)
        print(
            f"  OpenCV threads {count:2d}                                          "
            f"{best(synced(rows['thread prefetch 2, pageable copy (current)'])):.3f} s"
        )
    cv2.setNumThreads(default_cv2)
    for count in (4, 2):
        torch.set_num_threads(count)
        print(
            f"  torch threads {count:2d}                                           "
            f"{best(synced(rows['thread prefetch 2, pageable copy (current)'])):.3f} s"
        )
    torch.set_num_threads(default_torch)

    print("\nDataLoader worker processes, persistent, steady state (each worker holds its own random generator, so")
    print("these runs time the pipeline and are not exact):")
    for workers in (1, 2, 3):
        loader = DataLoader(
            dataset(), batch_size=BATCH, shuffle=True, num_workers=workers, prefetch_factor=4, persistent_workers=True
        )
        model_, optimiser_ = make()

        def one_epoch(loader=loader, model_=model_, optimiser_=optimiser_):
            for inputs, labels in loader:
                step(model_, optimiser_, normalise_batch(inputs.to(device), device), labels.to(device))

        timed = synced(one_epoch)
        timed()
        timed()  # the first epochs pay for starting the workers
        print(
            f"  persistent workers {workers}                                      "
            f"{min(timed() for _ in range(6)):.3f} s"
        )
        del loader, one_epoch, timed  # the defaults of one_epoch hold the loader: free it here as `del loader` did


def _fold(out_dir: str) -> None:
    """Train fold 0 once and print the wall time. Internal: used by `concurrency`."""
    from pathlib import Path

    from totbb.training.crossval import group_folds, purge_fold
    from totbb.data.dataset import read_manifest
    from totbb.training.train import MaskCache, fine_tune

    scored = purge_fold(0.85, "heldout")(group_folds(read_manifest(MANIFEST), k=5)[0])
    start = time.perf_counter()
    record = fine_tune(
        scored.train,
        scored.validation,
        scored.test,
        Path(out_dir),
        seed=0,
        device="cuda",
        mask_cache=MaskCache(),
        prefetch=2,
    )
    print(f"WALL {time.perf_counter() - start:.1f} accuracy {record['test']['accuracy']}")


def concurrency() -> None:
    """Compare one training run with two at once, as separate processes."""
    import os
    import shutil
    import subprocess
    import tempfile

    scratch = tempfile.mkdtemp(prefix="totbb-concurrency-")

    def launch(n: int):
        return subprocess.Popen(
            [sys.executable, "-u", __file__, "_fold", os.path.join(scratch, f"run{n}")],
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def wall(count: int):
        start = time.perf_counter()
        outputs = [p.communicate()[0] for p in [launch(n) for n in range(count)]]
        return time.perf_counter() - start, [
            [line for line in o.splitlines() if line.startswith("WALL")][-1] for o in outputs
        ]

    try:
        one, one_lines = wall(1)
        two, two_lines = wall(2)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    accuracies = {line.split("accuracy")[-1].strip() for line in one_lines + two_lines}
    verdict = "sooner than" if two < 2 * one * 0.95 else "no sooner than"
    print(f"two runs at once finished {verdict} the same two runs one after the other")
    print("the accuracies were " + ("identical" if len(accuracies) == 1 else f"NOT identical: {sorted(accuracies)}"))
    print("(no ratio is quoted: the gain depends on how much of a run is fixed overhead)")


def main(argv: list[str]) -> int:
    """Run the chosen measurement."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("scaling", "components", "levers", "concurrency", "_fold"))
    parser.add_argument("out_dir", nargs="?", help="internal, for _fold")
    args = parser.parse_args(argv)
    if args.what == "_fold":
        _fold(args.out_dir)
    else:
        {"scaling": scaling, "components": components, "levers": levers, "concurrency": concurrency}[args.what]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
