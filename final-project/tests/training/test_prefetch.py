"""The background prefetch must not change one batch, one draw or one number.

`prefetch` runs the source iterator in one daemon thread. These tests pin the
ordering, the RNG order, exception propagation, shutdown and the threading
contract, and then compare a full `fine_tune` run with prefetch on against prefetch
off and against the pre-change `train.py` at aba9047, run in a scratch copy.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from collections.abc import Generator
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="prefetch tests need the train dependency group")
cv2 = pytest.importorskip("cv2")

from torch.utils.data import DataLoader  # noqa: E402

import totbb.training.train as train  # noqa: E402
from totbb.data.dataset import POSES, Record, split  # noqa: E402
from totbb.training.train import MaskCache, MaskDataset, fine_tune, prefetch, synthetic_records  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
assert (REPO / "pyproject.toml").is_file(), f"project root not found at {REPO}"
BASELINE_COMMIT = "aba9047"


def _no_extra_threads_left(before: set) -> list:
    return [t for t in threading.enumerate() if t not in before and t.is_alive()]


def _join_all(threads, limit: float = 2.0) -> None:
    for thread in threads:
        thread.join(limit)


# (a) order and content -----------------------------------------------------


@pytest.mark.parametrize("depth", [0, 1, 2, 8])
@pytest.mark.parametrize("source", [[], [42], list(range(50)), [("a", 1), ("b", 2), ("c", 3)]])
def test_prefetch_yields_the_source_sequence_in_order(depth, source):
    assert list(prefetch(source, depth=depth)) == list(source)


def test_default_depth_is_two_and_matches_source():
    assert list(prefetch(range(30))) == list(range(30))


def test_negative_depth_is_refused():
    with pytest.raises(ValueError):
        prefetch([1, 2], depth=-1)


# (b) RNG order: the key test -----------------------------------------------


def _records(tmp_path, n=20):
    rng = np.random.default_rng(3)
    out = []
    for i in range(n):
        canvas = np.zeros((128, 128), dtype=np.uint8)
        x, y = rng.integers(10, 60, size=2)
        cv2.rectangle(canvas, (int(x), int(y)), (int(x) + 40, int(y) + 50), 255, -1)
        canvas = np.clip(canvas.astype(int) + rng.integers(-3, 4, size=canvas.shape) * (canvas > 0), 0, 255)
        path = tmp_path / f"m{i:03d}.png"
        cv2.imwrite(str(path), canvas.astype(np.uint8))
        out.append(Record(path=path, participant="p", session="s", pose=POSES[i % len(POSES)], frame_index=i))
    return out


def _epochs(iterate, loader, dataset, epochs=2):
    """Run `epochs` epochs from the same seeded state and return every batch in order."""
    torch.manual_seed(0)
    dataset.rng = np.random.default_rng(5)
    batches = []
    for _ in range(epochs):
        for inputs, labels in iterate(loader):
            batches.append((inputs.clone(), labels.clone()))
    return batches, torch.get_rng_state()


def test_augmented_shuffled_loader_is_bit_identical_with_prefetch_over_two_epochs(tmp_path):
    records = _records(tmp_path)
    dataset = MaskDataset(records, augment=True, seed=5, raw=True, cache=MaskCache())
    loader = DataLoader(dataset, batch_size=6, shuffle=True)

    plain, plain_rng = _epochs(lambda ld: ld, loader, dataset)
    threaded, threaded_rng = _epochs(lambda ld: prefetch(ld, depth=2), loader, dataset)

    assert len(plain) == len(threaded) == 2 * 4  # 20 frames, batch 6: four batches an epoch
    for (a_in, a_lab), (b_in, b_lab) in zip(plain, threaded, strict=True):
        assert torch.equal(a_in, b_in)
        assert torch.equal(a_lab, b_lab)
    # The global generator must end in the same state, so later draws also match.
    assert torch.equal(plain_rng, threaded_rng)


def test_dataloader_creation_draws_the_base_seed_in_the_calling_thread(tmp_path):
    records = _records(tmp_path, 8)
    dataset = MaskDataset(records, augment=True, seed=1, raw=True, cache=MaskCache())
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    torch.manual_seed(0)
    gen = prefetch(loader, depth=2)
    assert isinstance(gen, Generator)  # depth > 0 returns the generator, not the source
    before = torch.get_rng_state()
    next(gen)  # the source iterator is created here, on this thread
    gen.close()
    # Creating the iterator and the first permutation both draw from the global RNG.
    assert not torch.equal(before, torch.get_rng_state())


# (c) fine_tune end to end --------------------------------------------------


def _split_records(root):
    s = split(synthetic_records(per_class=12, root=root))
    return s.train, s.validation, s.test


def _canonical(record):
    record = json.loads(json.dumps(record))
    record.pop("pipeline", None)
    for epoch in record["history"]:
        epoch.pop("seconds", None)
    record["recipe"].pop("torch", None)
    record["recipe"].pop("optimizer", None)  # added after the baseline commit
    record["recipe"].pop("augment", None)  # added after the baseline commit
    record["recipe"].pop("deterministic", None)  # added after the baseline commit
    return json.dumps(record, sort_keys=True)


def _fine_tune_run(tmp_path, name, **kwargs):
    train_records, val, test = _split_records(tmp_path / name / "masks")
    record = fine_tune(
        train_records,
        val,
        test,
        tmp_path / name / "out",
        seed=0,
        stage1_epochs=2,
        stage2_epochs=1,
        pretrained=False,
        device="cpu",
        **{"deterministic": True, **kwargs},
    )
    state = torch.load(tmp_path / name / "out" / "model.pt", weights_only=True)
    return record, state


def _baseline_src(dest: Path) -> Path:
    """Extract the pre-change totbb package from git into `dest`, without touching the work tree."""
    # The baseline commit predates this folder's move, so its package sits at src/totbb from the git root.
    top = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=REPO, capture_output=True, check=True, text=True
    ).stdout.strip()
    archive = subprocess.run(
        ["git", "archive", "--format=tar", BASELINE_COMMIT, "src/totbb"],
        cwd=top,
        capture_output=True,
        check=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")
    return dest / "src"


def test_fine_tune_prefetch_on_equals_off_equals_pre_change_train_py(tmp_path):
    on, on_state = _fine_tune_run(tmp_path, "on", prefetch=2)
    off, off_state = _fine_tune_run(tmp_path, "off", prefetch=0)

    assert _canonical(on) == _canonical(off)
    assert on["pipeline"]["prefetch"] == 2 and off["pipeline"]["prefetch"] == 0
    assert on_state.keys() == off_state.keys()
    assert all(torch.equal(on_state[k], off_state[k]) for k in on_state)

    scratch = _baseline_src(tmp_path / "baseline_tree")
    runner = tmp_path / "runner.py"
    runner.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "from totbb.data.dataset import split\n"
        "from totbb.training.train import fine_tune, synthetic_records\n"
        "base = Path(sys.argv[1])\n"
        "s = split(synthetic_records(per_class=12, root=base / 'masks'))\n"
        "r = fine_tune(s.train, s.validation, s.test, base / 'out', seed=0, stage1_epochs=2, stage2_epochs=1,\n"
        "              pretrained=False, device='cpu')\n"
        "Path(sys.argv[2]).write_text(json.dumps(r))\n"
    )
    result_file = tmp_path / "baseline.json"
    base = tmp_path / "baseline_run"
    env = {**os.environ, "PYTHONPATH": str(scratch)}
    done = subprocess.run(
        [sys.executable, str(runner), str(base), str(result_file)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    baseline = json.loads(result_file.read_text())
    baseline_state = torch.load(base / "out" / "model.pt", weights_only=True)

    a, b = _canonical(baseline), _canonical(on)
    print("sha256 baseline (aba9047)", hashlib.sha256(a.encode()).hexdigest())
    print("sha256 prefetch=2       ", hashlib.sha256(b.encode()).hexdigest())
    assert a == b
    assert all(torch.equal(baseline_state[k], on_state[k]) for k in on_state)


def test_fine_tune_refuses_negative_prefetch_before_writing(tmp_path):
    train_records, val, test = _split_records(tmp_path / "masks")
    with pytest.raises(ValueError):
        fine_tune(train_records, val, test, tmp_path / "out", prefetch=-1, pretrained=False)
    assert not (tmp_path / "out").exists()


def test_cli_prefetch_flag_defaults_to_two_and_reaches_fine_tune(tmp_path, monkeypatch):
    seen = {}

    def fake_fine_tune(*args, **kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(train, "fine_tune", fake_fine_tune)
    assert train.main(["--smoke", "--out", str(tmp_path / "a")]) == 0
    assert seen["prefetch"] == 2
    seen.clear()
    assert train.main(["--smoke", "--prefetch", "0", "--out", str(tmp_path / "b")]) == 0
    assert seen["prefetch"] == 0
    with pytest.raises(SystemExit):
        train.main(["--smoke", "--prefetch", "-1", "--out", str(tmp_path / "c")])


# (d) exceptions ------------------------------------------------------------


def test_source_exception_reaches_consumer_at_its_position_with_traceback():
    def source():
        yield 1
        yield 2
        raise ValueError("bad frame three")

    before = set(threading.enumerate())
    got = []
    with pytest.raises(ValueError, match="bad frame three") as info:
        for item in prefetch(source(), depth=2):
            got.append(item)
    assert got == [1, 2]
    frames = [f.name for f in traceback.extract_tb(info.value.__traceback__)]
    assert "source" in frames  # the producer frame survives the hand-off
    _join_all(_no_extra_threads_left(before))
    assert not _no_extra_threads_left(before)


def test_source_exception_on_first_item_is_raised_not_swallowed():
    def source():
        raise KeyError("missing")
        yield  # pragma: no cover

    with pytest.raises(KeyError):
        list(prefetch(source(), depth=1))


# (e) early stop and shutdown ----------------------------------------------


def test_explicit_close_joins_the_producer_within_two_seconds():
    before = set(threading.enumerate())
    gen = prefetch(itertools.count(), depth=2)  # infinite source: the producer fills and blocks
    assert isinstance(gen, Generator)  # depth > 0 returns the generator, not the source
    assert next(gen) == 0
    assert next(gen) == 1
    started = time.perf_counter()
    gen.close()
    leftovers = _no_extra_threads_left(before)
    _join_all(leftovers)
    assert time.perf_counter() - started < 2.0
    assert not _no_extra_threads_left(before)


def test_break_from_a_for_loop_joins_the_producer_within_two_seconds():
    before = set(threading.enumerate())
    for value in prefetch(itertools.count(), depth=1):
        if value == 3:
            break
    # The generator is released at the break; CPython closes it on refcount zero.
    _join_all(_no_extra_threads_left(before))
    assert not _no_extra_threads_left(before)


def test_producer_thread_is_one_named_daemon_and_is_gone_afterwards():
    before = threading.active_count()
    extra_threads = []
    daemon_flags = []
    for _ in prefetch(range(5), depth=2):
        extra_threads.append(threading.active_count() - before)
        daemon_flags += [t.daemon for t in threading.enumerate() if t.name == "prefetch"]
    # The producer may exit before the last item is consumed, so only the upper
    # bound and the first reading (still running) are fixed.
    assert extra_threads[0] == 1 and max(extra_threads) == 1
    assert daemon_flags and all(daemon_flags)
    assert threading.active_count() == before


def test_source_iterator_is_created_on_the_consuming_thread():
    class Recording:
        thread = None

        def __iter__(self):
            Recording.thread = threading.current_thread()
            return iter(range(3))

    assert list(prefetch(Recording(), depth=2)) == [0, 1, 2]
    assert Recording.thread is threading.current_thread()


def test_early_stop_on_a_full_queue_does_not_deadlock():
    before = set(threading.enumerate())
    gen = prefetch(itertools.count(), depth=1)
    assert isinstance(gen, Generator)  # depth > 0 returns the generator, not the source
    next(gen)
    time.sleep(0.2)  # let the producer fill the queue and block on put
    gen.close()
    _join_all(_no_extra_threads_left(before))
    assert not _no_extra_threads_left(before)


# (f) slow producer and slow consumer --------------------------------------


def _slow(n, delay):
    for i in range(n):
        time.sleep(delay)
        yield i


def _with_watchdog(fn, limit: float = 10.0):
    result = {}

    def run():
        result["value"] = fn()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(limit)
    assert not worker.is_alive(), "deadlock: the call did not finish"
    return result["value"]


def test_slow_producer_completes_without_deadlock():
    assert _with_watchdog(lambda: list(prefetch(_slow(8, 0.05), depth=2))) == list(range(8))


def test_slow_consumer_completes_without_deadlock():
    def consume():
        out = []
        for value in prefetch(range(8), depth=1):
            time.sleep(0.05)
            out.append(value)
        return out

    assert _with_watchdog(consume) == list(range(8))


# (g) depth 0 --------------------------------------------------------------


def test_depth_zero_returns_the_iterable_and_starts_no_thread():
    source = [1, 2, 3]
    before = threading.active_count()
    out = prefetch(source, depth=0)
    assert out is source
    assert threading.active_count() == before
    assert list(out) == [1, 2, 3]
