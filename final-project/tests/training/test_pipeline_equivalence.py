"""The data-pipeline speed-up must not change any number the trainer produces.

Every test here compares a new path against an independent reference: either a
verbatim copy of the pre-change per-sample code (`_legacy_item`) or the pre-change
`train.py` itself, run in a scratch copy. Nothing compares the new code with itself.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="pipeline tests need the train dependency group")
cv2 = pytest.importorskip("cv2")

from totbb.data.dataset import Record  # noqa: E402
from totbb.training.train import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    MaskCache,
    MaskDataset,
    fine_tune,
    normalise_batch,
    synthetic_records,
)

REPO = Path(__file__).resolve().parents[2]
assert (REPO / "pyproject.toml").is_file(), f"project root not found at {REPO}"
BASELINE_COMMIT = "e3d85a8"


def _legacy_item(record, size, augment, rng):
    """Verbatim copy of the pre-change MaskDataset.__getitem__ body."""
    from totbb.training.augment import augment_mask

    mask = cv2.imread(str(record.path), cv2.IMREAD_GRAYSCALE)
    if mask.shape[:2] != (size, size):
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    image = mask.astype(np.float32) / 255.0
    if augment:
        raw = (image * 255.0).astype(np.uint8)
        image = augment_mask(raw, rng).astype(np.float32) / 255.0
    tensor = torch.from_numpy(image).unsqueeze(0).repeat(3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (tensor - mean) / std, record.label


def _records(tmp_path, n=24):
    rng = np.random.default_rng(3)
    out = []
    for i in range(n):
        canvas = np.zeros((128, 128), dtype=np.uint8)
        x, y = rng.integers(10, 60, size=2)
        cv2.rectangle(canvas, (int(x), int(y)), (int(x) + 40, int(y) + 50), 255, -1)
        # Non-binary grey values so the uint8 -> float -> uint8 round trip is exercised.
        canvas = np.clip(canvas.astype(int) + rng.integers(-3, 4, size=canvas.shape) * (canvas > 0), 0, 255)
        path = tmp_path / f"m{i:03d}.png"
        cv2.imwrite(str(path), canvas.astype(np.uint8))
        out.append(Record(path=path, participant="p", session="s", pose=_pose(i), frame_index=i))
    return out


def _pose(i):
    from totbb.data.dataset import POSES

    return POSES[i % len(POSES)]


def _new_item(dataset, i):
    tensor, label = dataset[i]
    return normalise_batch(tensor.unsqueeze(0), "cpu")[0], label


# (a) -----------------------------------------------------------------------


@pytest.mark.parametrize("augment", [False, True])
def test_new_path_is_bit_identical_to_legacy_over_a_full_epoch(tmp_path, augment):
    records = _records(tmp_path)
    rng = np.random.default_rng(7)
    new = MaskDataset(records, augment=augment, seed=7, raw=True, cache=MaskCache())
    old = MaskDataset(records, augment=augment, seed=7, raw=False, cache=None)
    for i in [*range(len(records)), 5, 0, 17, 5]:  # in order, then revisits
        expected, expected_label = _legacy_item(records[i], 224, augment, rng)
        got_new, label_new = _new_item(new, i)
        got_old, label_old = old[i]
        assert torch.equal(got_new, expected)
        assert torch.equal(got_old, expected)
        assert label_new == label_old == expected_label


def test_raw_item_is_single_channel_unit_range(tmp_path):
    records = _records(tmp_path, 4)
    tensor, _ = MaskDataset(records, raw=True)[0]
    assert tensor.shape == (1, 224, 224)
    assert tensor.dtype == torch.float32
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0


def test_default_dataset_still_returns_normalised_three_channels(tmp_path):
    records = _records(tmp_path, 4)
    tensor, _ = MaskDataset(records)[0]
    assert tensor.shape == (3, 224, 224)


# (b) -----------------------------------------------------------------------


def test_warm_cache_gives_same_tensors_as_cold_cache_with_augmentation(tmp_path):
    records = _records(tmp_path)
    cache = MaskCache()
    dataset = MaskDataset(records, augment=True, seed=11, raw=True, cache=cache)
    cold = [dataset[i][0].clone() for i in range(len(records))]
    assert cache.misses == len(records) and cache.hits == 0
    dataset.rng = np.random.default_rng(11)
    warm = [dataset[i][0].clone() for i in range(len(records))]
    assert cache.hits == len(records)
    assert all(torch.equal(a, b) for a, b in zip(cold, warm, strict=True))


# (c) -----------------------------------------------------------------------


def test_cache_entries_are_read_only_and_survive_augmentation(tmp_path):
    records = _records(tmp_path, 6)
    cache = MaskCache()
    dataset = MaskDataset(records, augment=True, seed=1, raw=True, cache=cache)
    before = cache.get(records[2].path, 224).copy()
    for _ in range(5):
        dataset[2]
    after = cache.get(records[2].path, 224)
    assert np.array_equal(before, after)
    assert after.dtype == np.uint8 and after.shape == (224, 224)
    assert not after.flags.writeable
    with pytest.raises(ValueError):
        after[0, 0] = 1


def test_cache_get_returns_same_pixels_as_a_direct_read(tmp_path):
    records = _records(tmp_path, 2)
    direct = cv2.resize(
        cv2.imread(str(records[0].path), cv2.IMREAD_GRAYSCALE), (224, 224), interpolation=cv2.INTER_NEAREST
    )
    assert np.array_equal(MaskCache().get(records[0].path, 224), direct)


def test_missing_file_still_raises_and_is_not_cached(tmp_path):
    cache = MaskCache()
    with pytest.raises(FileNotFoundError):
        cache.get(tmp_path / "nope.png", 224)
    assert cache.nbytes == 0 and len(cache) == 0


# (d) -----------------------------------------------------------------------


def test_max_bytes_is_respected_and_results_stay_correct(tmp_path):
    records = _records(tmp_path, 10)
    per_entry = 224 * 224
    cache = MaskCache(max_bytes=int(per_entry * 2.5))  # room for two entries
    for _ in range(3):
        for r in records:
            got = cache.get(r.path, 224)
            direct = cv2.resize(
                cv2.imread(str(r.path), cv2.IMREAD_GRAYSCALE), (224, 224), interpolation=cv2.INTER_NEAREST
            )
            assert np.array_equal(got, direct)
            assert cache.nbytes <= cache.max_bytes
    assert cache.nbytes == 2 * per_entry
    assert cache.hits == 4  # the two stored entries, hit on each of the two later passes
    assert cache.misses == 30 - 4


def test_zero_limit_cache_never_stores(tmp_path):
    records = _records(tmp_path, 3)
    cache = MaskCache(max_bytes=0)
    for r in records:
        cache.get(r.path, 224)
        cache.get(r.path, 224)
    assert cache.nbytes == 0 and cache.hits == 0 and cache.misses == 6


def test_default_limit_is_512_mib():
    assert MaskCache().max_bytes == 512 * 1024 * 1024


# (f) -----------------------------------------------------------------------


def test_normalise_batch_equals_per_sample_normalisation():
    g = torch.Generator().manual_seed(0)
    batch = torch.rand(5, 1, 32, 32, generator=g)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    expected = torch.stack([(b.repeat(3, 1, 1) - mean) / std for b in batch])
    got = normalise_batch(batch, "cpu")
    assert got.shape == (5, 3, 32, 32) and got.dtype == torch.float32
    assert torch.equal(got, expected)


# (e) -----------------------------------------------------------------------


def _split_records(root):
    from totbb.data.dataset import split

    records = synthetic_records(per_class=12, root=root)
    s = split(records)
    return s.train, s.validation, s.test


def _canonical(record):
    """Drop what is allowed to differ between runs; keep every number that must not.

    ``optimizer`` is dropped because it was added to the record after the baseline
    commit, and the baseline copy of the code cannot emit it. The comparison is about
    the metrics and the weights, not about the schema growing by one honest key.
    """
    record = json.loads(json.dumps(record))
    record.pop("pipeline", None)
    for epoch in record["history"]:
        epoch.pop("seconds", None)
    record["recipe"].pop("torch", None)
    record["recipe"].pop("optimizer", None)
    record["recipe"].pop("augment", None)  # added after the baseline commit
    record["recipe"].pop("deterministic", None)  # added after the baseline commit
    return json.dumps(record, sort_keys=True)


def _run(tmp_path, name, **kwargs):
    train, val, test = _split_records(tmp_path / name / "masks")
    return fine_tune(
        train,
        val,
        test,
        tmp_path / name / "out",
        seed=0,
        stage1_epochs=1,
        stage2_epochs=1,
        pretrained=False,
        device="cpu",
        **{"deterministic": True, **kwargs},
    )


def test_fine_tune_cache_on_equals_cache_off(tmp_path):
    on = _run(tmp_path, "on", cache_masks=True)
    off = _run(tmp_path, "off", cache_masks=False)
    assert _canonical(on) == _canonical(off)
    assert on["pipeline"]["cache_masks"] is True
    assert on["pipeline"]["cache_hits"] > 0 and on["pipeline"]["cache_misses"] > 0
    assert off["pipeline"] == {"cache_masks": False, "cache_hits": 0, "cache_misses": 0, "prefetch": 2}


def test_fine_tune_uses_a_given_mask_cache(tmp_path):
    cache = MaskCache()
    record = _run(tmp_path, "shared", mask_cache=cache)
    assert cache.misses > 0 and cache.hits > 0
    assert record["pipeline"]["cache_hits"] == cache.hits
    assert record["pipeline"]["cache_misses"] == cache.misses


def test_fine_tune_matches_pre_change_train_py(tmp_path):
    show = subprocess.run(
        ["git", "show", f"{BASELINE_COMMIT}:src/totbb/train.py"], cwd=REPO, capture_output=True, text=True
    )
    if show.returncode != 0:
        pytest.skip(f"baseline commit {BASELINE_COMMIT} not available")
    scratch = tmp_path / "baseline_src"
    shutil.copytree(REPO / "src" / "totbb", scratch / "totbb")
    (scratch / "totbb" / "train.py").write_text(show.stdout)

    runner = tmp_path / "runner.py"
    runner.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "from totbb.data.dataset import split\n"
        "from totbb.training.train import fine_tune, synthetic_records\n"
        "base = Path(sys.argv[1])\n"
        "recs = synthetic_records(per_class=12, root=base / 'masks')\n"
        "s = split(recs)\n"
        "r = fine_tune(s.train, s.validation, s.test, base / 'out', seed=0, stage1_epochs=1, stage2_epochs=1,\n"
        "              pretrained=False, device='cpu')\n"
        "Path(sys.argv[2]).write_text(json.dumps(r))\n"
    )
    result_file = tmp_path / "baseline.json"
    env = {**os.environ, "PYTHONPATH": str(scratch)}
    # No -I here: the scratch copy must be importable through PYTHONPATH.
    done = subprocess.run(
        [sys.executable, str(runner), str(tmp_path / "baseline_run"), str(result_file)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    baseline = json.loads(result_file.read_text())
    assert "pipeline" not in baseline  # confirms the scratch copy really is the old code

    new = _run(tmp_path, "new")
    a, b = _canonical(baseline), _canonical(new)
    print("sha256 baseline", hashlib.sha256(a.encode()).hexdigest())
    print("sha256 new     ", hashlib.sha256(b.encode()).hexdigest())
    assert a == b


# --- packed items: uint8 on the wire, float conversion on the device ---------------


def test_packed_path_is_bit_identical_to_legacy_over_a_full_epoch(tmp_path):
    """uint8 items plus the lookup-table conversion equal the old float32 path exactly.

    `_records` writes non-binary grey values, so the uint8 -> float32 -> uint8 round trip
    that the old code ran per sample is exercised here, not skipped.
    """
    records = _records(tmp_path)
    for augment in (False, True):
        rng = np.random.default_rng(7)
        packed = MaskDataset(records, augment=augment, seed=7, raw=True, packed=True, cache=MaskCache())
        for i in [*range(len(records)), 5, 0, 17, 5]:
            expected, expected_label = _legacy_item(records[i], 224, augment, rng)
            item, label = packed[i]
            assert item.dtype == torch.uint8 and tuple(item.shape) == (1, 224, 224)
            assert torch.equal(normalise_batch(item.unsqueeze(0), "cpu")[0], expected)
            assert label == expected_label


def test_the_float_round_trip_is_the_identity_for_every_grey_level():
    """The premise that lets the packed path skip the old float32 round trip.

    The old code turned a mask into float32 / 255, then back with * 255 and a uint8 cast,
    before every augmentation. If that is the identity for all 256 grey levels, skipping it
    changes nothing. It was assumed to lose a level for some values; checked exhaustively
    here, it does not. If a numpy or float change ever breaks this, this test fails and the
    packed path stops being exact.
    """
    levels = np.arange(256, dtype=np.uint8)
    round_trip = ((levels.astype(np.float32) / 255.0) * 255.0).astype(np.uint8)
    assert np.array_equal(round_trip, levels)


def test_unit_lookup_table_equals_numpy_float32_division():
    """Dividing on the device by a scalar can multiply by a reciprocal; the table cannot."""
    values = torch.arange(256, dtype=torch.uint8).reshape(1, 1, 16, 16)
    got = normalise_batch(values, "cpu")[0, 0]  # channel 0 of the normalised batch
    unit = (np.arange(256, dtype=np.float32) / 255.0).reshape(16, 16)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)[0]
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)[0]
    assert torch.equal(got, (torch.from_numpy(unit) - mean) / std)


def test_packed_batches_are_a_quarter_the_size(tmp_path):
    records = _records(tmp_path)
    packed = MaskDataset(records, raw=True, packed=True, cache=MaskCache())[0][0]
    unpacked = MaskDataset(records, raw=True, cache=MaskCache())[0][0]
    assert packed.nbytes * 4 == unpacked.nbytes


def test_packed_without_raw_is_refused(tmp_path):
    with pytest.raises(ValueError, match="packed"):
        MaskDataset(_records(tmp_path), raw=False, packed=True)


def test_fine_tune_with_packed_input_equals_the_previous_trainer(tmp_path):
    """`fine_tune` now ships uint8; its history, metrics and selection must not move."""
    test_fine_tune_matches_pre_change_train_py(tmp_path)
