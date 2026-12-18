"""Tests for `scripts/fit_temperature.py`, on temporary run and manifest fixtures.

The script is loaded by path because `scripts/` is not a package. The model and
the split are replaced so the tests pin what the script writes and which half it
reads without touching a real checkpoint or the manifest.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="the fit script tests need the train dependency group")

import cv2  # noqa: E402
from torch import Tensor, nn  # noqa: E402

from totbb.data.dataset import POSES, Record  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
assert (ROOT / "pyproject.toml").is_file(), f"project root not found at {ROOT}"


def _load(name: str) -> ModuleType:
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fit = _load("fit_temperature")


class ConstantLogitsModel(nn.Module):
    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.logits = torch.tensor(logits, dtype=torch.float32)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.logits.repeat(inputs.shape[0], 1)


class OnlyValidation:
    """A split stand-in whose test half raises if anything touches it."""

    def __init__(self, validation: tuple[Record, ...]) -> None:
        self.validation = validation

    @property
    def test(self) -> tuple[Record, ...]:
        raise AssertionError("the script read the test half")


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, int]:
    frames: list[Record] = []
    for index, label in enumerate([0, 0, 1, 1]):
        mask_path = tmp_path / f"mask_{index}.png"
        cv2.imwrite(str(mask_path), np.zeros((128, 128), dtype=np.uint8))
        frames.append(
            Record(
                path=mask_path,
                participant="synthetic",
                session="g000000",
                pose=POSES[label],
                frame_index=index,
            )
        )
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"path,participant,session,pose,frame_index\n{frames[0].path},synthetic,g000000,standing,0\n")
    validation = tuple(frames)

    import totbb.data.dataset as dataset

    monkeypatch.setattr(dataset, "split_groups", lambda records: OnlyValidation(validation))
    monkeypatch.setattr(fit, "load_run_model", lambda run_dir: ConstantLogitsModel([2.0, 0.0, 0.0, 0.0]))

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(
        json.dumps({"recipe": {"backbone": "x"}, "test": {"accuracy": 0.93}, "history": [1]}, indent=2) + "\n"
    )
    return run_dir, len(validation)


def test_parser_defaults_point_at_the_saved_single_split_run() -> None:
    args = fit._parser().parse_args([])
    assert args.run_dir == "runs/single-split/final"
    assert args.manifest == "captures/manifest.csv"
    assert args.force is False


def test_writes_the_calibration_block_preserves_other_keys_and_never_reads_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir, frame_count = _fixture(tmp_path, monkeypatch)
    expected_temperature = round(2.0 / np.log(3.0), 6)

    code = fit.main(["--run-dir", str(run_dir), "--manifest", str(tmp_path / "manifest.csv")])

    assert code == 0
    record = json.loads((run_dir / "run.json").read_text())
    assert record["recipe"] == {"backbone": "x"}
    assert record["test"] == {"accuracy": 0.93}
    assert record["history"] == [1]
    assert record["calibration"] == {
        "method": "temperature",
        "temperature": expected_temperature,
        "fit_on": "validation",
        "frames": frame_count,
    }
    written = (run_dir / "run.json").read_text()
    assert written == json.dumps(record, indent=2) + "\n"
    out = capsys.readouterr().out
    assert "validation NLL at T=1" in out
    assert "fitted temperature" in out
    assert "validation NLL at T" in out
    assert "validation accuracy unchanged" in out


def test_refuses_an_existing_block_without_force_and_overwrites_with_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir, frame_count = _fixture(tmp_path, monkeypatch)
    original = {
        "recipe": {"backbone": "x"},
        "calibration": {"method": "temperature", "temperature": 1.0, "fit_on": "validation", "frames": 1},
    }
    (run_dir / "run.json").write_text(json.dumps(original, indent=2) + "\n")
    before = (run_dir / "run.json").read_bytes()

    code = fit.main(["--run-dir", str(run_dir), "--manifest", str(tmp_path / "manifest.csv")])

    assert code == 1
    assert "calibration" in capsys.readouterr().err
    assert (run_dir / "run.json").read_bytes() == before

    code = fit.main(["--run-dir", str(run_dir), "--manifest", str(tmp_path / "manifest.csv"), "--force"])

    assert code == 0
    record = json.loads((run_dir / "run.json").read_text())
    assert record["recipe"] == {"backbone": "x"}
    assert record["calibration"]["frames"] == frame_count
    assert record["calibration"]["temperature"] == round(2.0 / np.log(3.0), 6)
