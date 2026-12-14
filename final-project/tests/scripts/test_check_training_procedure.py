"""Tests for the determinism check in `scripts/check_training_procedure.py`.

The script is not importable as a package, so it is loaded by path. Each test builds a
throwaway repository under `tmp_path`: the check only walks `src/*/*.py`, so a two-file tree
is enough to drive it. `CHECK_TRAINING_PROCEDURE_SCRIPT` overrides the script path so a
mutated copy can be tested without touching the real one.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
assert (ROOT / "pyproject.toml").is_file(), f"project root not found at {ROOT}"
SCRIPT = Path(
    os.environ.get(
        "CHECK_TRAINING_PROCEDURE_SCRIPT",
        ROOT / "scripts" / "check_training_procedure.py",
    )
)

SEED_SOURCE = '''"""Seeding helper, so the determinism check finds `manual_seed`."""


def seed_everything(torch, seed: int) -> None:
    """Pin the RNG before a run."""
    torch.manual_seed(seed)
'''


def _load(path: Path) -> ModuleType:
    """Load a script by path; `scripts/` is not a package."""
    spec = importlib.util.spec_from_file_location("check_training_procedure", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_training_procedure"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def checker() -> Iterator[ModuleType]:
    """A fresh module per test, so `results` from one test cannot reach the next."""
    module = _load(SCRIPT)
    module.results.clear()
    yield module
    module.results.clear()


def _repo(tmp_path: Path, signature: str) -> Path:
    """Build a repository with one trainer whose `fit` has the given signature."""
    trainer = tmp_path / "src" / "pkg" / "train.py"
    trainer.parent.mkdir(parents=True)
    trainer.write_text(f'"""Synthetic trainer for the determinism check."""\n\n\n{signature}\n    return a\n')
    (trainer.parent / "seed.py").write_text(SEED_SOURCE)
    return tmp_path


def test_positional_only_parameters_do_not_crash_the_determinism_check(checker, tmp_path):
    """`/` makes `args` shorter than `defaults`; strict zip raised ValueError on that."""
    repo = _repo(tmp_path, "def fit(a, b=1, /, c=2, *, deterministic=False):")
    checker.check_determinism(repo)


def test_an_ordinary_signature_records_no_missing_kernel_finding(checker, tmp_path):
    """The ordinary path must keep reporting the opt-in switch, not a finding."""
    repo = _repo(tmp_path, "def fit(a, b=1, *, deterministic=False):")
    checker.check_determinism(repo)
    kernel = [r for r in checker.results if r[1] == "kernels free by default"]
    assert kernel, checker.results
    assert all(status == "PASS" for status, _, _ in kernel), kernel
