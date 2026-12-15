"""The exposure helpers report every failure as a RuntimeError, as their docstrings promise."""

from __future__ import annotations

import subprocess

import pytest

from totbb.camera import capture


def _no_v4l2(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
    raise FileNotFoundError(2, "No such file or directory", "v4l2-ctl")


def _refused(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="Permission denied")


def test_lock_without_v4l2_ctl_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", _no_v4l2)

    with pytest.raises(RuntimeError, match="v4l2-ctl"):
        capture.lock_exposure("/dev/fake")


def test_restore_without_v4l2_ctl_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", _no_v4l2)

    with pytest.raises(RuntimeError, match="v4l2-ctl"):
        capture.restore_auto_exposure("/dev/fake")


def test_lock_rejected_by_the_driver_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", _refused)

    with pytest.raises(RuntimeError, match="Permission denied"):
        capture.lock_exposure("/dev/fake")


def test_restore_rejected_by_the_driver_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", _refused)

    with pytest.raises(RuntimeError, match="Permission denied"):
        capture.restore_auto_exposure("/dev/fake")
