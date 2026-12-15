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


def test_restore_turns_dynamic_frame_rate_back_on(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def record(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(args=command, returncode=0, stdout="auto_exposure: 3\n", stderr="")

    monkeypatch.setattr(subprocess, "run", record)

    capture.restore_auto_exposure("/dev/fake")

    assert any("--set-ctrl=exposure_dynamic_framerate=1" in command for command in calls)
    assert any("--set-ctrl=auto_exposure=3" in command for command in calls)


def test_restore_still_succeeds_when_the_camera_has_no_dynamic_frame_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def record(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        refused = "exposure_dynamic_framerate" in " ".join(command)
        return subprocess.CompletedProcess(
            args=command,
            returncode=1 if refused else 0,
            stdout="auto_exposure: 3\n",
            stderr="unknown control" if refused else "",
        )

    monkeypatch.setattr(subprocess, "run", record)

    assert capture.restore_auto_exposure("/dev/fake").startswith("auto_exposure")
