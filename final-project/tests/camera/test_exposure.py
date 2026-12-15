"""The exposure helpers report every failure as a RuntimeError, as their docstrings promise."""

from __future__ import annotations

import subprocess

import pytest

from totbb.camera import capture


class _MissingTool:
    """A runner whose tool is not installed; remembers that it was asked to run."""

    def __init__(self) -> None:
        self.asked = 0

    def __call__(self, *args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.asked += 1
        raise FileNotFoundError(2, "No such file or directory", "v4l2-ctl")


def _refused(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="Permission denied")


def test_lock_without_v4l2_ctl_raises_runtime_error() -> None:
    runner = _MissingTool()

    with pytest.raises(RuntimeError, match="v4l2-ctl"):
        capture.lock_exposure("/dev/fake", runner=runner)

    assert runner.asked == 1


def test_restore_without_v4l2_ctl_raises_runtime_error() -> None:
    runner = _MissingTool()

    with pytest.raises(RuntimeError, match="v4l2-ctl"):
        capture.restore_auto_exposure("/dev/fake", runner=runner)

    assert runner.asked == 1


def test_lock_rejected_by_the_driver_raises_runtime_error() -> None:
    with pytest.raises(RuntimeError, match="Permission denied"):
        capture.lock_exposure("/dev/fake", runner=_refused)


def test_restore_rejected_by_the_driver_raises_runtime_error() -> None:
    with pytest.raises(RuntimeError, match="Permission denied"):
        capture.restore_auto_exposure("/dev/fake", runner=_refused)


def test_restore_turns_dynamic_frame_rate_back_on() -> None:
    calls: list[list[str]] = []

    def record(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(args=command, returncode=0, stdout="auto_exposure: 3\n", stderr="")

    capture.restore_auto_exposure("/dev/fake", runner=record)

    assert any("--set-ctrl=exposure_dynamic_framerate=1" in command for command in calls)
    assert any("--set-ctrl=auto_exposure=3" in command for command in calls)


def test_restore_still_succeeds_when_the_camera_has_no_dynamic_frame_rate() -> None:
    def record(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        refused = "exposure_dynamic_framerate" in " ".join(command)
        return subprocess.CompletedProcess(
            args=command,
            returncode=1 if refused else 0,
            stdout="auto_exposure: 3\n",
            stderr="unknown control" if refused else "",
        )

    assert capture.restore_auto_exposure("/dev/fake", runner=record).startswith("auto_exposure")
