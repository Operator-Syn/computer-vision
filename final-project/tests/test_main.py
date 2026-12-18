"""Tests for the package-level help entry point, `python -m totbb`.

The help must answer without the training dependencies, so the overview and the
`help` dispatch are checked in a subprocess that inspects `sys.modules`. The
forwarding path is checked against a fake `runpy.run_module`, and once against the
real interpreter so the real `argparse` is reached.
"""

from __future__ import annotations

import os
import re
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import totbb

PACKAGE = Path(totbb.__file__).resolve().parent
SRC = PACKAGE.parent
ROOT = SRC.parent

COMMANDS = (
    "adapt",
    "audit",
    "classical",
    "clip",
    "crossval",
    "demo",
    "extract",
    "live",
    "probe",
    "public",
    "purge",
    "train",
    "tui",
)

USED_LINES = (
    "uv run python -m totbb live --model runs/single-split/final --smooth 3",
    "uv run python -m totbb demo replay --run-dir runs/single-split/final --manifest captures/manifest.csv",
    "--count 48 --fps 1 --no-window --record docs/demo/replay.mp4",
    "uv run python -m totbb <command> --help",
)

CAVEAT = "The live label is a demo, not a measured result."


def _run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    """Run the package with this checkout's `src` on `PYTHONPATH`."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    return subprocess.run(
        [sys.executable, *argv],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        **kwargs,
    )


def _fake_run_module(monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]], exit_code: int | None) -> None:
    """Replace `runpy.run_module` with a recorder that optionally raises SystemExit."""

    def fake(name: str, *, run_name: str | None = None, alter_sys: bool = False, **_kwargs: Any) -> dict[str, Any]:
        calls.append({"name": name, "run_name": run_name, "alter_sys": alter_sys, "argv": list(sys.argv)})
        if exit_code is not None:
            raise SystemExit(exit_code)
        return {}

    monkeypatch.setattr(runpy, "run_module", fake)


@pytest.mark.parametrize("argv", [[], ["--help"], ["-h"], ["help"]])
def test_overview_is_the_same_for_every_help_spelling(
    argv: list[str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from totbb.__main__ import main

    monkeypatch.setattr(runpy, "run_module", lambda *a, **k: pytest.fail("overview must not run a module"))
    assert main(argv) == 0
    out = capsys.readouterr().out
    for name in COMMANDS:
        assert re.search(rf"^\s+{name}\s", out, re.MULTILINE), f"{name} missing from the overview"
    for line in USED_LINES:
        assert line in out, f"{line!r} missing from the overview"
    assert CAVEAT in out.splitlines()
    assert re.search(r"^\s+tui\s", out, re.MULTILINE), "tui missing from the overview"
    assert len(out.splitlines()) < 40


def test_overview_spellings_print_identical_text(capsys: pytest.CaptureFixture[str]) -> None:
    from totbb.__main__ import main

    texts = []
    for argv in ([], ["--help"], ["-h"], ["help"]):
        assert main(argv) == 0
        texts.append(capsys.readouterr().out)
    assert texts[0] == texts[1] == texts[2] == texts[3]


def test_table_lists_exactly_the_modules_that_can_run() -> None:
    from totbb.__main__ import COMMANDS as TABLE
    from totbb.__main__ import MODULES

    found: dict[str, str] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name in {"__main__.py", "__init__.py"}:
            continue  # the entry point and the area markers, not commands
        text = path.read_text(encoding="utf-8")
        if re.search(r"^def main\(", text, re.MULTILINE) and re.search(
            r'^if __name__ == "__main__":', text, re.MULTILINE
        ):
            relative = path.relative_to(PACKAGE).with_suffix("")
            found[path.stem] = "totbb." + ".".join(relative.parts)
    assert found == MODULES
    assert set(TABLE) == set(MODULES) == set(COMMANDS)


def test_every_table_entry_has_a_description() -> None:
    from totbb.__main__ import COMMANDS as TABLE

    for name, description in TABLE.items():
        assert description.strip(), name


def test_help_live_forwards_live_help(monkeypatch: pytest.MonkeyPatch) -> None:
    from totbb.__main__ import main

    calls: list[dict[str, Any]] = []
    _fake_run_module(monkeypatch, calls, None)
    original = list(sys.argv)

    assert main(["help", "live"]) == 0
    assert calls == [
        {
            "name": "totbb.camera.live",
            "run_name": "__main__",
            "alter_sys": True,
            "argv": ["python -m totbb.camera.live", "--help"],
        }
    ]
    assert sys.argv == original


def test_live_help_forwards_live_help(monkeypatch: pytest.MonkeyPatch) -> None:
    from totbb.__main__ import main

    calls: list[dict[str, Any]] = []
    _fake_run_module(monkeypatch, calls, None)

    assert main(["live", "--help"]) == 0
    assert calls[0]["name"] == "totbb.camera.live"
    assert calls[0]["argv"] == ["python -m totbb.camera.live", "--help"]


def test_live_arguments_are_forwarded_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    from totbb.__main__ import main

    calls: list[dict[str, Any]] = []
    _fake_run_module(monkeypatch, calls, None)

    assert main(["live", "--model", "x", "--smooth", "3"]) == 0
    assert calls == [
        {
            "name": "totbb.camera.live",
            "run_name": "__main__",
            "alter_sys": True,
            "argv": ["python -m totbb.camera.live", "--model", "x", "--smooth", "3"],
        }
    ]


def test_module_exit_code_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    from totbb.__main__ import main

    calls: list[dict[str, Any]] = []
    _fake_run_module(monkeypatch, calls, 2)

    with pytest.raises(SystemExit) as raised:
        main(["live"])
    assert raised.value.code == 2


def test_module_that_returns_normally_gives_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    from totbb.__main__ import main

    calls: list[dict[str, Any]] = []
    _fake_run_module(monkeypatch, calls, None)

    assert main(["demo", "replay"]) == 0
    assert calls[0]["name"] == "totbb.inference.demo"
    assert calls[0]["argv"] == ["python -m totbb.inference.demo", "replay"]


def test_unknown_command_exits_two_with_one_line(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from totbb.__main__ import main

    monkeypatch.setattr(runpy, "run_module", lambda *a, **k: pytest.fail("unknown command must not run a module"))

    assert main(["xyz"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == ["unknown command 'xyz'; run python -m totbb to list them"]


def test_help_for_unknown_command_exits_two_with_one_line(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from totbb.__main__ import main

    monkeypatch.setattr(runpy, "run_module", lambda *a, **k: pytest.fail("unknown command must not run a module"))

    assert main(["help", "xyz"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == ["unknown command 'xyz'; run python -m totbb to list them"]


def test_unknown_command_exits_two_in_a_subprocess() -> None:
    result = _run(["-m", "totbb", "xyz"])
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.splitlines() == ["unknown command 'xyz'; run python -m totbb to list them"]


def test_real_overview_in_a_subprocess() -> None:
    result = _run(["-m", "totbb"])
    assert result.returncode == 0, result.stderr
    for name in COMMANDS:
        assert re.search(rf"^\s+{name}\s", result.stdout, re.MULTILINE), name
    assert CAVEAT in result.stdout
    assert result.stderr == ""


def test_real_live_help_in_a_subprocess() -> None:
    result = _run(["-m", "totbb", "live", "--help"])
    assert result.returncode == 0, result.stderr
    assert "--model" in result.stdout
    assert "--smooth" in result.stdout


def test_overview_imports_no_heavy_module() -> None:
    script = (
        "import sys\n"
        "from totbb.__main__ import main\n"
        "main([])\n"
        "bad = [m for m in ('cv2', 'torch', 'torchvision', 'totbb.camera.live') if m in sys.modules]\n"
        "print(bad)\n"
        "raise SystemExit(1 if bad else 0)\n"
    )
    result = _run(["-c", script])
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1] == "[]"
