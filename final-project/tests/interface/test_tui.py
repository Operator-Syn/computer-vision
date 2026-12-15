"""Tests for the interactive terminal interface, `python -m totbb tui`.

The pure functions (argv, the displayed line, validation) are tested directly.
The screen is driven through Textual's headless `run_test` with a fake launcher,
so no process starts and no camera or window is opened. Layout is checked at the
two sizes the interface must survive: 80x24 and 120x40.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Coroutine, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from totbb.__main__ import CAVEAT, COMMANDS
from totbb.interface import tui

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"


class Launcher:
    """Records argv and returns a fixed exit code."""

    def __init__(self, code: int = 0) -> None:
        self.code = code
        self.calls: list[list[str]] = []
        self.events: list[str] = []

    def __call__(self, argv: list[str]) -> int:
        self.calls.append(argv)
        self.events.append("run")
        return self.code


@pytest.fixture(autouse=True)
def _inside_the_temporary_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Relative output (the live log's folder) lands under `tmp_path`, not the checkout."""
    monkeypatch.chdir(tmp_path)


def run(coro: Coroutine[Any, Any, None]) -> None:
    asyncio.run(coro)


def make_runs(tmp_path: Path) -> tuple[Path, Path]:
    """A runs tree with one complete run and one folder missing `model.pt`."""
    root = tmp_path / "runs"
    complete = root / "single-split" / "final"
    incomplete = root / "adaptation" / "partial"
    for folder, model in ((complete, True), (incomplete, False)):
        folder.mkdir(parents=True)
        (folder / "run.json").write_text("{}", encoding="utf-8")
        if model:
            (folder / "model.pt").write_bytes(b"0")
    return complete, incomplete


def make_app(tmp_path: Path, launcher: Launcher | None = None) -> Any:
    return tui.make_app(
        runs_root=tmp_path / "runs",
        launcher=launcher or Launcher(),
        devices=["/dev/video0", "/dev/video1"],
    )


def command_line(app: Any) -> str:
    return str(app.query_one("#command-line").render())


# a. the argv builder and the displayed line ---------------------------------


def test_live_defaults_are_omitted() -> None:
    state = tui.FormState(command="live", model=tui.NO_MODEL)
    assert tui.command_args(state) == ["live"]
    assert tui.render_command(state) == "uv run python -m totbb live"
    assert tui.build_argv(state)[:3] == [sys.executable, "-m", "totbb"]


def test_live_model_and_smooth() -> None:
    state = tui.FormState(command="live", model="runs/single-split/final", smooth="3")
    assert tui.command_args(state) == ["live", "--model", "runs/single-split/final", "--smooth", "3"]
    assert tui.render_command(state).startswith("uv run python -m totbb live --model runs/single-split/final")
    assert state.smooth == "3"


def test_live_no_mirror_and_auto_exposure() -> None:
    state = tui.FormState(command="live", mirror=False)
    assert tui.command_args(state) == ["live", "--no-mirror"]
    state = tui.FormState(command="live", auto_exposure=True)
    assert tui.command_args(state) == ["live", "--auto-exposure"]


def test_live_log_path_is_quoted_on_the_display_only() -> None:
    state = tui.FormState(command="live", model="runs/a/b", log=True, log_path="/tmp/a b.csv")
    assert tui.command_args(state) == ["live", "--model", "runs/a/b", "--log", "/tmp/a b.csv"]
    assert "--log '/tmp/a b.csv'" in tui.render_command(state)


def test_demo_replay_with_every_option() -> None:
    state = tui.FormState(
        command="demo",
        run_dir="runs/a/b",
        manifest="captures/other.csv",
        count="10",
        fps="2.5",
        demo_smooth="3",
        window=False,
        record="records/out.mp4",
    )
    assert tui.command_args(state) == [
        "demo",
        "replay",
        "--run-dir",
        "runs/a/b",
        "--manifest",
        "captures/other.csv",
        "--count",
        "10",
        "--fps",
        "2.5",
        "--smooth",
        "3",
        "--record",
        "records/out.mp4",
        "--no-window",
    ]
    assert "uv run python -m totbb demo replay" in tui.render_command(state)


def test_demo_defaults_are_omitted() -> None:
    state = tui.FormState(command="demo", run_dir="runs/a/b")
    assert tui.command_args(state) == ["demo", "replay", "--run-dir", "runs/a/b"]
    assert tui.render_command(state) == "uv run python -m totbb demo replay --run-dir runs/a/b"


def test_other_commands_take_free_arguments() -> None:
    state = tui.FormState(command="train", extra='--epochs 2 "my runs"')
    assert tui.command_args(state) == ["train", "--epochs", "2", "my runs"]
    assert tui.render_command(state) == "uv run python -m totbb train --epochs 2 'my runs'"
    assert tui.FormState(command="train").extra == ""


# b. selecting a command ------------------------------------------------------


def test_selecting_a_command_changes_the_form_and_the_description(tmp_path: Path) -> None:
    make_runs(tmp_path)

    async def case() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert app.state.command == "live"
            assert app.query_one("#row-device").display
            assert app.query_one("#row-model").display
            assert not app.query_one("#row-smooth").display
            assert not app.query_one("#row-extra").display

            list_view = app.query_one("#commands")
            list_view.index = list(COMMANDS).index("train")
            await pilot.pause()

            assert app.state.command == "train"
            assert app.query_one("#row-extra").display
            assert not app.query_one("#row-device").display
            assert not app.query_one("#row-model").display
            description = str(app.query_one("#description").render())
            assert COMMANDS["train"] in description

    run(case())


# c. the filter ---------------------------------------------------------------


def test_filter_narrows_the_list_and_clearing_restores_it(tmp_path: Path) -> None:
    make_runs(tmp_path)

    async def case() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            filter_box = app.query_one("#filter")
            filter_box.value = "live"
            await pilot.pause()
            assert len(app.query("#commands ListItem")) == 1
            assert app.query_one("#cmd-live").display

            filter_box.value = ""
            await pilot.pause()
            assert len(app.query("#commands ListItem")) == len(COMMANDS) == 13

    run(case())


# d. the model select reveals smooth and the demo notice ----------------------


def test_choosing_a_model_reveals_smooth_and_the_notice(tmp_path: Path) -> None:
    complete, _ = make_runs(tmp_path)

    async def case() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert complete.is_dir()
            assert not app.query_one("#row-smooth").display
            assert not app.query_one("#notice").display

            app.query_one("#model").value = str(complete)
            await pilot.pause()
            assert app.query_one("#row-smooth").display
            assert app.query_one("#notice").display
            assert str(app.query_one("#notice").render()) == CAVEAT
            assert str(complete) in command_line(app)
            assert "--model" in command_line(app)

            app.query_one("#model").value = tui.NO_MODEL
            await pilot.pause()
            assert not app.query_one("#row-smooth").display
            assert not app.query_one("#notice").display
            assert "--model" not in command_line(app)

    run(case())


def test_a_run_folder_without_a_model_is_not_offered(tmp_path: Path) -> None:
    complete, incomplete = make_runs(tmp_path)
    assert tui.find_runs(tmp_path / "runs") == [str(complete)]
    app = make_app(tmp_path)
    assert str(incomplete) not in app.run_folders


# e. validation ---------------------------------------------------------------


def test_invalid_smooth_outlines_the_field_and_disables_run(tmp_path: Path) -> None:
    complete, _ = make_runs(tmp_path)

    async def case() -> None:
        launcher = Launcher()
        app = make_app(tmp_path, launcher)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.query_one("#model").value = str(complete)
            await pilot.pause()
            assert not app.query_one("#run").disabled

            smooth = app.query_one("#smooth")
            smooth.value = "0"
            await pilot.pause()
            assert app.query_one("#row-smooth").has_class("-invalid")
            assert "1 or more" in str(app.query_one("#error-smooth").render())
            assert app.query_one("#run").disabled

            smooth.value = "abc"
            await pilot.pause()
            assert app.query_one("#row-smooth").has_class("-invalid")
            assert app.query_one("#run").disabled

            app.action_run_command()
            await pilot.pause()
            assert launcher.calls == []

            smooth.value = "7"
            await pilot.pause()
            assert not app.query_one("#row-smooth").has_class("-invalid")
            assert app.query_one("#error-smooth").render() == ""
            assert not app.query_one("#run").disabled

    run(case())


def test_existing_log_path_is_an_error(tmp_path: Path) -> None:
    complete, _ = make_runs(tmp_path)

    async def case() -> None:
        launcher = Launcher()
        app = make_app(tmp_path, launcher)
        existing = tmp_path / "old.csv"
        existing.write_text("", encoding="utf-8")
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.query_one("#model").value = str(complete)
            app.query_one("#log").value = True
            await pilot.pause()
            log_path = app.query_one("#log_path")
            assert log_path.value.startswith("logs/live-")
            assert app.query_one("#row-log_path").display
            log_path.value = str(existing)
            await pilot.pause()
            assert app.query_one("#row-log_path").has_class("-invalid")
            assert "never overwrites" in str(app.query_one("#error-log_path").render())
            assert app.query_one("#run").disabled
            app.action_run_command()
            await pilot.pause()
            assert launcher.calls == []

    run(case())


def test_log_folder_is_created_only_on_run(tmp_path: Path) -> None:
    complete, _ = make_runs(tmp_path)

    async def case() -> None:
        launcher = Launcher()
        app = make_app(tmp_path, launcher)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.query_one("#model").value = str(complete)
            app.query_one("#log").value = True
            await pilot.pause()
            log = Path(app.query_one("#log_path").value)
            assert not log.parent.exists()
            app.action_run_command()
            await pilot.pause()
            assert log.parent.is_dir()
            assert len(launcher.calls) == 1

    run(case())


# f. run ----------------------------------------------------------------------


def test_run_calls_the_launcher_once_and_reports_success(tmp_path: Path) -> None:
    complete, _ = make_runs(tmp_path)

    async def case() -> None:
        launcher = Launcher(0)
        app = make_app(tmp_path, launcher)
        async with app.run_test(size=(120, 40), notifications=True) as pilot:
            await pilot.pause()
            app.query_one("#model").value = str(complete)
            await pilot.pause()
            await pilot.press("r")
            await pilot.pause()

            assert len(launcher.calls) == 1
            argv = launcher.calls[0]
            assert argv[:3] == [sys.executable, "-m", "totbb"]
            assert argv == tui.build_argv(app.state)
            assert app.last_notice is not None and app.last_notice[1] == "information"
            messages = [notification.message for notification in app._notifications]
            assert "exited with 0" in messages

    run(case())


def test_run_suspends_the_interface_around_the_launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    complete, _ = make_runs(tmp_path)

    async def case() -> None:
        launcher = Launcher(0)
        app = make_app(tmp_path, launcher)

        @contextmanager
        def fake_suspend() -> Iterator[None]:
            launcher.events.append("suspend")
            try:
                yield
            finally:
                launcher.events.append("resume")

        monkeypatch.setattr(app, "suspend", fake_suspend)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.query_one("#model").value = str(complete)
            await pilot.pause()
            await pilot.press("r")
            await pilot.pause()
            assert launcher.events == ["suspend", "run", "resume"]
            assert launcher.calls == [tui.build_argv(app.state)]

    run(case())


def test_a_failing_run_is_reported_with_the_error_style(tmp_path: Path) -> None:
    complete, _ = make_runs(tmp_path)

    async def case() -> None:
        launcher = Launcher(3)
        app = make_app(tmp_path, launcher)
        async with app.run_test(size=(120, 40), notifications=True) as pilot:
            await pilot.pause()
            app.query_one("#model").value = str(complete)
            await pilot.pause()
            await pilot.press("r")
            await pilot.pause()

            assert len(launcher.calls) == 1
            assert app.last_notice is not None and app.last_notice[1] == "error"
            assert "3" in app.last_notice[0]
            failures = [notification for notification in app._notifications if notification.severity == "error"]
            assert failures and "exited with 3" in failures[0].message

    run(case())


# g. copy and help ------------------------------------------------------------


def test_copy_puts_the_displayed_line_on_the_clipboard(tmp_path: Path) -> None:
    complete, _ = make_runs(tmp_path)

    async def case() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40), notifications=True) as pilot:
            await pilot.pause()
            app.query_one("#model").value = str(complete)
            await pilot.pause()
            displayed = command_line(app)
            await pilot.press("c")
            await pilot.pause()
            assert app._clipboard == displayed
            assert "copied" in [notification.message for notification in app._notifications]

    run(case())


def test_help_shows_the_commands_own_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_runs(tmp_path)
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_kwargs: Any) -> SimpleNamespace:
        calls.append(argv)
        return SimpleNamespace(stdout="usage: totbb live ...", stderr="", returncode=0)

    monkeypatch.setattr(tui.subprocess, "run", fake_run)

    async def case() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("h")
            await pilot.pause()
            assert calls == [[sys.executable, "-m", "totbb", "live", "--help"]]
            assert "usage: totbb live" in str(app.screen.query_one("#help-text").render())
            await pilot.press("escape")
            await pilot.pause()
            assert app.screen is app.screen_stack[0]

    run(case())


# h. layout -------------------------------------------------------------------


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_layout_at_both_sizes_keeps_every_region_inside_the_screen(tmp_path: Path, size: tuple[int, int]) -> None:
    make_runs(tmp_path)

    async def case() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            width, height = size
            for selector in ("#commands", "#form", "#command-panel", "Footer"):
                region = app.query_one(selector).region
                assert region.width > 0 and region.height > 0, f"{selector} is empty at {size}"
                assert region.x >= 0 and region.y >= 0, f"{selector} starts outside {size}"
                assert region.right <= width and region.bottom <= height, f"{selector} ends outside {size}"
            assert not app.query_one("#form").region.overlaps(app.query_one("#command-panel").region)

    run(case())


# i. without Textual, and quitting cleanly ------------------------------------


def test_without_textual_it_prints_one_line_and_exits_2() -> None:
    script = (
        "import sys\nsys.modules['textual'] = None\nfrom totbb.__main__ import main\nraise SystemExit(main(['tui']))\n"
    )
    import os

    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    result = __import__("subprocess").run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 2
    assert result.stderr.splitlines() == [tui.MISSING_TEXTUAL]


def test_it_starts_and_quits_cleanly_on_q(tmp_path: Path) -> None:
    make_runs(tmp_path)

    async def case() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("q")
            await pilot.pause()
        assert app.return_code == 0

    run(case())


# j. the overview stays light ------------------------------------------------


def test_overview_lists_tui_without_importing_it() -> None:
    script = (
        "import sys\n"
        "from totbb.__main__ import main\n"
        "assert main([]) == 0\n"
        "heavy = [name for name in ('textual', 'cv2', 'torch', 'totbb.interface.tui') if name in sys.modules]\n"
        "print('heavy', heavy)\n"
    )
    import os

    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    result = __import__("subprocess").run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "heavy []" in result.stdout
    assert "tui" in result.stdout
