"""Tests for the interactive terminal interface, `python -m totbb tui`.

The pure functions (argv, the displayed line, validation) are tested directly and
need no Textual: neither does importing the launcher. The screen is driven through
Textual's headless `run_test` with a fake launcher, so no process starts and no
camera or window is opened; those tests skip when Textual is not installed. Layout
is checked at the two sizes the interface must survive: 80x24 and 120x40.

The form is pinned to the commands' own argparse parsers: every option the parser
defines has a form field, and the argv the form builds at its defaults parses back
to the parser's defaults. A new option in either parser fails these tests until the
form carries it or lists it as deliberately left out.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
from collections.abc import Coroutine, Generator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from totbb.__main__ import CAVEAT, COMMANDS
from totbb.interface import tui

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

# The form field that carries each parser option, by dest. `--log` is one field;
# its path is the second, derived field `log_path`.
LIVE_OPTION_FIELDS = {
    "device": "device",
    "settle": "settle",
    "no_mirror": "mirror",
    "model": "model",
    "smooth": "smooth",
    "min_confidence": "min_confidence",
    "log": "log",
    "auto_exposure": "auto_exposure",
}
DEMO_OPTION_FIELDS = {
    "run_dir": "run_dir",
    "manifest": "manifest",
    "count": "count",
    "fps": "fps",
    "smooth": "demo_smooth",
    "record": "record",
    "no_window": "window",
}

# Options the form deliberately leaves out, per command. Empty on purpose: the form
# mirrors the parsers, so an option added to a command must either gain a field or
# be named here with the reason.
DELIBERATELY_OMITTED: dict[str, frozenset[str]] = {"live": frozenset(), "demo": frozenset()}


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


def make_app(
    tmp_path: Path,
    launcher: Launcher | None = None,
    suspender: Any = None,
    help_fetcher: Any = None,
) -> Any:
    pytest.importorskip("textual")
    return tui.make_app(
        runs_root=tmp_path / "runs",
        launcher=launcher or Launcher(),
        devices=["/dev/video0", "/dev/video1"],
        suspender=suspender,
        help_fetcher=help_fetcher,
    )


def command_line(app: Any) -> str:
    return str(app.query_one("#command-line").render())


def toasts(app: Any) -> list[str]:
    """The notification text as the user sees it, toasts included."""
    return [str(toast.render()) for toast in app.query("Toast")]


def run_python(script: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def option_actions(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    """The parser's optional arguments by dest, minus `help`; argparse lists them privately."""
    return {action.dest: action for action in parser._actions if action.option_strings and action.dest != "help"}


def live_parser() -> argparse.ArgumentParser:
    from totbb.camera.live import _parser

    return _parser()


def demo_parser() -> argparse.ArgumentParser:
    pytest.importorskip("torch")
    from totbb.inference.demo import _parser

    return _parser()


def demo_replay_parser() -> argparse.ArgumentParser:
    for action in demo_parser()._actions:
        choices = getattr(action, "choices", None)
        if isinstance(choices, dict) and "replay" in choices:
            return choices["replay"]
    raise AssertionError("the demo command has no replay subcommand")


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


def test_live_min_confidence_is_passed_only_when_it_differs_and_a_model_is_chosen() -> None:
    state = tui.FormState(command="live", model="runs/a/b", min_confidence="0.9")
    assert tui.command_args(state) == ["live", "--model", "runs/a/b", "--min-confidence", "0.9"]
    assert tui.command_args(tui.FormState(command="live", model="runs/a/b")) == ["live", "--model", "runs/a/b"]
    assert tui.command_args(tui.FormState(command="live", min_confidence="0.9")) == ["live"]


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
    actions = option_actions(demo_replay_parser())
    state = tui.FormState(command="demo", run_dir="runs/a/b")
    assert state.manifest == actions["manifest"].default
    assert state.count == str(actions["count"].default)
    assert state.fps == str(actions["fps"].default)
    assert state.demo_smooth == str(actions["smooth"].default)
    assert state.window is (not actions["no_window"].default)
    assert tui.command_args(state) == ["demo", "replay", "--run-dir", "runs/a/b"]
    assert tui.render_command(state) == "uv run python -m totbb demo replay --run-dir runs/a/b"


def test_demo_defaults_omit_every_option() -> None:
    assert tui.command_args(tui.FormState(command="demo")) == ["demo", "replay"]


def test_demo_without_a_run_folder_shows_a_placeholder() -> None:
    state = tui.FormState(command="demo")
    assert tui.command_args(state) == ["demo", "replay"], "the argv never invents a path"
    assert tui.render_command(state) == "uv run python -m totbb demo replay --run-dir <run folder>"
    assert "run_dir" in tui.validation_errors(state)


def test_other_commands_take_free_arguments() -> None:
    state = tui.FormState(command="train", extra='--epochs 2 "my runs"')
    assert tui.command_args(state) == ["train", "--epochs", "2", "my runs"]
    assert tui.render_command(state) == "uv run python -m totbb train --epochs 2 'my runs'"
    assert tui.FormState(command="train").extra == ""


def test_extra_arguments_with_an_unbalanced_quote_fall_back_to_whitespace() -> None:
    state = tui.FormState(command="train", extra='--epochs "2')
    assert tui.command_args(state) == ["train", "--epochs", '"2']


# b. the form and the real parsers -------------------------------------------


def assert_every_option_has_a_field(
    command: str,
    parser: argparse.ArgumentParser,
    mapping: dict[str, str],
    form_fields: tuple[str, ...],
) -> None:
    missing = set(option_actions(parser)) - set(mapping) - DELIBERATELY_OMITTED[command]
    assert not missing, f"{command} options with no form field: {sorted(missing)}"
    assert set(mapping.values()) <= set(form_fields), f"{command} option fields missing from the form"


def test_every_live_option_has_a_form_field() -> None:
    assert_every_option_has_a_field("live", live_parser(), LIVE_OPTION_FIELDS, tui.LIVE_FIELDS)


def test_every_demo_option_has_a_form_field() -> None:
    assert_every_option_has_a_field("demo", demo_replay_parser(), DEMO_OPTION_FIELDS, tui.DEMO_FIELDS)


def test_live_form_defaults_are_the_parser_defaults() -> None:
    parser = live_parser()
    parsed = parser.parse_args(tui.command_args(tui.FormState(command="live"))[1:])
    for dest, action in option_actions(parser).items():
        assert getattr(parsed, dest) == action.default, f"--{dest.replace('_', '-')} default"


def test_live_smooth_default_is_the_parser_default() -> None:
    parser = live_parser()
    parsed = parser.parse_args(tui.command_args(tui.FormState(command="live", model="runs/a/b"))[1:])
    assert parsed.smooth == option_actions(parser)["smooth"].default


def test_live_min_confidence_default_is_the_parser_default() -> None:
    parser = live_parser()
    parsed = parser.parse_args(tui.command_args(tui.FormState(command="live", model="runs/a/b"))[1:])
    assert parsed.min_confidence == option_actions(parser)["min_confidence"].default
    assert float(tui.FormState().min_confidence) == option_actions(parser)["min_confidence"].default


def test_demo_form_defaults_are_the_parser_defaults() -> None:
    parsed = demo_parser().parse_args(tui.command_args(tui.FormState(command="demo", run_dir="runs/a/b"))[1:])
    assert parsed.run_dir == "runs/a/b"
    for dest, action in option_actions(demo_replay_parser()).items():
        if dest == "run_dir":
            continue
        assert getattr(parsed, dest) == action.default, f"--{dest.replace('_', '-')} default"


# c. selecting a command ------------------------------------------------------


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


# d. the filter ---------------------------------------------------------------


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
            assert len(app.query("#commands ListItem")) == len(COMMANDS)

    run(case())


# e. the model select reveals smooth and the demo notice ----------------------


def test_choosing_a_model_reveals_smooth_and_the_notice(tmp_path: Path) -> None:
    complete, _ = make_runs(tmp_path)

    async def case() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert complete.is_dir()
            assert not app.query_one("#row-smooth").display
            assert not app.query_one("#row-min_confidence").display
            assert not app.query_one("#notice").display

            app.query_one("#model").value = str(complete)
            await pilot.pause()
            assert app.query_one("#row-smooth").display
            assert app.query_one("#row-min_confidence").display
            assert app.query_one("#notice").display
            assert str(app.query_one("#notice").render()) == CAVEAT
            assert str(complete) in command_line(app)
            assert "--model" in command_line(app)

            app.query_one("#model").value = tui.NO_MODEL
            await pilot.pause()
            assert not app.query_one("#row-smooth").display
            assert not app.query_one("#row-min_confidence").display
            assert not app.query_one("#notice").display
            assert "--model" not in command_line(app)

    run(case())


def test_the_notice_stays_hidden_on_demo_with_a_model_chosen(tmp_path: Path) -> None:
    complete, _ = make_runs(tmp_path)

    async def case() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.query_one("#model").value = str(complete)
            await pilot.pause()
            assert app.query_one("#notice").display

            app.query_one("#commands").index = list(COMMANDS).index("demo")
            await pilot.pause()
            assert app.state.command == "demo"
            assert app.state.model == str(complete)
            assert not app.query_one("#notice").display

    run(case())


def test_a_run_folder_without_a_model_is_not_offered(tmp_path: Path) -> None:
    complete, incomplete = make_runs(tmp_path)
    assert tui.find_runs(tmp_path / "runs") == [str(complete)]
    app = make_app(tmp_path)
    assert str(incomplete) not in app.run_folders


# f. validation ---------------------------------------------------------------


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


@pytest.mark.parametrize("value", ["1.5", "-0.1", "nan", "inf", "", "abc"])
def test_min_confidence_outside_zero_to_one_is_an_error(value: str) -> None:
    errors = tui.validation_errors(tui.FormState(command="live", model=tui.NO_MODEL, min_confidence=value))
    assert "min_confidence" not in errors, "not checked while no model is chosen"
    state = tui.FormState(command="live", model="runs/a/b", min_confidence=value)
    assert "from 0 to 1" in tui.validation_errors(state)["min_confidence"]


@pytest.mark.parametrize("value", ["0", "0.8", "1"])
def test_min_confidence_inside_zero_to_one_is_accepted(value: str) -> None:
    state = tui.FormState(command="live", model="runs/a/b", min_confidence=value)
    assert "min_confidence" not in tui.validation_errors(state)


def test_settle_below_the_background_model_minimum_is_an_error() -> None:
    from totbb.camera.background import BackgroundModel

    for frames in ("1", "2"):
        errors = tui.validation_errors(tui.FormState(command="live", settle=frames))
        assert "3 or more" in errors["settle"], frames
    BackgroundModel(settle_frames=3)
    with pytest.raises(ValueError):
        BackgroundModel(settle_frames=2)
    assert "settle" not in tui.validation_errors(tui.FormState(command="live", settle="3"))


def test_settle_two_is_shown_inline_and_disables_run(tmp_path: Path) -> None:
    make_runs(tmp_path)

    async def case() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            settle = app.query_one("#settle")
            settle.value = "2"
            await pilot.pause()
            assert app.query_one("#row-settle").has_class("-invalid")
            assert "3 or more" in str(app.query_one("#error-settle").render())
            assert app.query_one("#run").disabled

            settle.value = "3"
            await pilot.pause()
            assert not app.query_one("#row-settle").has_class("-invalid")
            assert not app.query_one("#run").disabled

    run(case())


def test_a_log_needs_a_model() -> None:
    state = tui.FormState(command="live", model=tui.NO_MODEL, log=True, log_path="logs/live.csv")
    assert tui.validation_errors(state) == {"log": "a log needs a model"}


def test_extra_arguments_with_an_unbalanced_quote_are_refused() -> None:
    state = tui.FormState(command="train", extra='--epochs "2')
    assert tui.validation_errors(state) == {"extra": "unbalanced quote in the extra arguments"}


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


def test_the_check_follows_an_expanded_home(tmp_path: Path) -> None:
    (tmp_path / "old.csv").write_text("", encoding="utf-8")
    state = tui.FormState(command="live", model="runs/a/b", log=True, log_path="~/old.csv")
    assert "never overwrites" in tui.validation_errors(state, home=tmp_path)["log_path"]


def test_log_path_expands_home_for_the_argv_and_the_line(tmp_path: Path) -> None:
    state = tui.FormState(command="live", model="runs/a/b", log=True, log_path="~/logs/live.csv")
    expanded = str(tmp_path / "logs" / "live.csv")
    assert tui.command_args(state, home=tmp_path) == ["live", "--model", "runs/a/b", "--log", expanded]
    assert expanded in tui.render_command(state, home=tmp_path)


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
            app.query_one("#log_path").value = "logs/live.csv"
            await pilot.pause()
            log = tmp_path / "logs" / "live.csv"
            assert not log.parent.exists()
            app.action_run_command()
            await pilot.pause()
            assert log.parent.is_dir()
            assert len(launcher.calls) == 1
            assert launcher.calls[0][-2:] == ["--log", "logs/live.csv"]

    run(case())


# g. run ----------------------------------------------------------------------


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

            assert launcher.calls == [[sys.executable, "-m", "totbb", "live", "--model", str(complete)]]
            assert toasts(app) == ["exited with 0"]

    run(case())


def test_run_suspends_the_interface_around_the_launcher(tmp_path: Path) -> None:
    complete, _ = make_runs(tmp_path)
    launcher = Launcher(0)

    @contextmanager
    def suspender() -> Generator[None]:
        launcher.events.append("suspend")
        try:
            yield
        finally:
            launcher.events.append("resume")

    async def case() -> None:
        app = make_app(tmp_path, launcher, suspender=suspender)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.query_one("#model").value = str(complete)
            await pilot.pause()
            await pilot.press("r")
            await pilot.pause()
            assert launcher.events == ["suspend", "run", "resume"]
            assert launcher.calls == [[sys.executable, "-m", "totbb", "live", "--model", str(complete)]]

    run(case())


def test_run_without_suspend_support_still_runs_the_command(tmp_path: Path) -> None:
    from textual.app import SuspendNotSupported

    complete, _ = make_runs(tmp_path)
    launcher = Launcher(0)

    def suspender() -> Any:
        raise SuspendNotSupported

    async def case() -> None:
        app = make_app(tmp_path, launcher, suspender=suspender)
        async with app.run_test(size=(120, 40), notifications=True) as pilot:
            await pilot.pause()
            app.query_one("#model").value = str(complete)
            await pilot.pause()
            await pilot.press("r")
            await pilot.pause()
            assert launcher.calls == [[sys.executable, "-m", "totbb", "live", "--model", str(complete)]]
            assert toasts(app) == ["exited with 0"]

    run(case())


def test_a_failing_run_is_reported_with_the_error_style(tmp_path: Path) -> None:
    complete, _ = make_runs(tmp_path)

    async def case() -> None:
        app = make_app(tmp_path, Launcher(3))
        async with app.run_test(size=(120, 40), notifications=True) as pilot:
            await pilot.pause()
            app.query_one("#model").value = str(complete)
            await pilot.pause()
            await pilot.press("r")
            await pilot.pause()

            assert toasts(app) == ["exited with 3"]
            # Textual keeps a toast's severity only in this class.
            assert "-error" in app.query("Toast").first().classes

    run(case())


# h. copy and help ------------------------------------------------------------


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
            assert app.clipboard == displayed
            assert "copied" in toasts(app)

    run(case())


def test_help_runs_the_commands_help_with_its_argv() -> None:
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> SimpleNamespace:
        calls.append(argv)
        assert kwargs["timeout"] == 30.0
        return SimpleNamespace(stdout="usage: totbb live ...\n", stderr="", returncode=0)

    assert tui.command_help("live", runner=fake_run) == "usage: totbb live ..."
    assert calls == [[sys.executable, "-m", "totbb", "live", "--help"]]


def test_help_shows_the_commands_own_text(tmp_path: Path) -> None:
    make_runs(tmp_path)
    asked: list[str] = []

    def fetch(command: str) -> str:
        asked.append(command)
        return "usage: totbb live ..."

    async def case() -> None:
        app = make_app(tmp_path, help_fetcher=fetch)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("h")
            await pilot.pause()
            assert asked == ["live"]
            assert "usage: totbb live" in str(app.screen.query_one("#help-text").render())
            await pilot.press("escape")
            await pilot.pause()
            assert app.screen is app.screen_stack[0]

    run(case())


def test_help_timeout_is_reported_in_one_line() -> None:
    assert tui.command_help("live", timeout=0.01) == "live --help timed out after 0.01s"


# i. layout -------------------------------------------------------------------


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


# j. without Textual, and quitting cleanly ------------------------------------


def test_without_textual_it_prints_one_line_and_exits_2() -> None:
    script = (
        "import sys\nsys.modules['textual'] = None\nfrom totbb.__main__ import main\nraise SystemExit(main(['tui']))\n"
    )
    result = run_python(script)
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


# k. the launcher stays light ------------------------------------------------


def test_importing_the_launcher_loads_neither_torch_nor_cv2() -> None:
    script = (
        "import sys\nimport totbb.interface.tui\nprint([name for name in ('torch', 'cv2') if name in sys.modules])\n"
    )
    result = run_python(script)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_overview_lists_tui_without_importing_it() -> None:
    script = (
        "import sys\n"
        "from totbb.__main__ import main\n"
        "assert main([]) == 0\n"
        "heavy = [name for name in ('textual', 'cv2', 'torch', 'totbb.interface.tui') if name in sys.modules]\n"
        "print('heavy', heavy)\n"
    )
    result = run_python(script)
    assert result.returncode == 0, result.stderr
    assert "heavy []" in result.stdout
    assert "tui" in result.stdout
