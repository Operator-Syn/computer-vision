"""The interactive terminal interface: pick a command, fill its options, run it.

`python -m totbb tui` opens one screen. The left column lists every command from
`totbb.__main__` with the same one-line description; the right side shows the
selected command's description and, for `live` and `demo replay`, a form of its
real options. The panel at the bottom always shows the exact shell command Run
would execute, rebuilt on every keystroke and shell-quoted. Run hands the
terminal to the command (`App.suspend()`), waits for it to exit, and reports the
exit code; Copy puts the displayed command on the clipboard.

The interface is a launcher and a command builder, never a re-implementation:
it maps the form to argv, shows the equivalent `uv run` line, and runs
`[sys.executable, "-m", "totbb", ...]`. Textual is imported only by this module,
never by `python -m totbb`; without it the command prints one line and exits 2.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

try:
    import textual as _textual
except ImportError:
    _textual = None

from ..__main__ import CAVEAT, COMMANDS

if TYPE_CHECKING:
    from textual.app import App

MISSING_TEXTUAL = "the interface needs Textual; install it with uv sync --group tui"
PROJECT_TITLE = "Think Outside the Bounding Box"
PROJECT_SUBTITLE = "pick a command, fill it in, run it"

NO_MODEL = "none"
NO_RUN = ""
DEFAULT_DEVICE = "/dev/video0"
DEFAULT_SMOOTH = 5
DEFAULT_MIN_CONFIDENCE = 0.8
DEFAULT_SETTLE = 25
DEFAULT_MANIFEST = "captures/manifest.csv"
DEFAULT_COUNT = 24
DEFAULT_FPS = 3.0
DEFAULT_DEMO_SMOOTH = 1
RUN_FOLDER_PLACEHOLDER = "<run folder>"
# The commands' own rules; kept in step with the parsers and with
# `BackgroundModel`'s `settle_frames` minimum (importing the camera module
# would load OpenCV at start).
MIN_SETTLE = 3

LIVE_FIELDS = (
    "device",
    "model",
    "smooth",
    "min_confidence",
    "mirror",
    "settle",
    "log",
    "log_path",
    "auto_exposure",
)
DEMO_FIELDS = ("run_dir", "manifest", "count", "fps", "demo_smooth", "window", "record")
FIELD_IDS = (*LIVE_FIELDS, *DEMO_FIELDS, "extra")


@dataclass
class FormState:
    """Everything the form can hold; one screen, one state."""

    command: str = "live"
    device: str = DEFAULT_DEVICE
    model: str = NO_MODEL
    smooth: str = str(DEFAULT_SMOOTH)
    min_confidence: str = str(DEFAULT_MIN_CONFIDENCE)
    mirror: bool = True
    settle: str = str(DEFAULT_SETTLE)
    log: bool = False
    log_path: str = ""
    auto_exposure: bool = False
    run_dir: str = ""
    manifest: str = DEFAULT_MANIFEST
    count: str = str(DEFAULT_COUNT)
    fps: str = str(DEFAULT_FPS)
    demo_smooth: str = str(DEFAULT_DEMO_SMOOTH)
    window: bool = True
    record: str = ""
    extra: str = ""
    invalid: dict[str, str] = field(default_factory=dict, repr=False, compare=False)


def _as_int(value: str) -> int | None:
    try:
        return int(value.strip())
    except ValueError:
        return None


def _as_float(value: str) -> float | None:
    try:
        return float(value.strip())
    except ValueError:
        return None


def _whole(value: str, minimum: int = 1) -> bool:
    number = _as_int(value)
    return number is not None and number >= minimum


def _differs(value: str, default: float) -> bool:
    number = _as_float(value)
    return number is None or number != float(default)


def _extra_args(text: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _has_model(path: str | Path) -> bool:
    folder = Path(path)
    return (folder / "run.json").is_file() and (folder / "model.pt").is_file()


def find_runs(root: Path | str) -> list[str]:
    """Run folders under `root` (two levels, `runs/<split>/<run>/`) that hold a model."""
    base = Path(root)
    if not base.is_dir():
        return []
    return [str(folder) for folder in sorted(base.glob("*/*")) if _has_model(folder)]


def find_devices(root: Path | str = Path("/dev")) -> list[str]:
    """Camera device nodes that exist on this machine."""
    return [str(path) for path in sorted(Path(root).glob("video*"))]


def default_log_path(now: datetime | None = None) -> str:
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return f"logs/live-{stamp}.csv"


def resolved_log_path(state: FormState, home: Path | None = None) -> str:
    """The live log path with `~` expanded; the check, the line and the argv all use it."""
    raw = state.log_path.strip()
    if home is not None and (raw == "~" or raw.startswith("~/")):
        return str(home / raw[2:]) if raw != "~" else str(home)
    return str(Path(raw).expanduser())


def command_args(state: FormState, home: Path | None = None) -> list[str]:
    """The argv after `-m totbb`, exactly as the command's argparse expects it."""
    if state.command == "live":
        args = ["live"]
        if state.device != DEFAULT_DEVICE:
            args += ["--device", state.device]
        if _differs(state.settle, DEFAULT_SETTLE):
            args += ["--settle", state.settle.strip()]
        if not state.mirror:
            args.append("--no-mirror")
        if state.model != NO_MODEL:
            args += ["--model", state.model]
            if _differs(state.smooth, DEFAULT_SMOOTH):
                args += ["--smooth", state.smooth.strip()]
            if _differs(state.min_confidence, DEFAULT_MIN_CONFIDENCE):
                args += ["--min-confidence", state.min_confidence.strip()]
            if state.log and state.log_path.strip():
                args += ["--log", resolved_log_path(state, home=home)]
        if state.auto_exposure:
            args.append("--auto-exposure")
        return args
    if state.command == "demo":
        args = ["demo", "replay"]
        if state.run_dir:
            args += ["--run-dir", state.run_dir]
        if state.manifest.strip() != DEFAULT_MANIFEST:
            args += ["--manifest", state.manifest.strip()]
        if _differs(state.count, DEFAULT_COUNT):
            args += ["--count", state.count.strip()]
        if _differs(state.fps, DEFAULT_FPS):
            args += ["--fps", state.fps.strip()]
        if _differs(state.demo_smooth, DEFAULT_DEMO_SMOOTH):
            args += ["--smooth", state.demo_smooth.strip()]
        if state.record.strip():
            args += ["--record", state.record.strip()]
        if not state.window:
            args.append("--no-window")
        return args
    extra = _extra_args(state.extra.strip())
    return [state.command, *extra] if extra else [state.command]


def render_command(state: FormState, home: Path | None = None) -> str:
    """The shell line the owner would type, quoted for the display only."""
    if state.command == "demo" and not state.run_dir:
        return f"uv run python -m totbb demo replay --run-dir {RUN_FOLDER_PLACEHOLDER}"
    return "uv run python -m totbb " + shlex.join(command_args(state, home=home))


def build_argv(state: FormState, python: str | None = None, home: Path | None = None) -> list[str]:
    """The real argv: this interpreter, already inside the right environment."""
    return [python or sys.executable, "-m", "totbb", *command_args(state, home=home)]


def validation_errors(state: FormState, home: Path | None = None) -> dict[str, str]:
    """The commands' own rules, checked before Run is enabled."""
    errors: dict[str, str] = {}
    if state.command == "live":
        if not _whole(state.settle, MIN_SETTLE):
            errors["settle"] = f"settle must be a whole number, {MIN_SETTLE} or more"
        if state.model != NO_MODEL:
            if not _has_model(state.model):
                errors["model"] = "model folder needs run.json and model.pt"
            if not _whole(state.smooth):
                errors["smooth"] = "smooth must be a whole number, 1 or more"
            cutoff = _as_float(state.min_confidence)
            if cutoff is None or not 0.0 <= cutoff <= 1.0:
                errors["min_confidence"] = "min confidence must be a number from 0 to 1"
            if state.log:
                if not state.log_path.strip():
                    errors["log_path"] = "a log needs a path"
                elif Path(resolved_log_path(state, home=home)).exists():
                    errors["log_path"] = "that file exists; the command never overwrites a log"
        elif state.log:
            errors["log"] = "a log needs a model"
    elif state.command == "demo":
        if not state.run_dir or not _has_model(state.run_dir):
            errors["run_dir"] = "choose a run folder with run.json and model.pt"
        if not _whole(state.count):
            errors["count"] = "count must be a whole number, 1 or more"
        fps = _as_float(state.fps)
        if fps is None or fps <= 0:
            errors["fps"] = "fps must be a number above zero"
        if not _whole(state.demo_smooth):
            errors["demo_smooth"] = "smooth must be a whole number, 1 or more"
    else:
        try:
            shlex.split(state.extra)
        except ValueError:
            errors["extra"] = "unbalanced quote in the extra arguments"
    return errors


def command_help(command: str, timeout: float = 30.0, runner: Callable[..., Any] | None = None) -> str:
    """The command's own `--help`, fetched by running it."""
    run = runner or subprocess.run
    try:
        done = run(
            [sys.executable, "-m", "totbb", command, "--help"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"{command} --help timed out after {timeout:g}s"
    text = done.stdout.strip() or done.stderr.strip()
    return text or f"{command} --help printed nothing"


def run_in_terminal(argv: list[str]) -> int:
    """Default launcher: inherits the terminal, so the camera window works."""
    return subprocess.run(argv, check=False).returncode


def _define_app() -> type[App[None]]:
    """Build the UI class with Textual's names, imported only when the UI is used."""
    from textual import events
    from textual.app import App, ComposeResult, SuspendNotSupported
    from textual.binding import Binding, BindingType
    from textual.containers import Horizontal, Vertical, VerticalScroll
    from textual.screen import ModalScreen
    from textual.widgets import Button, Footer, Header, Input, Label, ListItem, ListView, Select, Static, Switch

    class HelpScreen(ModalScreen[None]):
        """A scrolling modal with the command's real `--help` text."""

        BINDINGS: ClassVar[list[BindingType]] = [Binding("escape,q", "dismiss", "close")]

        def __init__(self, command: str, text: str) -> None:
            super().__init__()
            self.command = command
            self.text = text

        def compose(self) -> ComposeResult:
            with VerticalScroll(id="help-body"):
                yield Static(self.text, id="help-text", markup=False)
            yield Footer()

    class TuiApp(App[None]):
        """One screen: commands, options, the command line, the run button."""

        TITLE = PROJECT_TITLE
        SUB_TITLE = PROJECT_SUBTITLE
        CSS: ClassVar[str] = """
        Screen { layout: vertical; }
        Header { background: $primary; color: $text; }
        #body { height: 1fr; }
        #sidebar {
            width: 34;
            border: round $accent;
            padding: 0 1;
            margin-right: 1;
        }
        #filter { margin-bottom: 1; }
        #commands { height: 1fr; background: transparent; }
        #commands ListItem { padding: 0 1; height: auto; }
        #commands ListItem Label { width: 1fr; }
        #commands ListItem.-highlight { background: $primary; }
        #commands ListItem.-highlight Label { color: $text; }
        #right { width: 1fr; }
        #description { height: auto; padding: 0 1 1 1; }
        #form {
            height: 1fr;
            border: round $primary;
            padding: 0 1;
            background: $surface;
        }
        .field { height: auto; margin-bottom: 1; }
        .field-label { height: 1; color: $text-muted; }
        Input { border: tall $primary; }
        Select { height: 3; }
        SelectCurrent { border: tall $primary; }
        .field.-invalid Input, .field.-invalid SelectCurrent { border: tall $error; }
        .error { height: auto; color: $error; }
        .switch-line { height: 3; }
        .switch-label { width: 1fr; height: 3; content-align-vertical: middle; color: $text-muted; }
        #command-panel {
            height: auto;
            max-height: 11;
            border: round $accent;
            padding: 0 1;
            margin-top: 1;
            background: $panel;
        }
        #notice { height: auto; color: $warning; text-style: bold; }
        #command-line { height: auto; color: $accent; text-style: bold; }
        Screen.light-theme #notice, Screen.light-theme #command-line { color: #8a4b00; }
        #command-actions { height: 3; align-horizontal: right; }
        #run { min-width: 10; }
        HelpScreen { align: center middle; }
        #help-body {
            width: 80%;
            height: 80%;
            border: round $accent;
            padding: 1 2;
            background: $surface;
        }
        #help-text { height: auto; }
        """
        BINDINGS: ClassVar[list[BindingType]] = [
            Binding("r", "run_command", "Run"),
            Binding("c", "copy_command", "Copy command"),
            Binding("question_mark,h", "show_help", "Help"),
            Binding("d", "toggle_theme", "Light/dark"),
            Binding("q", "quit", "Quit"),
            Binding("slash", "focus_filter", "Filter"),
        ]

        def __init__(
            self,
            runs_root: Path,
            launcher: Callable[[list[str]], int] | None = None,
            devices: Sequence[str] | None = None,
            suspender: Callable[[], AbstractContextManager[None]] | None = None,
            help_fetcher: Callable[[str], str] | None = None,
        ) -> None:
            super().__init__()
            self.runs_root = runs_root
            self.launcher: Callable[[list[str]], int] = launcher or run_in_terminal
            self.device_choices = list(devices) if devices is not None else find_devices()
            if DEFAULT_DEVICE not in self.device_choices:
                self.device_choices = [DEFAULT_DEVICE, *self.device_choices]
            self.run_folders = find_runs(runs_root)
            self.state = FormState(
                command="live",
                run_dir=self.run_folders[0] if self.run_folders else NO_RUN,
            )
            self.filtered = list(COMMANDS)
            self.suspender = suspender
            self.help_fetcher = help_fetcher or command_help

        def format_title(self, title: str, sub_title: str) -> Any:
            from textual.content import Content

            return Content.assemble(
                Content(title).stylize("bold"),
                "  —  ",
                Content(sub_title),
            )

        def compose(self) -> ComposeResult:
            yield Header(show_clock=False)
            with Horizontal(id="body"):
                with Vertical(id="sidebar"):
                    yield Input(placeholder="filter: /", id="filter")
                    yield ListView(id="commands")
                with Vertical(id="right"):
                    yield Static(id="description")
                    with VerticalScroll(id="form"):
                        yield self._text_row(
                            "device",
                            "device",
                            Select(
                                [(name, name) for name in self.device_choices],
                                value=self.state.device,
                                allow_blank=False,
                                id="device",
                            ),
                        )
                        yield self._text_row(
                            "model",
                            "model",
                            Select(
                                [(NO_MODEL, NO_MODEL), *[(run, run) for run in self.run_folders]],
                                value=self.state.model,
                                allow_blank=False,
                                id="model",
                            ),
                        )
                        yield self._text_row(
                            "smooth",
                            "smooth",
                            Input(
                                self.state.smooth,
                                id="smooth",
                                type="integer",
                            ),
                        )
                        yield self._text_row(
                            "min_confidence",
                            "min confidence (below this the label says unsure)",
                            Input(self.state.min_confidence, id="min_confidence", type="number"),
                        )
                        yield self._switch_row(
                            "mirror",
                            "mirror (the preview is flipped horizontally)",
                            self.state.mirror,
                            "mirror",
                        )
                        yield self._text_row(
                            "settle",
                            "settle",
                            Input(
                                self.state.settle,
                                id="settle",
                                type="integer",
                            ),
                        )
                        yield self._switch_row("log", "log", self.state.log, "log")
                        yield self._text_row(
                            "log_path",
                            "log path",
                            Input(
                                self.state.log_path,
                                id="log_path",
                                placeholder="logs/live-YYYYmmdd-HHMMSS.csv",
                            ),
                        )
                        yield self._switch_row(
                            "auto_exposure",
                            "leave camera exposure alone",
                            self.state.auto_exposure,
                            "auto_exposure",
                        )
                        yield self._text_row(
                            "run_dir",
                            "run folder",
                            Select(
                                [(run, run) for run in self.run_folders] or [("no run folder found", NO_RUN)],
                                value=self.state.run_dir if self.state.run_dir in self.run_folders else NO_RUN,
                                allow_blank=bool(self.run_folders),
                                id="run_dir",
                            ),
                        )
                        yield self._text_row("manifest", "manifest", Input(self.state.manifest, id="manifest"))
                        yield self._text_row("count", "count", Input(self.state.count, id="count", type="integer"))
                        yield self._text_row("fps", "fps", Input(self.state.fps, id="fps", type="number"))
                        yield self._text_row(
                            "demo_smooth",
                            "smooth",
                            Input(
                                self.state.demo_smooth,
                                id="demo_smooth",
                                type="integer",
                            ),
                        )
                        yield self._switch_row("window", "show window", self.state.window, "window")
                        yield self._text_row(
                            "record",
                            "record path (optional)",
                            Input(
                                self.state.record,
                                id="record",
                                placeholder="records/demo/replay.mp4",
                            ),
                        )
                        yield self._text_row(
                            "extra",
                            "extra arguments",
                            Input(
                                self.state.extra,
                                id="extra",
                                placeholder="--help",
                            ),
                        )
                    with Vertical(id="command-panel"):
                        yield Static(CAVEAT, id="notice", markup=False)
                        yield Static("", id="command-line", markup=False)
                        with Horizontal(id="command-actions"):
                            yield Button("run", id="run", variant="primary")
            yield Footer()

        def _text_row(self, name: str, label: str, control: Any) -> Vertical:
            return Vertical(
                Label(label, classes="field-label"),
                control,
                Static("", id=f"error-{name}", classes="error"),
                id=f"row-{name}",
                classes="field",
            )

        def _switch_row(self, name: str, label: str, value: bool, switch_id: str) -> Vertical:
            return Vertical(
                Horizontal(
                    Label(label, classes="switch-label"),
                    Switch(value=value, id=switch_id),
                    classes="switch-line",
                ),
                Static("", id=f"error-{name}", classes="error"),
                id=f"row-{name}",
                classes="field",
            )

        async def on_mount(self) -> None:
            self.theme = "textual-dark"
            self._fit_sidebar(self.size.width)
            self._sync()
            await self._fill_list("")
            self.set_focus(self.query_one("#commands", ListView))

        def _fit_sidebar(self, width: int) -> None:
            self.query_one("#sidebar").styles.width = 30 if width < 100 else 40

        def on_resize(self, event: events.Resize) -> None:
            self._fit_sidebar(event.size.width)

        async def _fill_list(self, text: str) -> None:
            query = text.strip().lower()
            self.filtered = [
                name for name, description in COMMANDS.items() if query in name.lower() or query in description.lower()
            ]
            list_view = self.query_one("#commands", ListView)
            await list_view.clear()
            if self.filtered:
                await list_view.extend(
                    ListItem(
                        Label(f"[b]{name}[/b]\n[dim]{COMMANDS[name]}[/dim]", markup=True),
                        id=f"cmd-{name}",
                    )
                    for name in self.filtered
                )
                target = self.state.command if self.state.command in self.filtered else self.filtered[0]
                list_view.index = self.filtered.index(target)
                self.select_command(target)

        def select_command(self, name: str) -> None:
            if name not in COMMANDS:
                return
            self.state = replace(self.state, command=name)
            self._sync()

        def _sync(self) -> None:
            state = self.state
            description = self.query_one("#description", Static)
            description.update(f"[b]{state.command}[/b]\n{COMMANDS[state.command]}")
            active = set(LIVE_FIELDS) if state.command == "live" else set(DEMO_FIELDS)
            if state.command not in ("live", "demo"):
                active = {"extra"}
            for name in FIELD_IDS:
                row = self.query_one(f"#row-{name}")
                visible = name in active
                if name in ("smooth", "min_confidence"):
                    visible = state.command == "live" and state.model != NO_MODEL
                elif name == "log_path":
                    visible = state.command == "live" and state.log
                row.display = visible
            self.query_one("#notice", Static).display = state.command == "live" and state.model != NO_MODEL
            self._render_command()
            self._validate()

        def _render_command(self) -> None:
            self.query_one("#command-line", Static).update(render_command(self.state))

        def _validate(self) -> None:
            errors = validation_errors(self.state)
            self.state.invalid = errors
            for name in FIELD_IDS:
                reason = errors.get(name, "")
                self.query_one(f"#error-{name}", Static).update(reason)
                self.query_one(f"#error-{name}", Static).display = bool(reason)
                self.query_one(f"#row-{name}").set_class(name in errors, "-invalid")
            self.query_one("#run", Button).disabled = bool(errors)

        async def on_input_changed(self, event: Input.Changed) -> None:
            if event.input.id == "filter":
                await self._fill_list(event.value)
                return
            for name in FIELD_IDS:
                if event.input.id == name:
                    self.state = replace(self.state, **{name: event.value})
                    self._sync()
                    return

        def on_select_changed(self, event: Select.Changed) -> None:
            value = event.value
            if not isinstance(value, str):
                return
            if event.select.id in ("device", "model", "run_dir"):
                self.state = replace(self.state, **{str(event.select.id): value})
                self._sync()

        def on_switch_changed(self, event: Switch.Changed) -> None:
            for name in ("mirror", "log", "auto_exposure", "window"):
                if event.switch.id == name:
                    self.state = replace(self.state, **{name: bool(event.value)})
                    if name == "log" and event.value and not self.state.log_path:
                        self.state = replace(self.state, log_path=default_log_path())
                        self.query_one("#log_path", Input).value = self.state.log_path
                    self._sync()
                    return

        def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
            if event.item is not None and event.item.id:
                self.select_command(event.item.id.removeprefix("cmd-"))

        def on_list_view_selected(self, event: ListView.Selected) -> None:
            if event.item is not None and event.item.id:
                self.select_command(event.item.id.removeprefix("cmd-"))

        def action_focus_filter(self) -> None:
            self.set_focus(self.query_one("#filter", Input))

        def action_run_command(self) -> None:
            if validation_errors(self.state):
                return
            if self.state.command == "live" and self.state.log and self.state.log_path.strip():
                Path(resolved_log_path(self.state)).parent.mkdir(parents=True, exist_ok=True)
            argv = build_argv(self.state)
            try:
                with self.suspender() if self.suspender is not None else self.suspend():
                    code = self.launcher(argv)
            except SuspendNotSupported:
                code = self.launcher(argv)
            self._report(code)

        def _report(self, code: int) -> None:
            severity = "information" if code == 0 else "error"
            self.notify(f"exited with {code}", severity=severity, timeout=4)

        def action_copy_command(self) -> None:
            self.copy_to_clipboard(render_command(self.state))
            self.notify("copied", timeout=2)

        def action_show_help(self) -> None:
            self.push_screen(HelpScreen(self.state.command, self.help_fetcher(self.state.command)))

        def action_toggle_theme(self) -> None:
            light = self.theme != "textual-light"
            self.theme = "textual-light" if light else "textual-dark"
            self.screen.set_class(light, "light-theme")

    return TuiApp


_APP_CLASS: type[Any] | None = None


def app_class() -> type[Any]:
    """The UI class, built once when Textual is available."""
    global _APP_CLASS
    if _APP_CLASS is None:
        _APP_CLASS = _define_app()
    return _APP_CLASS


def make_app(
    runs_root: Path | str = Path("runs"),
    launcher: Callable[[list[str]], int] | None = None,
    devices: Sequence[str] | None = None,
    suspender: Callable[[], AbstractContextManager[None]] | None = None,
    help_fetcher: Callable[[str], str] | None = None,
) -> App[None]:
    """Build the app; tests pass a root under `tmp_path` and a fake launcher."""
    return cast(
        "App[None]",
        app_class()(
            runs_root=Path(runs_root),
            launcher=launcher,
            devices=devices,
            suspender=suspender,
            help_fetcher=help_fetcher,
        ),
    )


def main() -> int:
    if _textual is None:
        print(MISSING_TEXTUAL, file=sys.stderr)
        return 2
    make_app().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
