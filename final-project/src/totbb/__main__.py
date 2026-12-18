"""The package-level help: what exists, and how to run one thing.

`python -m totbb` prints every command with one line each, the commands I actually
use, the demo caveat, and the interactive launcher. `python -m totbb <command>
[args...]` forwards to that command's module as `__main__`, so each module keeps
its own `--help`. Nothing
here imports cv2, torch or another `totbb` module, so the overview is instant even
where the training dependencies are absent.

Usage:
    python -m totbb                    overview of every command
    python -m totbb help <command>     one command's own --help
    python -m totbb <command> [args]   run the command, e.g. live --smooth 3
"""

from __future__ import annotations

import runpy
import sys
from typing import Final

# Description is one line, read from each module's docstring or argparse description.
COMMANDS: Final[dict[str, str]] = {
    "adapt": "adaptation-cost sweep: score a model after N frames drawn from the held-out pool",
    "audit": "report what a split can support: effective sample size, baseline, noise floor",
    "classical": "1-nearest-neighbour pose recognition with hand-made shape descriptors",
    "clip": "record raw video takes for later extraction",
    "crossval": "group k-fold cross-validation of the fine-tuning recipe",
    "demo": "replay a saved run over its held-out frames, after proving they are held out",
    "extract": "extract labelled masks from recorded clips",
    "live": "live silhouette preview, optionally labelled by a saved run",
    "probe": "measure capture rate and segmentation headlessly",
    "public": "canonicalise the public silhouette dataset into masks and a manifest",
    "purge": "show what near-twin purging removes from the split",
    "train": "two-stage fine-tuning for silhouette pose classification",
    "tui": "interactive launcher: pick a command, fill its options, run it",
}

# The module each command runs as `__main__`. The areas import each other, so the
# path is spelled out here rather than derived.
MODULES: Final[dict[str, str]] = {
    "adapt": "totbb.training.adapt",
    "audit": "totbb.data.audit",
    "classical": "totbb.baselines.classical",
    "clip": "totbb.data.clip",
    "crossval": "totbb.training.crossval",
    "demo": "totbb.inference.demo",
    "extract": "totbb.data.extract",
    "live": "totbb.camera.live",
    "probe": "totbb.camera.probe",
    "public": "totbb.data.public",
    "purge": "totbb.data.purge",
    "train": "totbb.training.train",
    "tui": "totbb.interface.tui",
}

USAGE: Final = "usage: python -m totbb [command] [args...]"

USED: Final[tuple[str, ...]] = (
    "uv run python -m totbb live --model runs/single-split/final --smooth 3",
    "uv run python -m totbb demo replay --run-dir runs/single-split/final --manifest captures/manifest.csv \\",
    "  --count 48 --fps 1 --no-window --record docs/demo/replay.mp4",
    "uv run python -m totbb <command> --help      the options of one command",
)

CAVEAT: Final = "The live label is a demo, not a measured result."


def overview() -> str:
    """Return the full overview text, one command per line.

    Returns:
        The usage line, the command table, the commands I use, and the caveat.
    """
    width = max(len(name) for name in COMMANDS)
    lines = [USAGE, "", "Commands:"]
    lines += [f"  {name:<{width}}  {description}" for name, description in COMMANDS.items()]
    lines += ["", "Commands I use", *(f"  {line}" for line in USED), "", CAVEAT]
    return "\n".join(lines)


def _unknown(name: str) -> int:
    """Report an unknown command on stderr and return the failure status."""
    print(f"unknown command '{name}'; run python -m totbb to list them", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    """Print the overview, or forward to one command's own entry point.

    Args:
        argv: arguments without the program name; None means `sys.argv[1:]`.

    Returns:
        0 after the overview or a module that returned; the module's own exit
        status is raised as its `SystemExit`, untouched; 2 for an unknown command.

    Side effects:
        Writes to stdout (overview) or stderr (unknown command). For a known
        command, sets `sys.argv` to `["python -m <module>", *args]`, runs the
        module as `__main__`, and restores `sys.argv` afterwards.
    """
    args = list(sys.argv[1:] if argv is None else argv)

    if not args or args[0] in ("-h", "--help"):
        print(overview())
        return 0

    if args[0] == "help":
        if len(args) == 1:
            print(overview())
            return 0
        name, forwarded = args[1], ["--help"]
    else:
        name, forwarded = args[0], args[1:]

    if name not in COMMANDS:
        return _unknown(name)

    original = sys.argv
    sys.argv = [f"python -m {MODULES[name]}", *forwarded]
    try:
        runpy.run_module(MODULES[name], run_name="__main__", alter_sys=True)
    finally:
        sys.argv = original
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
