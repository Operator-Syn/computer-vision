#!/usr/bin/env python3
"""Register the notebook git filter in this clone.

Run once per clone, after ``uv sync``::

    uv run python scripts/setup_notebook_filters.py

Attribute rules live in the committed ``.gitattributes``, so they need no step here.
What cannot be committed is the filter *command*, which git stores in ``.git/config``
— hence this script. It is Python rather than shell so that one file works on Linux,
macOS and Windows, and it names the project interpreter explicitly instead of relying
on whatever ``python3`` happens to be on PATH.

Idempotent: rerunning it rewrites the same values, so it is safe after moving the
checkout or switching interpreters.

Why not ``nbstripout --install``: that bakes one machine's absolute interpreter path
into the config and leaves every clone with different behaviour.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

CLEAN_FILTER = "nbstripout"
DIFF_DRIVER = "ipynb"
WRAPPER = Path("scripts") / "nbstripout_safe.py"


def project_root() -> Path:
    """Return the project folder: the one holding ``scripts/``.

    The git top level can be a parent of the project, so it is not used. Git itself
    still resolves the repository from any folder inside it.
    """
    return Path(__file__).resolve().parent.parent


def check_repository(root: Path) -> None:
    """Fail before touching config when the project is not inside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SystemExit(f"error: git is not installed or not on PATH ({exc})") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise SystemExit(f"error: {root} is not inside a git checkout ({detail})")


def venv_python(root: Path) -> Path | None:
    """Locate the project's interpreter, covering both virtualenv layouts.

    uv creates ``.venv/bin/python`` on POSIX and ``.venv/Scripts/python.exe`` on
    Windows; checking for the file itself keeps the caller free of platform tests.
    """
    for candidate in (
        root / ".venv" / "Scripts" / "python.exe",  # Windows
        root / ".venv" / "bin" / "python",  # Linux, macOS
    ):
        if candidate.exists():
            return candidate
    return None


def choose_interpreter(root: Path) -> Path:
    """NBSTRIPOUT_PYTHON wins, then the project venv, then the running interpreter.

    The result is absolute because git runs filter commands from the repository top
    level, where a path relative to the user's shell no longer resolves. It is made
    absolute with ``abspath`` and deliberately not resolved: a virtualenv's ``python``
    is a symlink to the system interpreter, and resolving it drops the environment's
    packages.
    """
    override = os.environ.get("NBSTRIPOUT_PYTHON")
    if override:
        candidate = Path(os.path.abspath(override))
        if not candidate.exists():
            raise SystemExit(f"error: NBSTRIPOUT_PYTHON does not exist: {candidate}")
        return candidate

    candidate = venv_python(root)
    if candidate:
        return Path(os.path.abspath(candidate))

    print(
        "warning: no .venv found; registering the filter against "
        f"{sys.executable}. Run 'uv sync' and rerun this script to use the project one.",
        file=sys.stderr,
    )
    return Path(os.path.abspath(sys.executable))


def command_value(interpreter: Path, script: Path, *extra: str) -> str:
    """Build a filter command git can run on any platform.

    Paths are quoted because both ``C:\\Program Files\\...`` and a checkout under a
    directory with spaces are ordinary; forward slashes are used for the same reason
    git prefers them in config values.
    """
    parts = [f'"{interpreter}"', f'"{script}"', *extra]
    return " ".join(parts).replace("\\", "/")


def check_nbstripout(interpreter: Path, script: Path) -> None:
    """Fail before touching config if the interpreter cannot run the wrapper."""
    result = subprocess.run(
        [str(interpreter), str(script), "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise SystemExit(f"error: {interpreter} cannot run the wrapper ({detail}); run 'uv sync' first")


def main() -> int:
    root = project_root()
    check_repository(root)
    script = root / WRAPPER
    if not script.is_file():
        raise SystemExit(f"error: {script} is missing; copy the wrapper into scripts/")

    interpreter = choose_interpreter(root)
    check_nbstripout(interpreter, script)

    # --keep-id: this repository's notebook cells carry explicit ids that the exporter's
    # tests and the document source depend on; nbstripout otherwise renumbers them.
    settings = {
        f"filter.{CLEAN_FILTER}.clean": command_value(interpreter, script, "--keep-id"),
        # cat passes content through unchanged: a required filter needs a smudge
        # command, or checking out the notebook fails and leaves the file missing.
        f"filter.{CLEAN_FILTER}.smudge": "cat",
        f"filter.{CLEAN_FILTER}.required": "true",
        f"diff.{DIFF_DRIVER}.textconv": command_value(interpreter, script, "--quiet", "-t", "--keep-id"),
    }
    for key, value in settings.items():
        subprocess.run(["git", "config", "--local", key, value], cwd=root, check=True)

    # Without the attribute rule the filter is never consulted, and git commits
    # unstripped notebooks without complaining.
    attributes = subprocess.run(
        ["git", "check-attr", "filter", "--", "*.ipynb"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    if f"filter: {CLEAN_FILTER}" not in attributes:
        print(
            "warning: .gitattributes does not set '*.ipynb filter=nbstripout'; "
            "copy templates/gitattributes into the repository root",
            file=sys.stderr,
        )

    print(f"Registered notebook filter for {root}", file=sys.stderr)
    print(f"  interpreter: {interpreter}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
