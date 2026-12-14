"""Tests for the notebook filter registration in ``scripts/setup_notebook_filters.py``.

Every test builds a throwaway git repository whose project is a subfolder,
``<repo>/proj/``, mirroring this repository's layout. The filter is driven through a
small executable stub interpreter and a stub ``nbstripout`` package, because the
shared ``.venv`` has no notebook dependencies: the stub drops outputs and execution
counts while keeping cell ids, like the real ``--keep-id`` clean filter.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
assert (ROOT / "pyproject.toml").is_file(), f"project root not found at {ROOT}"

SETUP = ROOT / "scripts" / "setup_notebook_filters.py"
WRAPPER = ROOT / "scripts" / "nbstripout_safe.py"

CELL_IDS = ["cell-markdown", "cell-code"]

STUB_PACKAGE = '''"""Stand-in for nbstripout: strip outputs, keep ids."""

import json
import sys


def _strip(payload):
    for cell in payload.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return payload


def main():
    arguments = sys.argv[1:]
    if "--version" in arguments:
        print("nbstripout stub")
        return 0
    paths = [argument for argument in arguments if not argument.startswith("-")]
    if not paths:
        payload = json.load(sys.stdin)
        json.dump(_strip(payload), sys.stdout, indent=1)
        sys.stdout.write("\\n")
        return None
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(_strip(payload), handle, indent=1)
            handle.write("\\n")
    return None
'''

NOTEBOOK = {
    "cells": [
        {
            "cell_type": "markdown",
            "id": CELL_IDS[0],
            "metadata": {},
            "source": ["# Demo\n"],
        },
        {
            "cell_type": "code",
            "id": CELL_IDS[1],
            "metadata": {},
            "execution_count": 7,
            "outputs": [{"output_type": "stream", "name": "stdout", "text": ["hello\n"]}],
            "source": ["print('hello')\n"],
        },
    ],
    "metadata": {},
    "nbformat": 4,
    "nbformat_minor": 5,
}


def _git_environment() -> dict[str, str]:
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    environment.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    return environment


def _git(repo: Path, *arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments],
        cwd=repo,
        env=_git_environment(),
        capture_output=True,
        text=True,
        check=check,
    )


def _write_notebook(project: Path) -> Path:
    path = project / "example.ipynb"
    path.write_text(json.dumps(NOTEBOOK, indent=1) + "\n", encoding="utf-8")
    return path


def _setup(project: Path, cwd: Path, interpreter: str) -> subprocess.CompletedProcess[str]:
    environment = _git_environment()
    environment["NBSTRIPOUT_PYTHON"] = interpreter
    return subprocess.run(
        [sys.executable, str(project / "scripts" / "setup_notebook_filters.py")],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def _config(repo: Path, key: str) -> str:
    result = _git(repo, "config", "--local", "--get", key, check=False)
    return result.stdout.strip()


def _paths(value: str) -> list[str]:
    return shlex.split(value)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A repository with the project one level down and a working stub interpreter."""
    if os.name != "posix":
        pytest.skip("the executable stub interpreter is a POSIX shell script")

    repo = tmp_path / "repo"
    project = repo / "proj"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(SETUP, scripts / "setup_notebook_filters.py")
    shutil.copy2(WRAPPER, scripts / "nbstripout_safe.py")
    (project / ".gitattributes").write_text("*.ipynb filter=nbstripout\n*.ipynb diff=ipynb\n", encoding="utf-8")

    package = tmp_path / "stub-package" / "nbstripout"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "_nbstripout.py").write_text(STUB_PACKAGE, encoding="utf-8")

    interpreter = project / ".venv-notebooks" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text(
        f'#!/bin/sh\nPYTHONPATH={shlex.quote(str(package.parent))} exec {shlex.quote(sys.executable)} "$@"\n',
        encoding="utf-8",
    )
    interpreter.chmod(0o755)

    repo.mkdir(exist_ok=True)
    _git(repo, "init", "--quiet", "-b", "main")
    _git(repo, "config", "user.name", "Notebook Filter Tests")
    _git(repo, "config", "user.email", "notebook-filter@example.invalid")
    _git(repo, "add", "proj/.gitattributes", "proj/scripts")
    _git(repo, "commit", "--quiet", "-m", "project")
    return project


def test_setup_from_project_root_with_a_relative_interpreter(project: Path) -> None:
    result = _setup(project, project, ".venv-notebooks/bin/python")
    assert result.returncode == 0, result.stderr

    for key in ("filter.nbstripout.clean", "diff.ipynb.textconv"):
        parts = _paths(_config(project, key))
        assert os.path.isabs(parts[0]), f"{key}: interpreter is not absolute: {parts[0]}"
        assert os.path.isabs(parts[1]), f"{key}: wrapper is not absolute: {parts[1]}"
        assert Path(parts[1]) == project / "scripts" / "nbstripout_safe.py"


def test_setup_from_the_repository_top_level_with_an_absolute_interpreter(project: Path) -> None:
    interpreter = project / ".venv-notebooks" / "bin" / "python"
    result = _setup(project, project.parent, str(interpreter))
    assert result.returncode == 0, result.stderr

    parts = _paths(_config(project, "filter.nbstripout.clean"))
    assert Path(parts[0]) == interpreter
    assert Path(parts[1]) == project / "scripts" / "nbstripout_safe.py"


def test_setup_registers_cat_as_the_smudge_command(project: Path) -> None:
    result = _setup(project, project, ".venv-notebooks/bin/python")
    assert result.returncode == 0, result.stderr

    assert _config(project, "filter.nbstripout.smudge") == "cat"
    assert _config(project, "filter.nbstripout.required") == "true"


def test_setup_registers_keep_id_for_the_clean_filter_and_the_diff_driver(project: Path) -> None:
    result = _setup(project, project, ".venv-notebooks/bin/python")
    assert result.returncode == 0, result.stderr

    assert "--keep-id" in shlex.split(_config(project, "filter.nbstripout.clean"))
    assert "--keep-id" in shlex.split(_config(project, "diff.ipynb.textconv"))


def test_missing_git_exits_non_zero_without_a_traceback(project: Path, tmp_path: Path) -> None:
    environment = _git_environment()
    environment["NBSTRIPOUT_PYTHON"] = ".venv-notebooks/bin/python"
    environment["PATH"] = str(tmp_path / "empty")
    result = subprocess.run(
        [sys.executable, str(project / "scripts" / "setup_notebook_filters.py")],
        cwd=project,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert "git" in result.stderr


def test_staged_notebook_has_no_outputs_and_keeps_cell_ids(project: Path) -> None:
    _write_notebook(project)
    result = _setup(project, project, ".venv-notebooks/bin/python")
    assert result.returncode == 0, result.stderr

    added = _git(project, "add", "example.ipynb", check=False)
    assert added.returncode == 0, added.stderr

    staged = _git(project, "show", f":{project.name}/example.ipynb")
    payload = json.loads(staged.stdout)
    assert [cell["id"] for cell in payload["cells"]] == CELL_IDS
    code = payload["cells"][1]
    assert code["outputs"] == []
    assert code["execution_count"] is None


def test_checkout_restores_a_notebook_through_the_filter(project: Path) -> None:
    notebook = _write_notebook(project)
    result = _setup(project, project, ".venv-notebooks/bin/python")
    assert result.returncode == 0, result.stderr

    _git(project, "add", "example.ipynb")
    _git(project, "commit", "--quiet", "-m", "notebook")

    away = _git(project, "checkout", "--quiet", "-b", "without-notebook", "HEAD~1", check=False)
    assert away.returncode == 0, away.stderr
    assert not notebook.exists()

    back = _git(project, "checkout", "--quiet", "main", check=False)
    assert back.returncode == 0, back.stderr
    assert notebook.is_file()


def test_missing_wrapper_exits_non_zero_and_names_the_path(project: Path) -> None:
    (project / "scripts" / "nbstripout_safe.py").unlink()
    result = _setup(project, project, ".venv-notebooks/bin/python")
    assert result.returncode != 0
    assert "scripts/nbstripout_safe.py" in result.stderr


def test_missing_interpreter_exits_non_zero_and_names_the_path(project: Path) -> None:
    result = _setup(project, project, ".venv-notebooks/bin/python-missing")
    assert result.returncode != 0
    assert "python-missing" in result.stderr
