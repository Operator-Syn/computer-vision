"""Tests for the record export, on a synthetic `runs/` tree.

The exporter must move exactly four record names, keep relative paths, stay
inside the folder it was told is the tree, and be safe to run twice.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest


ROOT = Path(__file__).resolve().parents[2]
assert (ROOT / "pyproject.toml").is_file(), f"project root not found at {ROOT}"


def _load(name: str) -> ModuleType:
    """Load a script from scripts/ by path; scripts/ is not a package."""
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


er = _load("export_records")


def touch(path: Path, text: str = "{}") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def build_runs(root: Path) -> Path:
    runs = root / "runs"
    touch(runs / "a" / "run.json", '{"a": 1}')
    touch(runs / "a" / "cv.json", '{"a": 2}')
    touch(runs / "b" / "curve.json", '{"b": 3}')
    touch(runs / "b" / "fingerprint.json", '{"b": 4}')
    touch(runs / "a" / "model.pt", "weights")
    touch(runs / "a" / "notes.txt", "text")
    touch(runs / "b" / "run.json.old", "old")
    return runs


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    build_runs(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_copies_only_the_four_names_and_keeps_relative_paths(tree: Path) -> None:
    result = er.export("runs", "results")
    assert result is not None
    assert result.copied == 4
    assert (tree / "results/a/run.json").read_text() == '{"a": 1}'
    assert (tree / "results/a/cv.json").read_text() == '{"a": 2}'
    assert (tree / "results/b/curve.json").read_text() == '{"b": 3}'
    assert (tree / "results/b/fingerprint.json").read_text() == '{"b": 4}'
    copied = sorted(str(path.relative_to(tree / "results")) for path in (tree / "results").rglob("*") if path.is_file())
    assert copied == ["a/cv.json", "a/run.json", "b/curve.json", "b/fingerprint.json"]
    assert result.copied_bytes == sum(len(path.read_bytes()) for path in (tree / "results").rglob("*.json"))


def test_never_copies_the_weights_or_any_other_name(tree: Path) -> None:
    assert er.export("runs", "results") is not None
    names = {path.name for path in (tree / "results").rglob("*")}
    assert "model.pt" not in names
    assert "notes.txt" not in names
    assert "run.json.old" not in names


def test_second_run_copies_nothing_new(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert er.main(["--runs", "runs", "--out", "results"]) == 0
    first = capsys.readouterr().out
    assert "4 files copied" in first

    assert er.main(["--runs", "runs", "--out", "results"]) == 0
    second = capsys.readouterr().out
    assert "0 files copied" in second


def test_dry_run_copies_nothing_and_lists_the_files(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert er.main(["--runs", "runs", "--out", "results", "--dry-run"]) == 0
    output = capsys.readouterr().out
    for name in ["a/run.json", "a/cv.json", "b/curve.json", "b/fingerprint.json"]:
        assert name in output
    assert not (tree / "results").exists()


def test_refuses_a_runs_folder_outside_the_working_tree(tree: Path, tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-runs"
    touch(outside / "a" / "run.json")
    assert er.main(["--runs", str(outside), "--out", "results"]) == 2
    assert not (tree / "results").exists()


def test_refuses_an_out_folder_outside_the_working_tree(tree: Path, tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-results"
    assert er.main(["--runs", "runs", "--out", str(outside)]) == 2
    assert not outside.exists()


def test_refuses_a_dotdot_out_folder(tree: Path) -> None:
    assert er.main(["--runs", "runs", "--out", "../escape"]) == 2


def test_an_unwritable_output_folder_exits_2_with_one_line(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    if os.geteuid() == 0:
        pytest.skip("root can write into a folder with mode 0o500")
    out = tree / "results"
    out.mkdir()
    out.chmod(0o500)

    try:
        assert er.main(["--runs", "runs", "--out", "results"]) == 2
        captured = capsys.readouterr()
    finally:
        out.chmod(0o700)

    lines = captured.err.strip().splitlines()
    assert len(lines) == 1
    assert "results" in lines[0]
    assert "Permission denied" in lines[0]
    assert list(out.iterdir()) == []


def test_a_failed_copy_leaves_no_partial_file(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_copyfile(source: str, target: str) -> None:
        Path(target).write_text("half a record")
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(er.shutil, "copyfile", failing_copyfile)

    with pytest.raises(OSError):
        er.export("runs", "results")

    assert not list((tree / "results").rglob("*.json"))
    assert not list((tree / "results").rglob("*.part"))


def test_does_not_follow_a_symlink_outside_runs(tree: Path, tmp_path: Path) -> None:
    secret = touch(tmp_path.parent / "secret-run.json", '{"secret": 1}')
    link = tree / "runs" / "a" / "run.json"
    link.unlink()
    os.symlink(secret, link)

    assert er.export("runs", "results") is not None
    assert not (tree / "results" / "a" / "run.json").exists()


def _write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_a_record_holding_the_working_tree_root_is_copied_as_a_relative_path(tree: Path) -> None:
    root = str(tree.resolve())
    text = f'{{"base": "{root}/runs/single-split/final", "note": "caf\u00e9"}}\n'
    _write_bytes(tree / "runs" / "c" / "curve.json", text.encode())

    er.export("runs", "results")

    target = tree / "results" / "c" / "curve.json"
    expected = '{"base": "runs/single-split/final", "note": "caf\u00e9"}\n'.encode()
    assert target.read_bytes() == expected
    assert root.encode() not in target.read_bytes()


def test_a_record_without_the_working_tree_root_is_copied_byte_for_byte(tree: Path) -> None:
    root = str(tree.resolve())
    raw = f'{{"base": "{root}-sibling/runs/x", "note": "no prefix here"}}\n'.encode()
    _write_bytes(tree / "runs" / "c" / "run.json", raw)

    er.export("runs", "results")

    assert (tree / "results" / "c" / "run.json").read_bytes() == raw


def test_a_second_run_copies_nothing_after_the_rewrite(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = str(tree.resolve())
    _write_bytes(tree / "runs" / "c" / "run.json", f'{{"base": "{root}/runs/single-split/final"}}\n'.encode())

    assert er.main(["--runs", "runs", "--out", "results"]) == 0
    assert "5 files copied" in capsys.readouterr().out
    target = tree / "results" / "c" / "run.json"
    after_first = target.read_bytes()

    assert er.main(["--runs", "runs", "--out", "results"]) == 0
    assert "0 files copied" in capsys.readouterr().out
    assert target.read_bytes() == after_first


def test_a_record_that_is_not_valid_utf8_is_refused_and_writes_nothing(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_bytes(tree / "runs" / "a" / "cv.json", b'{"pose": "\xff"}\n')

    assert er.main(["--runs", "runs", "--out", "results"]) == 2

    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1
    assert "cv.json" in lines[0]
    assert not (tree / "results").exists()


def test_a_foreign_absolute_path_is_kept_and_reported_in_one_warning(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = b'{"base": "/home/someone/else/runs/final"}\n'
    users = b'{"base": "/Users/someone/project/runs/final"}\n'
    _write_bytes(tree / "runs" / "a" / "cv.json", home)
    _write_bytes(tree / "runs" / "b" / "curve.json", users)

    assert er.main(["--runs", "runs", "--out", "results"]) == 0

    captured = capsys.readouterr()
    assert (tree / "results" / "a" / "cv.json").read_bytes() == home
    assert (tree / "results" / "b" / "curve.json").read_bytes() == users
    lines = captured.err.strip().splitlines()
    assert len(lines) == 1
    assert "warning" in lines[0]
    assert "2" in lines[0]
    assert "a/cv.json" in lines[0]
