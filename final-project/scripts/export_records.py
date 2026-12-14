"""Copy the small run records out of the git-ignored runs/ tree into the repository.

Only four file names are records worth keeping: `run.json`, `cv.json`,
`curve.json` and `fingerprint.json`. Model weights and every other file stay
behind. The copy keeps relative paths, refuses any path outside the working tree
and the two folders it was given, does not follow symlinks, and can be run twice
without copying anything the second time. A record's text has the working-tree
prefix rewritten to a relative path before it is written; a record that still names
an absolute home path afterwards is copied unchanged and reported in one warning.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

ALLOWED_NAMES = frozenset({"run.json", "cv.json", "curve.json", "fingerprint.json"})


@dataclass(frozen=True)
class ExportResult:
    copied: int
    copied_bytes: int
    skipped: int
    would_copy: list[str] = field(default_factory=list)
    would_bytes: int = 0
    absolute: list[str] = field(default_factory=list)


class RefusedPath(Exception):
    """A folder or file resolves outside the tree the export may touch."""


def _within(path: Path, folder: Path) -> bool:
    return path == folder or folder in path.parents


def _resolve_folder(path: str, base: Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not _within(resolved, base):
        raise RefusedPath(f"{path} resolves outside {base}")
    return resolved


def _records(runs: Path, out: Path) -> Iterator[tuple[Path, Path]]:
    """Yield (source, target) for every allowed record, never leaving `runs`."""
    for dirpath, dirnames, filenames in os.walk(runs, followlinks=False):
        directory = Path(dirpath)
        # A directory symlink could lead outside runs/; do not descend into one.
        dirnames[:] = sorted(name for name in dirnames if not (directory / name).is_symlink())
        for name in sorted(filenames):
            if name not in ALLOWED_NAMES:
                continue
            source = directory / name
            if source.is_symlink():
                continue
            resolved = source.resolve()
            if not _within(resolved, runs):
                raise RefusedPath(f"{source} resolves outside {runs}")
            target = out / resolved.relative_to(runs)
            if not _within(target.resolve(), out):
                raise RefusedPath(f"{target} resolves outside {out}")
            yield resolved, target


def _record_bytes(source: Path, base: Path) -> bytes:
    """Read one record and rewrite the working-tree prefix out of its text.

    A record may hold an absolute path to the folder the command was run from,
    because a run was once given that path as an argument. The prefix is removed
    so the published record names a relative path. The rewrite is done on the
    decoded text and every other byte is written back unchanged; a file that is
    not valid UTF-8 is refused rather than copied raw.
    """
    try:
        text = source.read_bytes().decode("utf-8")
    except UnicodeDecodeError as error:
        raise RefusedPath(f"{source} is not valid UTF-8: {error}") from error
    return text.replace(f"{base}/", "").encode("utf-8")


def _copy_record(source: Path, target: Path, data: bytes) -> None:
    """Write one record through a temporary file, so a failed copy leaves no partial target.

    The raw copy goes to a hidden temporary file beside the target, the rewritten
    bytes replace it when they differ, and the file is renamed into place only
    after it is complete. A failure deletes the temporary file and re-raises an
    OSError whose `filename` is the target the reader expects, not the temporary
    name.
    """
    temporary: str | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".part")
        os.close(handle)
        shutil.copyfile(source, temporary)
        if Path(temporary).read_bytes() != data:
            Path(temporary).write_bytes(data)
        # mkstemp creates the file readable by its owner only; a record copied into
        # the repository should read like any other file.
        os.chmod(temporary, 0o644)
        os.replace(temporary, target)
    except OSError as error:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
        raise OSError(error.errno or 0, error.strerror or str(error), str(target)) from error


def export(runs: str, out: str, dry_run: bool = False) -> ExportResult:
    """Copy the allowed records from `runs` to `out`, or report what would be copied."""
    base = Path.cwd().resolve()
    runs_folder = _resolve_folder(runs, base)
    out_folder = _resolve_folder(out, base)
    if not runs_folder.is_dir():
        raise RefusedPath(f"{runs} is not a folder")

    copied = 0
    copied_bytes = 0
    skipped = 0
    would_copy: list[str] = []
    would_bytes = 0
    absolute: list[str] = []

    for source, target in _records(runs_folder, out_folder):
        data = _record_bytes(source, base)
        relative = str(target.relative_to(out_folder))
        # A path under another home directory is not the working tree's prefix, so the
        # rewrite leaves it alone. Report it once after the copy and let the reader decide.
        if b"/home/" in data or b"/Users/" in data:
            absolute.append(relative)
        if target.is_file() and target.read_bytes() == data:
            skipped += 1
            continue
        would_copy.append(relative)
        would_bytes += len(data)
        if dry_run:
            continue
        _copy_record(source, target, data)
        copied += 1
        copied_bytes += len(data)

    return ExportResult(
        copied=copied,
        copied_bytes=copied_bytes,
        skipped=skipped,
        would_copy=would_copy,
        would_bytes=would_bytes,
        absolute=absolute,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs", help="folder that holds the run records")
    parser.add_argument("--out", default="results", help="folder that receives the records")
    parser.add_argument("--dry-run", action="store_true", help="list what would be copied and copy nothing")
    args = parser.parse_args(argv)

    try:
        result = export(args.runs, args.out, dry_run=args.dry_run)
    except RefusedPath as error:
        print(f"export_records: refused: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        path = error.filename or args.out
        print(f"export_records: cannot copy to {path}: {error.strerror or error}", file=sys.stderr)
        return 2

    if args.dry_run:
        for relative in result.would_copy:
            print(relative)
        print(f"would copy {len(result.would_copy)} files, {result.would_bytes} bytes")
        return 0

    print(f"{result.copied} files copied, {result.copied_bytes} bytes; {result.skipped} already up to date")
    if result.absolute:
        first = result.absolute[0]
        print(
            f"export_records: warning: {len(result.absolute)} records still hold an absolute home path, "
            f"the first is {first}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
