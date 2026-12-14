#!/usr/bin/env python3
"""Generate the method documents in ``docs/method/`` from a Jupyter notebook.

The notebook is the source. Each Markdown cell names the document it belongs to in
``metadata.doc``, and a document is its cells in notebook order. The only content
transformation is the link target: the Markdown files live in ``docs/method/`` and the
notebook lives in ``notebooks/``, so a relative target has two spellings and this module
converts between them on the way out and on the way in.

Standard library only, so the exporter runs in the ordinary project environment.

Usage::

    python scripts/export_method_docs.py            # rewrite docs/method/
    python scripts/export_method_docs.py --check    # write nothing, exit 1 on drift

Exit codes: 0 success, 1 ``--check`` found a difference, 2 the notebook is refused.

Refused: a Markdown cell without ``metadata.doc`` that sits inside a document, a
document whose cells are not contiguous, two documents with the same stem, a code cell
with outputs, and a notebook that is not nbformat 4. Markdown cells without ``doc``
before the first document and after the last one are front and trailing matter and are
not exported. A refusal writes nothing: every document is rendered and every target
converted before the first file is touched, and each file is written to a temporary
name in the same folder and renamed over the old one.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

DEFAULT_NOTEBOOK = Path("notebooks") / "01-method.ipynb"
DEFAULT_OUT = Path("docs") / "method"

SAME_FOLDER = "../docs/method/"
ONE_UP = "../docs/"
UP_TWO = "../../"

_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:")
_LINK = re.compile(r"\]\(([^)\n]*)\)")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


class ExportError(Exception):
    """A notebook or a link target the exporter refuses."""


def project_root() -> Path:
    """Return the folder holding pyproject.toml, searching up from this script."""
    start = Path(__file__).resolve().parent
    for folder in (start, *start.parents):
        if (folder / "pyproject.toml").is_file():
            return folder
    raise ExportError(f"no pyproject.toml above {start}")


# --- link targets ---------------------------------------------------------


def _split_fragment(target: str) -> tuple[str, str, str]:
    path, separator, fragment = target.partition("#")
    return path, separator, fragment


def to_notebook_target(target: str) -> str:
    """Convert a Markdown-file target such as ``03-data-cleaning.md`` to notebook spelling."""
    path, separator, fragment = _split_fragment(target)
    if not path or _SCHEME.match(path):
        return target
    if path.startswith(UP_TWO):
        rest = path[len(UP_TWO) :]
        if not rest:
            raise ExportError(f"target {target!r} has no path after {UP_TWO!r}")
        converted = "../" + rest
    elif path.startswith("../"):
        rest = path[len("../") :]
        if not rest:
            raise ExportError(f"target {target!r} has no path after '../'")
        converted = ONE_UP + rest
    elif path.endswith(".md") and "/" not in path:
        converted = SAME_FOLDER + path
    else:
        raise ExportError(
            f"target {target!r} is not one of the three forms: a .md file in the same folder, "
            "'../...' one level up, or '../../...' two levels up"
        )
    return converted + separator + fragment


def to_markdown_target(target: str) -> str:
    """Convert a notebook target such as ``../docs/method/03-data-cleaning.md`` back."""
    path, separator, fragment = _split_fragment(target)
    if not path or _SCHEME.match(path):
        return target
    if path.startswith(SAME_FOLDER) and len(path) > len(SAME_FOLDER):
        converted = path[len(SAME_FOLDER) :]
    elif path.startswith(ONE_UP) and len(path) > len(ONE_UP):
        converted = "../" + path[len(ONE_UP) :]
    elif path.startswith("../scripts/") and len(path) > len("../scripts/"):
        converted = UP_TWO + path[len("../") :]
    else:
        raise ExportError(
            f"target {target!r} is not a notebook target: expected {SAME_FOLDER}<file>, "
            f"{ONE_UP}<file> or ../scripts/<file>"
        )
    return converted + separator + fragment


def find_targets(text: str) -> list[str]:
    """Return every ``](target)`` target in text, code spans and fences included."""
    return [match.group(1) for match in _LINK.finditer(text)]


def _split_fenced(text: str) -> list[tuple[str, bool]]:
    """Split text into prose and fenced-code pieces, keeping every line."""
    parts: list[tuple[str, bool]] = []
    buffer: list[str] = []
    fence: str | None = None
    for line in text.splitlines(keepends=True):
        match = _FENCE.match(line)
        if fence is None and match is not None:
            if buffer:
                parts.append(("".join(buffer), False))
                buffer = []
            fence = match.group(1)[0]
            buffer.append(line)
        elif fence is not None:
            buffer.append(line)
            if match is not None and match.group(1)[0] == fence and not match.group(2).strip():
                parts.append(("".join(buffer), True))
                buffer = []
                fence = None
        else:
            buffer.append(line)
    if buffer:
        parts.append(("".join(buffer), fence is not None))
    return parts


def _split_code_spans(text: str) -> list[tuple[str, bool]]:
    """Split prose into ordinary text and inline code spans."""
    parts: list[tuple[str, bool]] = []
    buffer: list[str] = []
    index = 0
    while index < len(text):
        if text[index] != "`":
            buffer.append(text[index])
            index += 1
            continue
        end_of_run = index
        while end_of_run < len(text) and text[end_of_run] == "`":
            end_of_run += 1
        run = text[index:end_of_run]
        closing = text.find(run, end_of_run)
        if closing == -1:
            buffer.append(run)
            index = end_of_run
            continue
        if buffer:
            parts.append(("".join(buffer), False))
            buffer = []
        parts.append((text[index : closing + len(run)], True))
        index = closing + len(run)
    if buffer:
        parts.append(("".join(buffer), False))
    return parts


def _rewrite(text: str, convert: Callable[[str], str]) -> str:
    def replace(match: re.Match[str]) -> str:
        return "](" + convert(match.group(1)) + ")"

    rewritten: list[str] = []
    for fenced, is_code in _split_fenced(text):
        if is_code:
            rewritten.append(fenced)
            continue
        for piece, is_span in _split_code_spans(fenced):
            rewritten.append(piece if is_span else _LINK.sub(replace, piece))
    return "".join(rewritten)


def markdown_to_notebook(text: str) -> str:
    """Convert every real link target in Markdown-file spelling to notebook spelling."""
    return _rewrite(text, to_notebook_target)


def notebook_to_markdown(text: str) -> str:
    """Convert every real link target in notebook spelling to Markdown-file spelling."""
    return _rewrite(text, to_markdown_target)


# --- the notebook ---------------------------------------------------------


def _cell_source(cell: dict[str, object]) -> str:
    source = cell.get("source", "")
    if isinstance(source, str):
        return source
    if isinstance(source, list):
        return "".join(str(line) for line in source)
    raise ExportError(f"cell {cell.get('id', '?')}: source is neither a string nor a list")


def _cell_id(cell: dict[str, object], index: int) -> str:
    identifier = cell.get("id")
    return str(identifier) if identifier else f"index {index}"


def load_notebook(notebook: Path) -> dict[str, object]:
    """Read and minimally validate a notebook, refusing anything that is not nbformat 4."""
    try:
        text = notebook.read_text(encoding="utf-8")
    except OSError as exc:
        raise ExportError(f"cannot read {notebook}: {exc}") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ExportError(f"{notebook} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ExportError(f"{notebook} is not a notebook object")
    if payload.get("nbformat") != 4:
        raise ExportError(f"{notebook}: nbformat is {payload.get('nbformat')!r}, expected 4")
    if not isinstance(payload.get("cells"), list):
        raise ExportError(f"{notebook}: cells is not a list")
    return payload


def _documents(payload: dict[str, object], notebook: Path) -> list[tuple[str, list[tuple[str, str]]]]:
    """Group the notebook's cells into contiguous documents, in notebook order."""
    cells = payload["cells"]
    assert isinstance(cells, list)
    runs: list[tuple[str, list[tuple[str, str]]]] = []
    stems: dict[str, str] = {}
    pending: list[str] = []
    for index, raw in enumerate(cells):
        if not isinstance(raw, dict):
            raise ExportError(f"{notebook}: cell {index} is not an object")
        cell = raw
        identifier = _cell_id(cell, index)
        kind = cell.get("cell_type")
        if kind == "code":
            outputs = cell.get("outputs")
            if outputs:
                raise ExportError(f"cell {identifier}: code cell has outputs; clear them and save again")
            continue
        if kind != "markdown":
            continue
        metadata = cell.get("metadata")
        doc = metadata.get("doc") if isinstance(metadata, dict) else None
        if not isinstance(doc, str) or not doc:
            if not runs:
                continue  # front matter before the first document, such as the notebook's own note
            pending.append(identifier)
            continue
        if pending:
            raise ExportError(f"cell {pending[0]}: markdown cell has no metadata.doc and sits between documents")
        stem = Path(doc).stem
        if not stem:
            raise ExportError(f"cell {identifier}: metadata.doc {doc!r} has no file stem")
        if stem in stems and stems[stem] != doc:
            raise ExportError(f"cell {identifier}: documents {stems[stem]!r} and {doc!r} have the same stem {stem!r}")
        stems[stem] = doc
        text = _cell_source(cell).rstrip("\n")
        if runs and runs[-1][0] == doc:
            runs[-1][1].append((identifier, text))
        elif any(name == doc for name, _ in runs):
            raise ExportError(f"cell {identifier}: document {doc!r} is not contiguous; its cells must be adjacent")
        else:
            runs.append((doc, [(identifier, text)]))
    return runs


def _banner(notebook: Path) -> str:
    root = project_root()
    try:
        shown = notebook.resolve().relative_to(root)
    except ValueError:
        shown = Path(notebook.parent.name) / notebook.name
    return f"<!-- Generated from {shown.as_posix()}. Edit the notebook, not this file. -->\n\n"


def _render(notebook: Path, runs: list[tuple[str, list[tuple[str, str]]]]) -> list[tuple[str, str]]:
    rendered: list[tuple[str, str]] = []
    for doc, cells in runs:
        parts: list[str] = []
        for identifier, text in cells:
            try:
                converted = notebook_to_markdown(text)
            except ExportError as exc:
                raise ExportError(f"cell {identifier}: {exc}") from exc
            parts.append(converted.rstrip("\n"))
        body = "\n\n".join(parts)
        rendered.append((Path(doc).stem, _banner(notebook) + body + "\n"))
    return rendered


def _prepare(notebook: Path) -> list[tuple[str, str]]:
    return _render(notebook, _documents(load_notebook(notebook), notebook))


# --- entry points ---------------------------------------------------------


def export_docs(notebook: Path, out_dir: Path) -> list[Path]:
    """Write ``<stem>.md`` for each document and return the paths, in notebook order."""
    notebook = Path(notebook)
    out_dir = Path(out_dir)
    rendered = _prepare(notebook)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for stem, text in rendered:
        target = out_dir / f"{stem}.md"
        descriptor, temporary = tempfile.mkstemp(dir=out_dir, prefix=f".{stem}.", suffix=".tmp")
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
            os.chmod(temporary, 0o644)
            os.replace(temporary, target)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary)
            raise
        written.append(target)
    return written


def check_docs(notebook: Path, out_dir: Path) -> list[str]:
    """Return one line per difference between the notebook and ``out_dir``."""
    out_dir = Path(out_dir)
    rendered = _prepare(notebook)
    owned = {f"{stem}.md" for stem, _ in rendered}
    differs: list[str] = []
    unreadable: list[str] = []
    missing: list[str] = []
    for stem, text in rendered:
        path = out_dir / f"{stem}.md"
        if not path.is_file():
            missing.append(f"missing: {path}")
            continue
        try:
            content = path.read_bytes()
        except OSError:
            unreadable.append(f"unreadable: {path}")
            continue
        if content != text.encode("utf-8"):
            differs.append(f"differs: {path}")
    unowned: list[str] = []
    if out_dir.is_dir():
        for path in sorted(out_dir.glob("*.md")):
            if path.name not in owned:
                unowned.append(f"unowned: {path}")
    return differs + unreadable + unowned + missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="write nothing and exit 1 on any difference")
    parser.add_argument("--notebook", type=Path, default=None, help=f"default: {DEFAULT_NOTEBOOK}")
    parser.add_argument("--out", type=Path, default=None, help=f"default: {DEFAULT_OUT}")
    arguments = parser.parse_args(argv)
    root = project_root()
    notebook = arguments.notebook if arguments.notebook is not None else root / DEFAULT_NOTEBOOK
    out_dir = arguments.out if arguments.out is not None else root / DEFAULT_OUT
    try:
        if arguments.check:
            problems = check_docs(notebook, out_dir)
            if problems:
                for problem in problems:
                    print(problem, file=sys.stderr)
                return 1
            return 0
        written = export_docs(notebook, out_dir)
    except ExportError as exc:
        print(f"export_method_docs: {exc}", file=sys.stderr)
        return 2
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
