"""Tests for the method-document exporter and the notebook that is its source.

The exporter turns ``notebooks/01-method.ipynb`` into the twelve files in
``docs/method/``. These tests cover the one transformation it performs (link
targets), the committed bytes, the notebook's structure, every refusal, and
``--check`` on a copy of the tree.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
assert (ROOT / "pyproject.toml").is_file(), f"project root not found at {ROOT}"

NOTEBOOK = ROOT / "notebooks" / "01-method.ipynb"
METHOD = ROOT / "docs" / "method"
BANNER = "<!-- Generated from notebooks/01-method.ipynb. Edit the notebook, not this file. -->\n\n"
SCRIPT = ROOT / "scripts" / "export_method_docs.py"


def _load(name: str) -> ModuleType:
    """Load a script from scripts/ by path; scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


exp = _load("export_method_docs")

PIPELINE = "04-pipeline"
TRAINING = "05-training-process"


def _md(source: str, doc: str | None = PIPELINE, cell_id: str = "doc04-s01") -> dict[str, object]:
    metadata: dict[str, object] = {} if doc is None else {"doc": doc}
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": metadata,
        "source": source.splitlines(keepends=True),
    }


def _code(
    source: str,
    cell_id: str = "doc-code-1",
    outputs: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "cell_type": "code",
        "id": cell_id,
        "metadata": {},
        "execution_count": None,
        "outputs": outputs or [],
        "source": source.splitlines(keepends=True),
    }


def _write_notebook(
    path: Path,
    cells: list[dict[str, object]],
    *,
    nbformat: int = 4,
    nbformat_minor: int = 5,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python (totbb notebooks)",
                "language": "python",
                "name": "totbb-notebooks",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": nbformat,
        "nbformat_minor": nbformat_minor,
    }
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return path


def _cell_text(cell: dict[str, object]) -> str:
    source = cell["source"]
    if isinstance(source, str):
        return source
    assert isinstance(source, list)
    return "".join(str(line) for line in source)


def _read_notebook(path: Path = NOTEBOOK) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _docs_of(notebook: dict[str, object]) -> dict[str, list[dict[str, object]]]:
    docs: dict[str, list[dict[str, object]]] = {}
    for cell in notebook["cells"]:  # type: ignore[union-attr]
        assert isinstance(cell, dict)
        if cell.get("cell_type") != "markdown":
            continue
        doc = cell.get("metadata", {}).get("doc")  # type: ignore[union-attr]
        if doc:
            docs.setdefault(str(doc), []).append(cell)
    return docs


# --- 1. link conversion ---------------------------------------------------


@pytest.mark.parametrize(
    ("markdown_target", "notebook_target"),
    [
        ("02-data-acquisition.md", "../docs/method/02-data-acquisition.md"),
        ("02-data-acquisition.md#the-manifest", "../docs/method/02-data-acquisition.md#the-manifest"),
        ("../course/02-progress.md", "../docs/course/02-progress.md"),
        ("../course/02-progress.md#results", "../docs/course/02-progress.md#results"),
        ("../images/training-curve.png", "../docs/images/training-curve.png"),
        ("../../scripts/export_method_docs.py", "../scripts/export_method_docs.py"),
        ("../../scripts/lib/grid.sh", "../scripts/lib/grid.sh"),
    ],
)
def test_to_notebook_target_covers_each_form(markdown_target: str, notebook_target: str) -> None:
    assert exp.to_notebook_target(markdown_target) == notebook_target


@pytest.mark.parametrize(
    ("markdown_target", "notebook_target"),
    [
        ("02-data-acquisition.md", "../docs/method/02-data-acquisition.md"),
        ("02-data-acquisition.md#the-manifest", "../docs/method/02-data-acquisition.md#the-manifest"),
        ("../course/02-progress.md", "../docs/course/02-progress.md"),
        ("../images/training-curve.png", "../docs/images/training-curve.png"),
        ("../../scripts/export_method_docs.py", "../scripts/export_method_docs.py"),
        ("../../scripts/lib/grid.sh", "../scripts/lib/grid.sh"),
    ],
)
def test_to_markdown_target_is_the_inverse(markdown_target: str, notebook_target: str) -> None:
    assert exp.to_markdown_target(notebook_target) == markdown_target
    assert exp.to_notebook_target(exp.to_markdown_target(notebook_target)) == notebook_target


@pytest.mark.parametrize(
    "target",
    [
        "https://www.kaggle.com/api/v1/datasets/download/x",
        "http://example.org/a.md",
        "mailto:someone@example.org",
        "#how-they-relate",
    ],
)
def test_conversion_leaves_urls_and_anchors_alone(target: str) -> None:
    assert exp.to_notebook_target(target) == target
    assert exp.to_markdown_target(target) == target


@pytest.mark.parametrize("target", ["docs/course/02-progress.md", "/absolute/x.md", "x/y/z.md", "LICENSE"])
def test_target_outside_the_three_forms_is_an_error(target: str) -> None:
    with pytest.raises(exp.ExportError):
        exp.to_notebook_target(target)
    with pytest.raises(exp.ExportError):
        exp.to_markdown_target(target)


def test_rewrite_leaves_code_spans_fences_and_prose_alone() -> None:
    text = (
        "A [real link](../course/02-progress.md) in prose.\n"
        "A code span `[kept](02-data-acquisition.md)` is not a link.\n"
        "\n"
        "```markdown\n"
        "[also kept](02-data-acquisition.md)\n"
        "```\n"
        "\n"
        "A URL [kept](https://example.org/x.md) too.\n"
    )
    rewritten = exp.markdown_to_notebook(text)
    assert "](../docs/course/02-progress.md)" in rewritten
    assert "`[kept](02-data-acquisition.md)`" in rewritten
    assert "```markdown\n[also kept](02-data-acquisition.md)\n```" in rewritten
    assert "[kept](https://example.org/x.md)" in rewritten
    assert exp.notebook_to_markdown(rewritten) == text


def test_round_trip_on_every_target_in_the_real_notebook() -> None:
    docs = _docs_of(_read_notebook())
    notebook_targets: set[str] = set()
    for cells in docs.values():
        for cell in cells:
            for target in exp.find_targets(_cell_text(cell)):
                notebook_targets.add(target)
    assert notebook_targets, "the notebook has no link targets"
    for target in notebook_targets:
        if not (target.startswith("../docs/") or target.startswith("../scripts/")):
            continue
        markdown_target = exp.to_markdown_target(target)
        assert exp.to_notebook_target(markdown_target) == target

    markdown_targets: set[str] = set()
    for path in sorted(METHOD.glob("*.md")):
        markdown_targets.update(exp.find_targets(path.read_text(encoding="utf-8")))
    relative = {t for t in markdown_targets if not t.startswith(("http://", "https://", "mailto:", "#"))}
    assert relative
    for target in relative:
        assert exp.to_notebook_target(target) in notebook_targets


# --- 2. the committed bytes ----------------------------------------------


def test_real_notebook_exports_to_the_committed_files(tmp_path: Path) -> None:
    written = exp.export_docs(NOTEBOOK, tmp_path)
    committed = sorted(METHOD.glob("*.md"))
    assert [p.name for p in written] == [p.name for p in committed]
    assert sorted(p.name for p in tmp_path.iterdir()) == [p.name for p in committed]
    for path in committed:
        produced = tmp_path / path.name
        assert produced.read_bytes() == path.read_bytes(), path.name
        assert produced.read_bytes().startswith(BANNER.encode()), path.name


def test_a_document_is_banner_cells_and_one_final_newline(tmp_path: Path) -> None:
    notebook = _write_notebook(
        tmp_path / "notebooks" / "nb.ipynb",
        [
            _md("# Title\n\nOpening text.", PIPELINE, "doc04-s01"),
            _md("## A section\n\nMore text.", PIPELINE, "doc04-s02"),
        ],
    )
    written = exp.export_docs(notebook, tmp_path / "out")
    assert written == [tmp_path / "out" / "04-pipeline.md"]
    text = written[0].read_text(encoding="utf-8")
    banner = "<!-- Generated from notebooks/nb.ipynb. Edit the notebook, not this file. -->\n\n"
    assert text == banner + "# Title\n\nOpening text.\n\n## A section\n\nMore text.\n"


# --- 3. the notebook's structure -----------------------------------------


def test_real_notebook_is_nbformat_4_5_with_no_outputs() -> None:
    notebook = _read_notebook()
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] == 5
    for cell in notebook["cells"]:  # type: ignore[union-attr]
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_real_notebook_cell_ids_are_unique_and_deterministic() -> None:
    notebook = _read_notebook()
    ids = [cell["id"] for cell in notebook["cells"]]  # type: ignore[union-attr]
    assert len(ids) == len(set(ids))
    counters: dict[str, int] = {}
    for cell in notebook["cells"]:  # type: ignore[union-attr]
        doc = cell.get("metadata", {}).get("doc")
        if not doc:
            continue
        counters[str(doc)] = counters.get(str(doc), 0) + 1
        expected = f"doc{str(doc)[:2]}-s{counters[str(doc)]:02d}"
        assert cell["id"] == expected


def test_real_notebook_markdown_cells_all_belong_to_a_document() -> None:
    notebook = _read_notebook()
    cells = notebook["cells"]
    assert isinstance(cells, list)
    without_doc = [
        index
        for index, cell in enumerate(cells)
        if cell["cell_type"] == "markdown" and not cell.get("metadata", {}).get("doc")
    ]
    assert without_doc == [0, len(cells) - 3]
    assert "_method" in _cell_text(cells[0])
    assert "save" in _cell_text(cells[-3]).lower()
    for index, cell in enumerate(cells):
        if cell["cell_type"] == "markdown" and index not in without_doc:
            assert cell["metadata"]["doc"]


def test_real_notebook_documents_are_contiguous_and_in_file_name_order() -> None:
    notebook = _read_notebook()
    runs: list[str] = []
    for cell in notebook["cells"]:  # type: ignore[union-attr]
        doc = cell.get("metadata", {}).get("doc")
        if doc and (not runs or runs[-1] != doc):
            runs.append(str(doc))
    assert len(runs) == len(set(runs))
    expected = [p.stem for p in sorted(METHOD.glob("*.md"))]
    assert runs == expected


def test_real_notebook_ends_with_exactly_two_code_cells() -> None:
    notebook = _read_notebook()
    cells = notebook["cells"]
    assert [cell["cell_type"] for cell in cells[-2:]] == ["code", "code"]  # type: ignore[index]
    assert sum(1 for cell in cells if cell["cell_type"] == "code") == 2  # type: ignore[union-attr]
    setup = _cell_text(cells[-2])  # type: ignore[index]
    run = _cell_text(cells[-1])  # type: ignore[index]
    assert "pyproject.toml" in setup
    assert "sys.path" in setup
    assert "export_docs" in setup
    assert "NOTEBOOK" in setup and "OUTPUT" in setup
    assert "export_docs(" in run


def test_code_cells_are_settings_and_one_export_call() -> None:
    notebook = _read_notebook()
    cells = notebook["cells"]
    setup = _cell_text(cells[-2])  # type: ignore[index]
    run = _cell_text(cells[-1])  # type: ignore[index]
    assert "export_docs(" not in setup
    tree = ast.parse(run)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "export_docs"
    ]
    assert len(calls) == 1
    assert not any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree))


def test_real_notebook_has_the_one_mermaid_block() -> None:
    docs = _docs_of(_read_notebook())
    overview = "\n\n".join(_cell_text(cell) for cell in docs["01-method-overview"])
    assert overview.count("```mermaid") == 1
    total = sum(_cell_text(cell).count("```mermaid") for cells in docs.values() for cell in cells)
    assert total == 1


def test_every_notebook_relative_target_exists() -> None:
    docs = _docs_of(_read_notebook())
    seen = 0
    for cells in docs.values():
        for cell in cells:
            for target in exp.find_targets(_cell_text(cell)):
                if not (target.startswith("../docs/") or target.startswith("../scripts/")):
                    continue
                path = (NOTEBOOK.parent / target.split("#", 1)[0]).resolve()
                assert path.exists(), target
                seen += 1
    assert seen >= 20


# --- 4. refusals ----------------------------------------------------------


def _export_failure(tmp_path: Path, cells: list[dict[str, object]], *, nbformat: int = 4) -> str:
    notebook = _write_notebook(tmp_path / "nb.ipynb", cells, nbformat=nbformat)
    out = tmp_path / "out"
    with pytest.raises(exp.ExportError) as caught:
        exp.export_docs(notebook, out)
    assert not out.exists() or not list(out.iterdir())
    return str(caught.value)


def test_refuses_a_markdown_cell_without_doc_metadata_between_documents(tmp_path: Path) -> None:
    message = _export_failure(
        tmp_path,
        [
            _md("# Title", PIPELINE, "doc04-s01"),
            _md("## Loose", None, "doc04-s02"),
            _md("# Other", TRAINING, "doc05-s01"),
        ],
    )
    assert "doc04-s02" in message
    assert "metadata.doc" in message


def test_refuses_a_document_whose_cells_are_not_contiguous(tmp_path: Path) -> None:
    message = _export_failure(
        tmp_path,
        [
            _md("# A", PIPELINE, "doc04-s01"),
            _md("# B", TRAINING, "doc05-s01"),
            _md("## A again", PIPELINE, "doc04-s02"),
        ],
    )
    assert "contiguous" in message


def test_refuses_two_documents_with_the_same_stem(tmp_path: Path) -> None:
    message = _export_failure(
        tmp_path,
        [
            _md("# A", PIPELINE, "doc04-s01"),
            _md("# B", f"{PIPELINE}.md", "doc04-s02"),
        ],
    )
    assert "stem" in message


def test_refuses_a_code_cell_with_outputs(tmp_path: Path) -> None:
    message = _export_failure(
        tmp_path,
        [
            _md("# A", PIPELINE, "doc04-s01"),
            _code("print(1)", outputs=[{"output_type": "stream", "name": "stdout", "text": ["1\n"]}]),
        ],
    )
    assert "output" in message


def test_refuses_a_notebook_that_is_not_nbformat_4(tmp_path: Path) -> None:
    message = _export_failure(tmp_path, [_md("# A", PIPELINE, "doc04-s01")], nbformat=3)
    assert "nbformat" in message


def test_refuses_a_target_outside_the_three_forms_and_names_the_cell(tmp_path: Path) -> None:
    message = _export_failure(
        tmp_path,
        [_md("# A\n\n[bad](docs/course/02-progress.md)", PIPELINE, "doc04-s01")],
    )
    assert "doc04-s01" in message


def test_a_failed_export_leaves_every_old_file_untouched(tmp_path: Path) -> None:
    notebook = _write_notebook(
        tmp_path / "nb.ipynb",
        [
            _md("# A", PIPELINE, "doc04-s01"),
            _md("# B\n\n[bad](nope/x.md)", TRAINING, "doc05-s01"),
        ],
    )
    out = tmp_path / "out"
    out.mkdir()
    old = {"04-pipeline.md": b"old four\n", "05-training-process.md": b"old five\n"}
    for name, data in old.items():
        (out / name).write_bytes(data)
    with pytest.raises(exp.ExportError):
        exp.export_docs(notebook, out)
    assert sorted(p.name for p in out.iterdir()) == sorted(old)
    for name, data in old.items():
        assert (out / name).read_bytes() == data


def test_cli_refusal_exits_2_with_one_line_and_writes_nothing(tmp_path: Path) -> None:
    notebook = _write_notebook(
        tmp_path / "nb.ipynb",
        [
            _md("# A", PIPELINE, "doc04-s01"),
            _md("# Loose", None, "doc04-s02"),
            _md("# B", TRAINING, "doc05-s01"),
        ],
    )
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--notebook", str(notebook), "--out", str(out)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 2
    assert len(result.stderr.strip().splitlines()) == 1
    assert not out.exists()


# --- 5. --check -----------------------------------------------------------


def _copy_tree(tmp_path: Path) -> tuple[Path, Path]:
    notebook = tmp_path / "notebooks" / "01-method.ipynb"
    notebook.parent.mkdir(parents=True)
    shutil.copy2(NOTEBOOK, notebook)
    docs = tmp_path / "docs" / "method"
    shutil.copytree(METHOD, docs)
    return notebook, docs


def _check(notebook: Path, docs: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--check", "--notebook", str(notebook), "--out", str(docs)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def test_check_exits_0_on_the_real_tree() -> None:
    result = subprocess.run([sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr + result.stdout


def test_check_exits_1_after_a_markdown_file_is_edited_by_hand(tmp_path: Path) -> None:
    notebook, docs = _copy_tree(tmp_path)
    path = docs / "04-pipeline.md"
    path.write_bytes(path.read_bytes() + b"hand edit\n")
    result = _check(notebook, docs)
    assert result.returncode == 1
    assert "04-pipeline.md" in result.stderr + result.stdout


def test_check_exits_1_after_a_cell_is_edited_without_exporting(tmp_path: Path) -> None:
    notebook, docs = _copy_tree(tmp_path)
    payload = json.loads(notebook.read_text(encoding="utf-8"))
    for cell in payload["cells"]:
        if cell.get("metadata", {}).get("doc") == "04-pipeline":
            source = cell["source"]
            assert isinstance(source, list)
            source.append("Edited, not exported.\n")
            break
    else:
        raise AssertionError("no 04-pipeline cell")
    notebook.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    result = _check(notebook, docs)
    assert result.returncode == 1
    assert "04-pipeline.md" in result.stderr + result.stdout


def test_check_exits_1_for_an_unowned_markdown_file(tmp_path: Path) -> None:
    notebook, docs = _copy_tree(tmp_path)
    (docs / "13-unowned.md").write_text("# Extra\n", encoding="utf-8")
    result = _check(notebook, docs)
    assert result.returncode == 1
    assert "13-unowned.md" in result.stderr + result.stdout


def test_check_exits_1_for_a_document_the_folder_lacks(tmp_path: Path) -> None:
    notebook, docs = _copy_tree(tmp_path)
    (docs / "12-reading-the-figures.md").unlink()
    result = _check(notebook, docs)
    assert result.returncode == 1
    assert "12-reading-the-figures.md" in result.stderr + result.stdout


def test_check_exits_1_for_an_owned_file_it_cannot_read(tmp_path: Path) -> None:
    notebook, docs = _copy_tree(tmp_path)
    path = docs / "04-pipeline.md"
    path.chmod(0o000)
    if os.access(path, os.R_OK):
        pytest.skip("the process can read a 000 file, for example when running as root")
    result = _check(notebook, docs)
    assert result.returncode == 1
    assert f"unreadable: {path}" in result.stderr


def test_check_writes_nothing(tmp_path: Path) -> None:
    notebook, docs = _copy_tree(tmp_path)
    (docs / "04-pipeline.md").write_bytes(b"stale\n")
    before = {p.name: p.read_bytes() for p in docs.iterdir()}
    result = _check(notebook, docs)
    assert result.returncode == 1
    after = {p.name: p.read_bytes() for p in docs.iterdir()}
    assert after == before
