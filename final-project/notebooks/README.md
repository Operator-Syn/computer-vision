# Notebooks

`01-method.ipynb` is the source of the twelve Markdown files in `docs/method/`. Edit the notebook, never those files.

The notebook uses its own environment, `.venv-notebooks/`, so it does not touch the locked CPU environment in `.venv/`.

## First time

```bash
UV_PROJECT_ENVIRONMENT=.venv-notebooks uv sync --frozen --no-default-groups --group notebooks --no-install-project
```

Register the git filter once per clone, so a notebook is stripped of outputs when it is committed and the diff of a notebook shows its cells. Run it from the project root: the relative interpreter path is resolved against the folder you run it from.

```bash
NBSTRIPOUT_PYTHON=.venv-notebooks/bin/python python scripts/setup_notebook_filters.py
```

The filter keeps the explicit cell ids. With the interpreter above it also needs no `nbstripout` in `.venv/`.

## Launch

```bash
UV_PROJECT_ENVIRONMENT=.venv-notebooks uv run --no-sync jupyter lab --notebook-dir=notebooks
```

## Edit a document

1. Open `01-method.ipynb` and edit the cell that holds the text. Each document is its cells in notebook order; a `## ` heading starts a new cell. Leave the `metadata.doc` of a cell alone: it names the file the cell belongs to.
2. Save the notebook.
3. Run the last two cells, or run `python scripts/export_method_docs.py` from the project root.
4. Commit the notebook and the changed Markdown files together.

Links are written in notebook spelling (`../docs/method/04-pipeline.md`, `../docs/course/02-progress.md`, `../scripts/make_figures.py`); the exporter rewrites them for `docs/method/`. Fenced code, tables and maths are copied as written.

## Check

```bash
python scripts/export_method_docs.py --check
```

Exit 0 means every file in `docs/method/` equals what the notebook produces. Exit 1 names each file that differs, each file in `docs/method/` that no cell owns, and each document the notebook has but the folder lacks. Exit 2 means the notebook was refused (a cell without `metadata.doc` between documents, a document split into two runs, two documents with one stem, a code cell with outputs, or not nbformat 4).

## Mermaid

JupyterLab 4.1 or later draws ```` ```mermaid ```` blocks in Markdown cells; earlier versions show the source. The `notebooks` dependency group requires that version.
