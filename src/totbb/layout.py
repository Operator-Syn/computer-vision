"""Where run output may be written.

`runs/` holds one folder per experiment, and every result directory sits one level inside an
experiment folder: `runs/<experiment>/cv-<name>` for a cross-validation configuration and
`runs/single-split/<name>` for a single run. A result directory written straight into `runs/`
is what turned that folder into 84 flat entries across eight experiments, and a convention
that lives only in script defaults does not stop it: `--out runs/cv-x` still worked.

So the rule is enforced where the output path is accepted. It is deliberately narrow. Only a
path whose parent, or which itself, is a folder named `runs` is refused, so scratch folders,
temporary test directories and any other location are untouched, and the check needs no
configuration. A different root is a different project's layout, and that project is free to
choose its own.
"""

from __future__ import annotations

from pathlib import Path

RUNS_DIRNAME = "runs"


class LayoutError(ValueError):
    """An output path would put a result directory directly inside `runs/`."""


def require_experiment_folder(out: str | Path) -> Path:
    """Return `out` unchanged, or raise `LayoutError` if it breaks the layout.

    Args:
        out: the directory a run or a cross-validation will write into.

    Returns:
        The same path as a `Path`.

    Raises:
        LayoutError: if `out` is the `runs` folder itself, or sits directly inside one. The
            message names the shape to use instead.
    """
    path = Path(out)
    if path.name == RUNS_DIRNAME or path.parent.name == RUNS_DIRNAME:
        raise LayoutError(
            f"{path} would put results directly inside {RUNS_DIRNAME}/. Write inside an experiment "
            f"folder instead: {RUNS_DIRNAME}/<experiment>/cv-<name> for a cross-validation "
            f"configuration, {RUNS_DIRNAME}/single-split/<name> for a single run."
        )
    return path
