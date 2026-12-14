#!/usr/bin/env python3
"""Check a repository against the fine-tuning procedure, and fail when a step is missing.

A procedure that is only prose gets read and then not applied. This is the gate: it inspects a
project's trainer and its recorded runs, and exits non-zero if a capability the procedure requires
is absent, so "the procedure was followed" is a check result rather than an intention.

Usage::

    python check_sop_compliance.py /path/to/repo
    python check_sop_compliance.py /path/to/repo --json

Exit status: 0 when every check passes, 1 when anything is missing or unverifiable.

What it checks, and why each one is mechanised rather than trusted:

  capabilities   The training entry point exposes the trial grid's axes. A frozen constant is
                 an untested axis wearing a test's clothes.
  augmentation   The augmentation dose and an on/off switch are parameters, not module
                 constants, because on a small dataset the dose is the one available lever.
  record         A saved run states the recipe numerically: optimiser, augmentation dose,
                 per-stage learning rates. Formatted text cannot be re-read later.
  repeats        A seed list exists, so a recipe can be repeated and reported as a spread.
  baseline       An always-the-largest-class baseline is computed, so accuracy has a floor.
  once           The test set is scored behind a guard rather than opened at will.
  determinism    The seed is set, and deterministic kernels are NOT forced: identical runs differ
                 slightly, as ordinary training does, and determinism is only an opt-in switch.

Each check prints PASS, MISSING or UNKNOWN. UNKNOWN is deliberately not PASS: a check that
cannot see the code has not verified anything.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import re
import sys
from pathlib import Path

REQUIRED_CAPABILITIES = {
    "unfreeze": ("unfreeze_blocks", "unfreeze"),
    "optimizer": ("optimizer", "optim", "optimiser"),
    "learning_rate": ("stage2_lr", "lr", "learning_rate"),
    "epochs": ("stage2_epochs", "epochs"),
    "augmentation_toggle": ("augment", "use_augment", "augmentation"),
    "augmentation_dose": ("aug_", "augmentation_"),
    "pretrained_switch": ("pretrained", "from_pretrained"),
}

results: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str) -> None:
    results.append((status, name, detail))


def python_sources(repo: Path, name: str | None = None) -> list[Path]:
    """Every Python module under src/, at any depth below the package folder."""
    pattern = f"src/**/{name}" if name else "src/**/*.py"
    return sorted(repo.glob(pattern))


def load_trainer(repo: Path):
    """Import the trainer from the repo's src layout, or return None."""
    for candidate in python_sources(repo, "train.py"):
        relative = candidate.relative_to(repo / "src")
        package = ".".join(relative.with_suffix("").parts[:-1])
        sys.path.insert(0, str(repo / "src"))
        try:
            module = __import__(f"{package}.train", fromlist=["fine_tune"])
        except Exception as exc:  # an import error is a finding, not a crash
            record("UNKNOWN", "import trainer", f"{candidate} failed to import: {exc}")
            return None
        finally:
            sys.path.pop(0)
        return module
    record("UNKNOWN", "import trainer", "no src/<package>/train.py found")
    return None


def check_capabilities(trainer) -> None:
    """The entry point must expose the grid's axes, not bake them in."""
    entry = getattr(trainer, "fine_tune", None)
    if entry is None:
        record("MISSING", "capabilities", "no fine_tune entry point")
        return
    names = set(inspect.signature(entry).parameters)
    for label, prefixes in REQUIRED_CAPABILITIES.items():
        if any(any(n.startswith(p) for p in prefixes) for n in names):
            record("PASS", f"capability: {label}", "exposed on the entry point")
        else:
            record("MISSING", f"capability: {label}", f"none of {prefixes} in {sorted(names)}")


def check_augmentation_is_a_parameter(repo: Path) -> None:
    """A dose frozen in module constants cannot be swept."""
    sources = list(python_sources(repo, "augment.py"))
    if not sources:
        record("UNKNOWN", "augmentation module", "no src/*/augment.py found")
        return
    tree = ast.parse(sources[0].read_text())
    # Constants are fine; what matters is that the function takes them as arguments.
    functions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef,))]
    takes_ranges = [
        f for f in functions if any(a.arg.startswith(("max_", "aug_")) for a in f.args.args + f.args.kwonlyargs)
    ]
    if takes_ranges:
        record("PASS", "augmentation dose", f"passed as arguments by {takes_ranges[0].name}()")
    else:
        record("MISSING", "augmentation dose", "dose is a module constant, no function takes it")


def check_record(repo: Path) -> None:
    """A saved run must state the recipe numerically. Inspect the newest run there is."""
    runs = sorted(repo.rglob("run.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        record("UNKNOWN", "run record", "no run.json to inspect")
        return
    newest = runs[-1]
    data = json.loads(newest.read_text())
    recipe = data.get("recipe", {})
    wanted = {
        "optimizer": ("optimizer",),
        "augmentation": ("augment", "augmentation"),
        "stage2 lr": ("stage2",),
        "unfreeze depth": ("unfreeze_blocks", "unfreeze"),
    }
    for label, keys in wanted.items():
        if any(k in recipe for k in keys):
            record("PASS", f"record: {label}", f"present in {newest.relative_to(repo)}")
        else:
            record("MISSING", f"record: {label}", f"absent from recipe in {newest.relative_to(repo)}")


def check_repeats(repo: Path) -> None:
    """The procedure reports a spread, which needs more than one seed."""
    for candidate in sorted(python_sources(repo, "crossval.py")):
        tree = ast.parse(candidate.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and "seed" in {a.arg for a in node.args.args + node.args.kwonlyargs}:
                annotation = ast.unparse(node.args.args[0].annotation or ast.Constant(None)) if node.args.args else ""
                record("PASS", "repeats", f"{candidate.name}: {node.name}({annotation}...) takes seeds")
                return
    record("MISSING", "repeats", "no cross-validation entry point taking a seed list")


def check_baseline(repo: Path) -> None:
    """Accuracy needs a floor: always predict the largest class."""
    for path in python_sources(repo):
        text = path.read_text()
        if "largest_class_baseline" in text or "most common" in text.lower():
            record("PASS", "baseline", f"largest-class baseline in {path.name}")
            return
    record("MISSING", "baseline", "no largest-class baseline found in src")


def check_test_scored_once(repo: Path) -> None:
    """The held-out set must be evaluated from exactly one call site, or behind a counter.

    Two valid forms: a counter that refuses a second scoring, or a structure in
    which the test loader reaches the evaluation function once (this repository). Counting call
    sites accepts both, where grepping for a counter word accepted only the first.
    """
    for path in python_sources(repo, "train.py"):
        tree = ast.parse(path.read_text())
        uses = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and any(isinstance(a, ast.Name) and a.id == "test_loader" for a in node.args)
        ]
        text = path.read_text()
        counter = any(m in text for m in ("test_scored", "test_runs", "TEST_RUNS", "scored_once"))
        if counter:
            record("PASS", "test scored once", f"{path.name} guards with a counter")
            return
        if len(uses) == 1:
            line = uses[0].lineno
            record("PASS", "test scored once", f"{path.name}: one call site (line {line}), no counter needed")
            return
        if uses:
            record("MISSING", "test scored once", f"{path.name}: test_loader reaches evaluation {len(uses)} times")
            return
    record("MISSING", "test scored once", "no test_loader evaluation found to inspect")


def check_runs_layout(repo: Path) -> None:
    """`runs/` must hold only experiment folders, with every result one level inside one.

    A result directory sitting directly in `runs/`, or a loose file there, is the flat layout this
    check exists to catch. The folder is gitignored, so git cannot report it: only a check can.
    """
    runs = repo / "runs"
    if not runs.is_dir():
        record("UNKNOWN", "runs layout", "no runs/ folder to inspect")
        return
    stray = []
    for entry in sorted(runs.iterdir()):
        if entry.name.startswith("."):
            continue
        if not entry.is_file() and not entry.is_dir():
            continue
        if entry.is_file():
            stray.append(f"{entry.name} (a file at the top level)")
        elif any((entry / marker).exists() for marker in ("cv.json", "run.json", "model.pt")):
            stray.append(f"{entry.name} (a result written straight into runs/)")
    if stray:
        shown = ", ".join(stray[:4]) + (f" and {len(stray) - 4} more" if len(stray) > 4 else "")
        record("MISSING", "runs layout", f"{len(stray)} stray entries: {shown}")
    else:
        folders = sum(1 for e in runs.iterdir() if e.is_dir() and not e.name.startswith("."))
        record("PASS", "runs layout", f"{folders} experiment folders, nothing loose at the top level")


def check_layout_is_enforced(repo: Path) -> None:
    """The layout must be refused in code, not only defaulted in scripts.

    A script default that points at the right folder does not stop `--out runs/x` from recreating
    the flat layout. This looks for a layout module that raises, and for the two entry points that
    accept an output path calling it.
    """
    layout = list(python_sources(repo, "layout.py"))
    if not layout or "class LayoutError" not in layout[0].read_text():
        record("MISSING", "layout enforced in code", "no src/<package>/layout.py defining LayoutError")
        return
    callers = [
        p.name
        for p in python_sources(repo)
        if p.name != "layout.py" and "require_experiment_folder(" in p.read_text()
    ]
    if len(callers) >= 2:
        record("PASS", "layout enforced in code", f"refused in {', '.join(sorted(callers))}")
    else:
        record("MISSING", "layout enforced in code", f"only {callers or 'no module'} calls the guard")


def check_determinism(repo: Path) -> None:
    """Seed set; kernels left free by default, so identical runs differ as ordinary training does.

    The procedure reports a spread over repeats of each recipe. A trainer that forces deterministic
    kernels makes every repeat of one seed identical, which hides the run-to-run variation the
    spread is meant to show. Determinism is allowed as an opt-in switch, never as the default.
    """
    text = "\n".join(p.read_text() for p in python_sources(repo))
    have_seed = "manual_seed" in text or "set_random_seed" in text
    forced_on = bool(re.search(r"use_deterministic_algorithms\(\s*True", text)) or "enable_op_determinism()" in text
    default_off, found = False, False
    for path in python_sources(repo, "train.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in ("fine_tune", "train", "fit"):
                args = node.args.args + node.args.kwonlyargs
                defaults = (
                    [None] * (len(node.args.args) - len(node.args.defaults))
                    + node.args.defaults
                    + node.args.kw_defaults
                )
                # Positional-only parameters make `defaults` longer than `args`, so the pairing is
                # approximate there; nothing under src/ uses `/`. Truncate rather than raise.
                for arg, default in zip(args, defaults, strict=False):
                    if arg.arg == "deterministic":
                        found = True
                        default_off = isinstance(default, ast.Constant) and default.value is False
    record("PASS" if have_seed else "MISSING", "seed set", "manual_seed / set_random_seed")
    if forced_on:
        record("MISSING", "kernels free by default", "deterministic kernels are requested with a literal True")
    elif found and not default_off:
        record("MISSING", "kernels free by default", "the `deterministic` switch defaults to on")
    else:
        record(
            "PASS",
            "kernels free by default",
            "`deterministic` is an opt-in switch, off by default" if found else "no deterministic kernels requested",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("repo", type=Path, help="repository root to check")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    if not repo.is_dir():
        sys.exit(f"not a directory: {repo}")

    check_augmentation_is_a_parameter(repo)
    trainer = load_trainer(repo)
    if trainer is not None:
        check_capabilities(trainer)
    check_record(repo)
    check_repeats(repo)
    check_baseline(repo)
    check_test_scored_once(repo)
    check_determinism(repo)
    check_runs_layout(repo)
    check_layout_is_enforced(repo)

    failed = [r for r in results if r[0] != "PASS"]
    if args.json:
        print(json.dumps([{"status": s, "check": n, "detail": d} for s, n, d in results], indent=2))
    else:
        width = max(len(n) for _, n, _ in results)
        for status, name, detail in results:
            print(f"{status:<8}{name:<{width + 2}}{detail}")
        print(f"\n{len(results) - len(failed)} of {len(results)} checks pass")
        if failed:
            print("PROCEDURE NOT SATISFIED:")
            for status, name, detail in failed:
                print(f"  {status}: {name} - {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
