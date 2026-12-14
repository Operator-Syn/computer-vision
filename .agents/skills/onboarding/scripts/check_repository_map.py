#!/usr/bin/env python3
"""Check that the onboarding repository map still matches the checkout. Read-only, standard library only.

What it checks, in order:

  scope      The workspace is the totbb project: `final-project/pyproject.toml` names the package `totbb`.
             Anything else is a scope error (exit 2) and no project-specific guidance should be applied.
  paths      Every path written in a code span of the map exists. Globs must match something. Local-only
             folders (runs, captures, data, virtual environments, .git) are allowed and never checked.
  coverage   Every tracked file the map must index is indexed: instruction files at any depth, the two READMEs,
             the manifests, every document, every source module, every script, every top-level test, one
             span per test folder, and the results and figures folders. Every command in `MODULES` of
             `src/totbb/__main__.py` is listed by name.
  ignored    No source, test, script or document file sits on disk ignored and untracked, because a clone
             would not have it.
  skill      Files that SKILL.md points at inside the skill folder exist.

Untracked files that match a coverage rule are listed as notes. They do not fail the check, because they are
not in the baseline yet; index them when they are committed.

Usage:
    python3 check_repository_map.py                  # root found from this file's location
    python3 check_repository_map.py --root PATH      # PATH is the git root (or any folder holding final-project/)
    python3 check_repository_map.py --map FILE       # check another map file

Exit status: 0 clean, 1 the map is out of date, 2 wrong workspace or unusable arguments.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

PROJECT_DIR = "final-project"
PACKAGE_NAME = "totbb"

# Paths the map may mention but that exist only on a developer's machine.
LOCAL_ONLY_PREFIXES = (
    ".git/",
    f"{PROJECT_DIR}/runs/",
    f"{PROJECT_DIR}/captures/",
    f"{PROJECT_DIR}/data/",
    f"{PROJECT_DIR}/.venv/",
    f"{PROJECT_DIR}/.venv-gpu/",
)

INSTRUCTION_NAMES = (
    "AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
    "CONTRIBUTING.md",
    ".cursorrules",
    "copilot-instructions.md",
)

# Bare names (no slash) are only treated as paths when they look like documents or manifests.
BARE_PATH_SUFFIXES = (".md", ".toml", ".lock")
SPAN = re.compile(r"`([^`\n]+)`")
PATH_CHARS = re.compile(r"^[A-Za-z0-9_./*-]+$")
IGNORED_DEBRIS = ("__pycache__/", ".pyc", ".pytest_cache/", ".ruff_cache/", ".mypy_cache/")
CHECKED_TREES = (
    f"{PROJECT_DIR}/src/",
    f"{PROJECT_DIR}/tests/",
    f"{PROJECT_DIR}/scripts/",
    f"{PROJECT_DIR}/docs/",
)


def run_git(root: Path, *args: str) -> list[str] | None:
    """Return the output lines of a read-only git command, or None when git or the repository is unavailable."""
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    return [line for line in done.stdout.splitlines() if line]


def find_root(start: Path) -> Path | None:
    """Walk up from `start` to the first folder that holds the project folder."""
    for candidate in (start, *start.parents):
        if (candidate / PROJECT_DIR / "pyproject.toml").is_file():
            return candidate
    return None


def verify_scope(root: Path) -> str | None:
    """Return a message when `root` is not the totbb project, or None when it is."""
    pyproject = root / PROJECT_DIR / "pyproject.toml"
    if not pyproject.is_file():
        return f"{pyproject} is missing: this workspace is not the {PACKAGE_NAME} project"
    text = pyproject.read_text(encoding="utf-8")
    if not re.search(rf'^name\s*=\s*"{PACKAGE_NAME}"\s*$', text, flags=re.MULTILINE):
        return f'{pyproject} does not declare name = "{PACKAGE_NAME}": this workspace is not the {PACKAGE_NAME} project'
    return None


def tracked_files(root: Path) -> tuple[list[str], bool]:
    """Return the coverage baseline and whether it came from git.

    A Git checkout uses its tracked files. Without git the baseline is the files on disk under the checked
    trees, which cannot tell tracked from ignored files; the report says so.
    """
    listed = run_git(root, "ls-files")
    if listed is not None:
        return sorted(listed), True
    found = [
        str(path.relative_to(root)).replace("\\", "/")
        for path in root.rglob("*")
        if path.is_file()
        and not any(str(path.relative_to(root)).startswith(prefix) for prefix in LOCAL_ONLY_PREFIXES)
        and not any(debris in str(path) for debris in IGNORED_DEBRIS)
    ]
    return sorted(found), False


def code_spans(map_text: str) -> list[str]:
    """Every inline code span in the map, in order, without the backticks."""
    return [match.group(1).strip() for match in SPAN.finditer(map_text)]


def looks_like_path(span: str) -> bool:
    """True when a code span is a file or folder reference rather than a command, flag or identifier."""
    if span.startswith("-") or "<" in span or ">" in span or " " in span:
        return False
    if not PATH_CHARS.match(span):
        return False
    if "/" in span:
        return True
    return span.endswith(BARE_PATH_SUFFIXES)


def is_local_only(span: str) -> bool:
    return any(span.startswith(prefix) or span.rstrip("/") + "/" == prefix for prefix in LOCAL_ONLY_PREFIXES)


def path_exists(root: Path, span: str, tracked: list[str]) -> bool:
    """A literal path must exist on disk; a glob must match a tracked or on-disk file."""
    if "*" in span:
        if any(fnmatch.fnmatchcase(name, span) for name in tracked):
            return True
        return any(root.glob(span))
    return (root / span).exists()


def covers(span: str, path: str, folder_ok: bool = True) -> bool:
    """Whether an indexed span accounts for a file.

    The file itself and a glob that matches it always count. A folder span above the file counts only when the
    rule allows folders.
    """
    if "*" in span:
        return fnmatch.fnmatchcase(path, span)
    if span == path:
        return True
    return folder_ok and span.endswith("/") and path.startswith(span)


def required_rules(root: Path) -> list[tuple[str, Callable[[str], bool], bool]]:
    """Coverage rules as (name, matches-a-tracked-path, folder-span-allowed)."""
    project = f"{PROJECT_DIR}/"

    def instruction(path: str) -> bool:
        return Path(path).name in INSTRUCTION_NAMES

    return [
        ("instruction files", instruction, False),
        ("READMEs", lambda p: p in {"README.md", f"{project}README.md"}, False),
        (
            "manifests and configuration",
            lambda p: (
                p
                in {
                    f"{project}pyproject.toml",
                    f"{project}uv.lock",
                    f"{project}.python-version",
                    f"{project}.gitignore",
                }
            ),
            False,
        ),
        ("documents", lambda p: p.startswith(f"{project}docs/") and p.endswith((".md", ".mp4")), False),
        ("source modules", lambda p: p.startswith(f"{project}src/") and p.endswith(".py"), False),
        ("scripts", lambda p: p.startswith(f"{project}scripts/") and p.endswith((".py", ".sh")), False),
        (
            "top-level tests",
            lambda p: p.startswith(f"{project}tests/") and p.count("/") == 2 and p.endswith(".py"),
            False,
        ),
        (
            "test folders",
            lambda p: p.startswith(f"{project}tests/") and p.count("/") >= 3 and p.endswith(".py"),
            True,
        ),
        ("saved records", lambda p: p.startswith(f"{project}results/"), True),
        ("figures", lambda p: p.startswith(f"{project}docs/images/"), True),
    ]


def command_names(root: Path) -> tuple[list[str], str | None]:
    """The command names in `MODULES` of the package's `__main__.py`, read without importing it."""
    main = root / PROJECT_DIR / "src" / PACKAGE_NAME / "__main__.py"
    if not main.is_file():
        return [], f"{main.relative_to(root)} is missing, so the command list cannot be checked"
    tree = ast.parse(main.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, assigned = node.target.id, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target, assigned = node.targets[0].id, node.value
        else:
            continue
        if target == "MODULES" and assigned is not None:
            try:
                value = ast.literal_eval(assigned)
            except ValueError:
                return [], "MODULES in __main__.py is not a literal dict, so the command list cannot be checked"
            return sorted(value), None
    return [], "no MODULES table in __main__.py, so the command list cannot be checked"


def skill_pointers(skill_dir: Path) -> list[str]:
    """Files inside the skill folder that SKILL.md names, as paths relative to the skill folder."""
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return []
    text = skill_md.read_text(encoding="utf-8")
    found = re.findall(r"`((?:references|scripts)/[A-Za-z0-9_./-]+)`", text)
    return sorted(set(found))


def ignored_sources(root: Path) -> list[str]:
    """Files on disk that match a checked tree, are ignored by git, and so would be missing from a clone."""
    listed = run_git(root, "ls-files", "--others", "--ignored", "--exclude-standard")
    if listed is None:
        return []
    return sorted(
        path
        for path in listed
        if path.startswith(CHECKED_TREES) and not any(debris in path for debris in IGNORED_DEBRIS)
    )


def untracked_additions(root: Path, rules: list[tuple[str, Callable[[str], bool], bool]]) -> list[str]:
    """Untracked, not ignored files that a coverage rule would require once they are committed."""
    listed = run_git(root, "ls-files", "--others", "--exclude-standard")
    if listed is None:
        return []
    return sorted(path for path in listed if any(match(path) for _, match, _ in rules))


def check(root: Path, map_path: Path, skill_dir: Path) -> tuple[list[str], list[str], list[str]]:
    """Return (failures, notes, passes) for a root and a map."""
    failures: list[str] = []
    notes: list[str] = []
    passes: list[str] = []

    if not map_path.is_file():
        return [f"map not found: {map_path}"], notes, passes
    spans = code_spans(map_path.read_text(encoding="utf-8"))
    paths = sorted({span for span in spans if looks_like_path(span)})
    tracked, from_git = tracked_files(root)
    if not from_git:
        notes.append("not a git checkout: the coverage baseline is every file on disk, ignored files included")

    # paths
    missing = [span for span in paths if not is_local_only(span) and not path_exists(root, span, tracked)]
    for span in missing:
        failures.append(f"indexed path does not exist: {span}")
    if not missing:
        passes.append(f"paths: {len(paths)} indexed paths all exist or are local-only")

    # coverage
    rules = required_rules(root)
    indexed = [span for span in paths if not is_local_only(span)]
    for name, match, folder_ok in rules:
        required = [path for path in tracked if match(path)]
        gaps = [path for path in required if not any(covers(span, path, folder_ok) for span in indexed)]
        for path in gaps:
            failures.append(f"not indexed ({name}): {path}")
        if not gaps:
            passes.append(f"coverage: {name}: {len(required)} tracked files covered")
    commands, problem = command_names(root)
    if problem:
        failures.append(problem)
    else:
        words = set(spans)
        absent = [name for name in commands if name not in words]
        for name in absent:
            failures.append(f"command not listed in the map: {name}")
        if not absent:
            passes.append(f"coverage: commands: {len(commands)} commands listed")

    # ignored
    hidden = ignored_sources(root)
    for path in hidden:
        failures.append(f"ignored and untracked on disk, would be missing from a clone: {path}")
    if not hidden:
        passes.append("ignored: no ignored source, test, script or document files on disk")

    # skill
    for pointer in skill_pointers(skill_dir):
        if not (skill_dir / pointer).is_file():
            failures.append(f"SKILL.md points at {pointer}, which does not exist in the skill folder")
    if not any(f.startswith("SKILL.md points") for f in failures):
        passes.append("skill: files named by SKILL.md exist")

    # untracked additions, reported separately
    pending_uncovered = [
        path
        for path in untracked_additions(root, rules)
        if not any(covers(span, path, folder_ok) for span in indexed for _, match, folder_ok in rules if match(path))
    ]
    for path in pending_uncovered:
        notes.append(f"untracked, not in the baseline yet: {path}")

    return failures, notes, passes


def main(argv: list[str] | None = None) -> int:
    skill_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Check the onboarding repository map against the checkout.")
    parser.add_argument("--root", type=Path, help="git root, or any folder that holds final-project/")
    parser.add_argument("--map", type=Path, dest="map_path", help="map file; default references/repository-map.md")
    args = parser.parse_args(argv)

    root = args.root.resolve() if args.root else find_root(skill_dir)
    if root is None:
        print(f"scope error: no {PROJECT_DIR}/pyproject.toml above {skill_dir}; pass --root", file=sys.stderr)
        return 2
    problem = verify_scope(root)
    if problem:
        print(f"scope error: {problem}", file=sys.stderr)
        return 2
    print(f"scope ok: {PACKAGE_NAME} project at {root}")

    map_path = (args.map_path or skill_dir / "references" / "repository-map.md").resolve()
    failures, notes, passes = check(root, map_path, skill_dir)
    for line in passes:
        print(f"PASS  {line}")
    for line in notes:
        print(f"NOTE  {line}")
    for line in failures:
        print(f"FAIL  {line}")
    if failures:
        print(f"\n{len(failures)} failure(s): update {map_path.name} or fix the checkout, then rerun")
        return 1
    print("\nmap matches the checkout")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
