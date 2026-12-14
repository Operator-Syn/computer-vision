#!/usr/bin/env python3
"""Compare recipes from group k-fold results, paired by fold.

Every configuration in a sweep is scored on the SAME folds, so the right comparison is
the per-fold difference from a baseline, not the difference of two means against a
single standard error. Pairing removes the fold-to-fold difficulty, which is most of
the spread. This reads the `cv.json` files that `totbb.training.crossval` writes.

Usage:
    paired_cv_diff.py RUNS_DIR [--baseline NAME] [--key accuracy|macro_f1] [--match GLOB]

RUNS_DIR holds `cv-<name>/cv.json` directories. The baseline defaults to `baseline`.
`--match 'confirm-*'` keeps only configurations whose name matches the glob, so a second
round of runs is not mixed with the first.

Reads: each cv.json's `runs` list of {fold, seed, accuracy, macro_f1}; seeds are
averaged within a fold first. Needs 3 or more folds for an interval.

What it does not know, and you must say in the write-up:
  * Folds share most of their training data, so they are not independent and the
    interval is optimistic.
  * N recipes against one baseline is N comparisons; one will look good by luck.
  * If the recipes were compared on the test folds, the winner's test number is biased.
    Pick on validation, and confirm a chosen recipe on fresh seeds.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

# Two-sided 95% critical values of Student's t by degrees of freedom (n_folds - 1).
T95 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def per_fold(path: Path, key: str) -> list[float]:
    """Return the seed-averaged `key` for each fold of one cv.json, in fold order."""
    record = json.loads(path.read_text())
    by_fold: dict[int, list[float]] = {}
    for run in record["runs"]:
        by_fold.setdefault(run["fold"], []).append(run[key])
    return [sum(values) / len(values) for _, values in sorted(by_fold.items())]


def compare(results: dict[str, list[float]], baseline: str) -> list[dict[str, Any]]:
    """Paired difference of every configuration from `baseline`.

    Args:
        results: configuration name to its per-fold scores, all over the same folds.
        baseline: the name every other configuration is compared with.

    Returns:
        One row per other configuration with the mean difference, its standard error,
        t, a 95% interval, how many folds improved, and whether the interval excludes
        zero. Sorted by mean difference, best first.

    Raises:
        ValueError: if the baseline is missing, fold counts differ, or there are fewer
            than 3 folds.
    """
    if baseline not in results:
        raise ValueError(f"baseline {baseline!r} not among {sorted(results)}")
    base = results[baseline]
    n = len(base)
    if n < 3 or n - 1 not in T95:
        raise ValueError(f"need between 3 and {max(T95) + 1} folds, got {n}")
    rows: list[dict[str, Any]] = []
    for name, scores in results.items():
        if name == baseline:
            continue
        if len(scores) != n:
            raise ValueError(f"{name} has {len(scores)} folds, the baseline has {n}")
        diffs = [a - b for a, b in zip(scores, base, strict=True)]
        mean = statistics.mean(diffs)
        sd = statistics.stdev(diffs)
        se = sd / math.sqrt(n)
        half = T95[n - 1] * se
        rows.append(
            {
                "name": name,
                "mean": mean,
                "se": se,
                "t": mean / se if se else math.inf,
                "low": mean - half,
                "high": mean + half,
                "better": sum(d > 0 for d in diffs),
                "folds": n,
                "distinguishable": mean - half > 0 or mean + half < 0,
                "diffs": diffs,
            }
        )
    return sorted(rows, key=lambda row: -row["mean"])


def main(argv: list[str]) -> int:
    """Print the paired comparison table for a sweep directory."""
    args = list(argv)
    baseline, key, match = "baseline", "accuracy", "*"
    for flag in ("--baseline", "--key", "--match"):
        if flag in args:
            index = args.index(flag)
            value = args[index + 1]
            del args[index : index + 2]
            if flag == "--baseline":
                baseline = value
            elif flag == "--key":
                key = value
            else:
                match = value
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    results = {
        p.parent.name.removeprefix("cv-"): per_fold(p, key)
        for p in sorted(Path(args[0]).glob("cv-*/cv.json"))
        if fnmatch(p.parent.name.removeprefix("cv-"), match)
    }
    try:
        rows = compare(results, baseline)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    base = results[baseline]
    print(f"baseline {baseline!r}: mean {statistics.mean(base):.4f}, per fold {' '.join(f'{x:.3f}' for x in base)}\n")
    print(f"{'configuration':16s} {'diff':>8s} {'SE':>7s} {'t':>6s}  {'95% interval':>18s}  better  verdict")
    for row in rows:
        verdict = "distinguishable" if row["distinguishable"] else "not distinguishable"
        print(
            f"{row['name']:16s} {100 * row['mean']:+7.2f}p {100 * row['se']:6.2f}p {row['t']:6.2f}  "
            f"[{100 * row['low']:+6.2f},{100 * row['high']:+6.2f}]  {row['better']}/{row['folds']}     {verdict}"
        )
    print("\nFolds are not independent, so the intervals are optimistic; several comparisons raise the")
    print("chance one looks good by luck; recipes compared on test folds give a biased winner.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
