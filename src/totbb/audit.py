"""What a split can and cannot support, measured rather than assumed.

Two facts decide whether a reported accuracy means anything on a small dataset:

1. **Effective sample size.** Frames from one take are near duplicates of each
   other, because the pose is held still. A split holding 200 test *frames* from
   four takes holds four independent drawings, so the interval on any score is
   set by the takes, not the frames.
2. **The noise floor.** On a test set of n frames, a difference smaller than the
   interval cannot be distinguished from run-to-run variation. Chasing it is how
   a recipe search reports a winner that a different seed would overturn.

This module computes both and gates a split against the support each class needs.
It imports no deep-learning framework: it reads records and returns numbers, so it
runs on a laptop with the runtime dependencies only.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from .dataset import POSES, Record, Split

# Two-sided 95% normal quantile. Accuracy intervals here are normal
# approximations of a binomial proportion, which is adequate once a class holds
# tens of frames and is reported as an approximation rather than a guarantee.
Z95 = 1.96

# A class needs at least this many independent takes in a set before its score is
# worth quoting separately. Four is one take per pose, which is the floor for a
# four-class problem, not a comfort.
MIN_TAKES_PER_CLASS = 1


def accuracy_interval(correct: int, total: int, z: float = Z95) -> tuple[float, float]:
    """Return the Wilson score interval for one accuracy measurement.

    Wilson rather than the textbook normal interval because it stays inside
    0..1 and behaves at small n, which is exactly the regime a four-class project
    with a few hundred frames lives in.

    Args:
        correct: frames classified correctly.
        total: frames scored.
        z: normal quantile; 1.96 for 95%.

    Returns:
        (low, high) as fractions in 0..1.

    Raises:
        ValueError: if total is not positive, or correct is outside 0..total.
    """
    if total <= 0:
        raise ValueError(f"total must be positive, got {total}")
    if not 0 <= correct <= total:
        raise ValueError(f"correct must be in 0..{total}, got {correct}")

    p = correct / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = (z / denominator) * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return max(0.0, centre - margin), min(1.0, centre + margin)


def minimum_detectable_difference(total: int, z: float = Z95) -> float:
    """Smallest accuracy gap two runs on the same test set can distinguish.

    Compares two independent estimates of the same unknown proportion, each from
    `total` frames, at the worst case p = 0.5. Any recipe difference below the
    returned value is inside the noise and must not be reported as an
    improvement.

    Args:
        total: frames in one test set.
        z: normal quantile; 1.96 for 95%.

    Returns:
        The gap, as a fraction. On 200 frames it is about 0.10; on 447 it is
        about 0.066, which is why a spread of a point or two between recipes is not
        a finding.
    """
    if total <= 0:
        raise ValueError(f"total must be positive, got {total}")
    return z * math.sqrt(2 * 0.25 / total)


def take_ids(records: tuple[Record, ...] | list[Record]) -> set[tuple[str, str]]:
    """Return the distinct (session, pose) takes in a set of records.

    One take per pose per sitting is how recording works, so this counts the
    independent drawings rather than the frames derived from them.
    """
    return {(r.session, r.pose) for r in records}


def largest_class_baseline(records: tuple[Record, ...] | list[Record]) -> float:
    """Return the accuracy of always predicting the most common class.

    A four-class set with equal frames per class scores 0.25. Reporting it stops a
    reader from having to wonder whether the model beat guessing.
    """
    if not records:
        return 0.0
    counts = Counter(r.pose for r in records)
    return max(counts.values()) / len(records)


@dataclass(frozen=True)
class SetReport:
    """What one set of a split contains, in frames and in independent takes.

    Attributes:
        frames: number of records.
        takes: number of distinct (session, pose) recordings.
        per_class: frame count per pose.
        takes_per_class: distinct takes per pose.
    """

    frames: int
    takes: int
    per_class: dict[str, int] = field(default_factory=dict)
    takes_per_class: dict[str, int] = field(default_factory=dict)

    @property
    def frames_per_take(self) -> float:
        """Average redundancy: how many frames each independent drawing produced."""
        return self.frames / self.takes if self.takes else 0.0


def summarise(records: tuple[Record, ...] | list[Record]) -> SetReport:
    """Describe one set: frame counts, take counts, and the same per class."""
    per_class = Counter(r.pose for r in records)
    takes_per_class = Counter()
    seen: set[tuple[str, str]] = set()
    for record in records:
        key = (record.session, record.pose)
        if key in seen:
            continue
        seen.add(key)
        takes_per_class[record.pose] += 1

    return SetReport(
        frames=len(records),
        takes=len(seen),
        per_class={pose: per_class.get(pose, 0) for pose in POSES},
        takes_per_class={pose: takes_per_class.get(pose, 0) for pose in POSES},
    )


@dataclass(frozen=True)
class AuditResult:
    """The audited split plus every number a report needs to be honest.

    Attributes:
        sets: per-set report keyed by the split's four set names.
        baseline: accuracy of always predicting the most common test class.
        interval: 95% interval half-width style bounds on the test accuracy.
        min_difference: smallest gap two runs on this test set can distinguish.
        problems: reasons the split cannot support a reported number. Empty means
            it can, subject to the caveats in the recommendations.
    """

    sets: dict[str, SetReport]
    baseline: float
    interval: tuple[float, float] | None
    min_difference: float
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Whether the split passed every gate."""
        return not self.problems

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view, for the run record."""
        return {
            "sets": {
                name: {
                    "frames": report.frames,
                    "takes": report.takes,
                    "per_class": report.per_class,
                    "takes_per_class": report.takes_per_class,
                    "frames_per_take": round(report.frames_per_take, 1),
                }
                for name, report in self.sets.items()
            },
            "baseline_largest_class": round(self.baseline, 4),
            "test_interval": [round(v, 4) for v in self.interval] if self.interval else None,
            "min_detectable_difference": round(self.min_difference, 4),
            "problems": list(self.problems),
        }


def audit_split(split: Split) -> AuditResult:
    """Check a split against what a reported accuracy needs.

    The gates are deliberately about support, not about size: a class absent from
    training cannot be learned, and a class absent from the test set cannot be
    scored, whatever the total frame count says.

    Args:
        split: the four sets produced by `dataset.split`.

    Returns:
        An `AuditResult`. `problems` is empty when every gate passed.
    """
    sets = {
        "train": summarise(split.train),
        "validation": summarise(split.validation),
        "adaptation_pool": summarise(split.adaptation_pool),
        "test": summarise(split.test),
    }
    problems: list[str] = []

    for name in ("train", "test"):
        report = sets[name]
        if report.frames == 0:
            problems.append(f"{name} is empty")
            continue
        missing = [pose for pose, count in report.takes_per_class.items() if count < MIN_TAKES_PER_CLASS]
        if missing:
            problems.append(f"{name} has no takes for {', '.join(missing)}")

    # Validation decides which checkpoint and which settings are kept, so a class
    # absent there makes the selection blind to it.
    missing_val = [pose for pose, count in sets["validation"].takes_per_class.items() if count < MIN_TAKES_PER_CLASS]
    if missing_val:
        problems.append(f"validation has no takes for {', '.join(missing_val)}")

    test_report = sets["test"]
    interval = None
    min_difference = 0.0
    if test_report.frames:
        # The interval is taken around the always-the-largest-class baseline, which
        # is what chance scores on this test set. A reader needs to see how wide that
        # band is before any result is quoted against it. (An earlier version centred
        # it on 0.5, which is not chance for four classes.)
        interval = accuracy_interval(
            round(test_report.frames * largest_class_baseline(split.test)), test_report.frames
        )
        min_difference = minimum_detectable_difference(test_report.frames)

    return AuditResult(
        sets=sets,
        baseline=largest_class_baseline(split.test),
        interval=interval,
        min_difference=min_difference,
        problems=tuple(problems),
    )


def format_audit(result: AuditResult) -> str:
    """Render an audit as the lines a report or a terminal can use directly."""
    lines = []
    for name, report in result.sets.items():
        per_class = " ".join(f"{pose}={count}" for pose, count in report.per_class.items())
        takes = " ".join(f"{pose}={count}" for pose, count in report.takes_per_class.items())
        lines.append(
            f"{name:16s} {report.frames:5d} frames  {report.takes:3d} takes  "
            f"{report.frames_per_take:5.1f} frames/take"
        )
        lines.append(f"{'':16s} per class: {per_class}")
        lines.append(f"{'':16s} takes:     {takes}")

    lines.append("")
    lines.append(f"always-the-largest-class baseline: {result.baseline:.3f}")
    if result.interval:
        lines.append(
            "95% interval around that baseline on this test set: "
            f"{result.interval[0]:.3f}..{result.interval[1]:.3f}"
        )
    lines.append(
        f"smallest distinguishable gap between two runs on this test set: "
        f"{result.min_difference:.3f}"
    )
    if result.problems:
        lines.append("")
        for problem in result.problems:
            lines.append(f"PROBLEM: {problem}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print what a split can support, and fail when it cannot support anything.

    Usage:
        python -m totbb.audit --manifest captures/manifest.csv
        python -m totbb.audit --smoke

    Returns:
        0 when every gate passed, 1 when the split cannot carry a reported number.
    """
    import argparse

    from .dataset import read_manifest
    from .dataset import split as make_split
    from .dataset import split_groups as make_group_split

    parser = argparse.ArgumentParser(description="Report what a split can support.")
    parser.add_argument("--manifest", default="captures/manifest.csv", help="capture manifest")
    parser.add_argument("--test-session", default=None, help="session to hold out; default is the newest")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=("group", "session"), default="group")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="audit a synthetic two-session set instead of captures",
    )
    args = parser.parse_args(argv)

    if args.smoke:
        from .train import synthetic_records

        records = synthetic_records(per_class=30)
        print("smoke mode: synthetic shapes, not captures\n")
    else:
        records = read_manifest(args.manifest)

    # Smoke records are two synthetic sessions, not near-duplicate groups, so the
    # group split would refuse them. Smoke mode therefore always uses the session split.
    if args.split == "group" and not args.smoke:
        divided = make_group_split(records)
    else:
        divided = make_split(records, test_session=args.test_session, seed=args.seed)
    result = audit_split(divided)
    print(format_audit(result))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
