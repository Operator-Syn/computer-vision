#!/usr/bin/env bash
# The augmentation-dose grid: off, weak, default, strong, on the same folds and seed.
#
# Why this exists. On a small dataset augmentation is the one lever that is actually available, and
# this repository carried a dose frozen in module constants — 8 degrees of rotation, 8% zoom, 4%
# shift — chosen once and never measured. The reference in the skill (references/augmentation-for-
# small-data.md, "Make the dose an axis, not a constant") already required it to be swept; the code
# did not comply until the parameters were exposed on fine_tune.
#
# The off row is the important one: it is the measurement of what augmentation is worth on this
# data. Without it, "augmentation helps" is an assumption inherited from a different project.
#
# Read the result against the minimum detectable difference it prints. A few hundred test frames
# resolve only several points, and a dose change usually moves less than that; "not distinguishable"
# is a legitimate and expected answer. Resolution comes from more held-out frames, not more doses.
#
# Run with JOBS=2 after the optimiser grid finishes:
#
#     mkdir -p runs/augmentation-dose/logs && JOBS=2 nohup scripts/cv_aug_doses.sh > runs/augmentation-dose/logs/run.log 2>&1 &

set -u
cd "$(dirname "$0")/.."

JOBS=${JOBS:-1}
RUNS=${RUNS:-runs/augmentation-dose}
CV_EXTRA=${CV_EXTRA:-}
MIN_FREE_MB=${MIN_FREE_MB:-2500}
mkdir -p "$RUNS/logs"

free_mb() { awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo; }

launch() {
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ] || { [ "$(jobs -rp | wc -l)" -gt 0 ] && [ "$(free_mb)" -lt "$MIN_FREE_MB" ]; }; do
        wait -n
    done
    run "$@" &
}

run() {
    local name="$1"; shift
    echo "=== $name: $*"
    PYTHONPATH=src .venv-gpu/bin/python -m totbb.crossval \
        --manifest captures/manifest.csv --k 5 --seeds 0 --device cuda \
        --out "$RUNS/cv-$name" --resume $CV_EXTRA "$@" >> "$RUNS/logs/cv-$name.log" 2>&1
    echo "    exit $? ($name)"
}

PURGE="--purge 0.85"

# The anchor: the dose every earlier run in runs/ used.
launch aug-default      $PURGE
# Nothing at all. This is what augmentation is worth here.
launch aug-off          $PURGE --no-augment
# Half the default on every range.
launch aug-weak         $PURGE --aug-rotation-deg 4  --aug-zoom 0.04  --aug-shift 0.02
# Double the default. Well under the ~36 degrees a natural-photo pipeline can afford, and still
# under the point where a silhouette's orientation ambiguity would flip a class.
launch aug-strong       $PURGE --aug-rotation-deg 16 --aug-zoom 0.16 --aug-shift 0.08

wait

PYTHONPATH=src RUNS="$RUNS" .venv-gpu/bin/python - <<'PY' | tee "$RUNS/summary.txt"
import json
import os
import math
from pathlib import Path


def _floor(data):
    """Smallest gap the scored frames can separate, from how many were actually scored."""
    n = data.get("frames_tested")
    return 1.96 * math.sqrt(2 * 0.25 / n) if n else None

rows = {}
for path in sorted(Path(os.environ["RUNS"]).glob("cv-aug-*/cv.json")):
    data = json.loads(path.read_text())
    runs = data["runs"]
    accs = [r["accuracy"] for r in runs]
    recipe = data.get("effective_recipe") or {}   # resolved, not the requested overrides
    name = path.parent.name.removeprefix("cv-")
    rows[name] = {
        "aug": {
            "on": recipe.get("augment"),
            "rotation_deg": recipe.get("aug_rotation_deg"),
            "zoom": recipe.get("aug_zoom"),
            "shift": recipe.get("aug_shift"),
        },
        "mean": sum(accs) / len(accs),
        "per_fold": accs,
        "pooled": data.get("pooled_accuracy"),
        "floor": _floor(data),
    }

anchor = rows.get("aug-default")
print(f"{'dose':<14}{'rotation':>9}{'zoom':>7}{'shift':>7}{'mean acc':>10}{'vs default':>12}")
for name, row in rows.items():
    aug = row["aug"]
    delta = "" if not anchor or name == "aug-default" else f"{row['mean'] - anchor['mean']:+.4f}"
    if aug.get("on") is False:
        dose = f"{'off':>9}{'-':>7}{'-':>7}"
    else:
        dose = f"{str(aug.get('rotation_deg')):>9}{str(aug.get('zoom')):>7}{str(aug.get('shift')):>7}"
    print(f"{name:<14}{dose}{row['mean']:>10.4f}{delta:>12}")

if anchor:
    deltas = [abs(r["mean"] - anchor["mean"]) for n, r in rows.items() if n != "aug-default"]
    floor = anchor["floor"]
    print(f"\nlargest absolute change against the default dose: {max(deltas):.4f}")
    print(f"minimum detectable difference on this test set: {'n/a' if floor is None else f'{floor:.3f}'}")
    if floor is not None and max(deltas) < floor:
        print("Every dose is within the pooled floor of the default. That floor ignores that all doses score")
        print("the same frames, so it is conservative: quote scripts/paired_cv_diff.py, not this line.")
PY
