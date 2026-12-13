#!/usr/bin/env bash
# The trial grid the fine-tuning procedure calls for: unfreeze depth, optimiser and
# stage-2 learning rate, on the same five folds as every other sweep in runs/.
#
# Why this grid exists. The regularisation sweep (scripts/cv_sweep.sh) varied label
# smoothing, weight decay, dropout and the schedule, and held the unfreeze depth and the
# optimiser fixed at the values the recipe was inherited with. Those three axes are the
# ones a fine-tuning trial grid is built around, so they are what this script varies; a
# project that swept only the knobs it never questioned has not tested its own recipe.
#
# Each optimiser gets its own learning-rate range on purpose. Comparing Adam and SGD at one
# shared rate is not an optimiser race: SGD with momentum 0.9 at Adam's 7e-5 barely moves,
# and the table would say "SGD is worse" when it means "SGD was given the wrong step size".
# The pairs below are the ranges each optimiser is normally tuned in at this scale.
#
# Run from anywhere; it changes into the repository root. JOBS=2 runs two configurations at
# once. Start it in the background:
#
#     mkdir -p runs/trial-grid/logs && JOBS=2 nohup scripts/cv_trial_grid.sh > runs/trial-grid/logs/run.log 2>&1 &
#
# Every configuration is called with --resume, so a killed grid restarts cheaply.

set -u
cd "$(dirname "$0")/.."

JOBS=${JOBS:-1}
RUNS=${RUNS:-runs/trial-grid}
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

# --- unfreeze depth, with the optimiser fixed at the inherited default
launch grid-unf4        $PURGE
launch grid-unf8        $PURGE --unfreeze-blocks 8
launch grid-unf13       $PURGE --unfreeze-blocks 13
# --- Adam at a neighbouring rate
launch grid-adam-1e4    $PURGE --stage2-lr 1e-4
# --- SGD, at the rates SGD is actually tuned at
launch grid-sgd-1e3     $PURGE --optimizer sgd --stage2-lr 1e-3
launch grid-sgd-5e4     $PURGE --optimizer sgd --stage2-lr 5e-4
# --- RMSprop, at a range it can move in
launch grid-rms-1e4     $PURGE --optimizer rmsprop --stage2-lr 1e-4
launch grid-rms-3e4     $PURGE --optimizer rmsprop --stage2-lr 3e-4

wait

PYTHONPATH=src RUNS="$RUNS" .venv-gpu/bin/python - <<'PY' | tee "$RUNS/summary.txt"
import json
import os
import math
from pathlib import Path


def _floor(data):
    """Minimum detectable difference from the frames actually scored."""
    n = data.get("frames_tested")
    return 1.96 * math.sqrt(2 * 0.25 / n) if n else None

rows = []
for path in sorted(Path(os.environ["RUNS"]).glob("cv-grid-*/cv.json")):
    data = json.loads(path.read_text())
    runs = data["runs"]
    accs = [r["accuracy"] for r in runs]
    recipe = data.get("effective_recipe") or {}   # resolved, not the requested overrides
    rows.append((
        path.parent.name.removeprefix("cv-"),
        recipe.get("unfreeze_blocks"),
        recipe.get("optimizer"),
        recipe.get("stage2_lr"),
        sum(accs) / len(accs),
        min(accs),
        max(accs),
        data.get("pooled_accuracy"),
        _floor(data),
    ))
print(f"{'config':<16}{'unfrz':>6}{'optim':>9}{'lr':>9}{'mean acc':>10}{'min':>8}{'max':>8}{'pooled':>8}")
for name, unf, opt, lr, mean, lo, hi, pooled, _ in sorted(rows, key=lambda r: -(r[4] or 0)):
    print(f"{name:<16}{str(unf):>6}{str(opt):>9}{('-' if lr is None else f'{lr:g}'):>9}{mean:>10.4f}{lo:>8.4f}{hi:>8.4f}"
          f"{(pooled if pooled is not None else float('nan')):>8.4f}")
if rows:
    floor = rows[0][8]
    print(f"\nminimum detectable difference on this test set: "
          f"{'n/a' if floor is None else f'{floor:.3f}'}")
    print("Read differences against that floor, and against the min-max spread of each row.")
PY
