#!/usr/bin/env bash
# A second trial grid: the optimisers that did not exist when the inherited recipe was written.
#
# The first grid (scripts/cv_trial_grid.sh) puts the recipe's own optimisers on trial: Adam, SGD and
# RMSprop, plus the unfreeze depth and the learning rate. That list is 2014-era. This one runs the
# current generation on the same folds — NAdamW, RAdam and Adafactor — at learning rates moved to
# where each of them actually works, because a shared rate ranks the hyperparameter, not the
# optimiser.
#
# Read the result against the minimum detectable difference it prints, not against the best row.
# On 447-frame folds that floor is several points, and optimiser gaps are usually smaller, so
# "not distinguishable" is the expected and honest outcome. Buy resolution with more test frames,
# not with more optimisers.
#
# Run with JOBS=2 after the first grid finishes:
#
#     mkdir -p runs/optimizer-grid/logs && JOBS=2 nohup scripts/cv_optimizer_grid.sh > runs/optimizer-grid/logs/run.log 2>&1 &

set -u
cd "$(dirname "$0")/.."

JOBS=${JOBS:-1}
RUNS=${RUNS:-runs/optimizer-grid}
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

# NAdamW: Nesterov momentum with decoupled weight decay, the family current benchmarks use.
launch g2-nadam-7e5      $PURGE --optimizer nadam --stage2-lr 7e-5
launch g2-nadam-1e4      $PURGE --optimizer nadam --stage2-lr 1e-4
# RAdam: rectified early steps, so it leans on the warm-up the two-stage recipe already provides.
launch g2-radam-7e5      $PURGE --optimizer radam --stage2-lr 7e-5
# Adafactor: fewer buffers, and a much higher working rate than Adam's.
launch g2-adafactor-1e3  $PURGE --optimizer adafactor --stage2-lr 1e-3
launch g2-adafactor-1e2  $PURGE --optimizer adafactor --stage2-lr 1e-2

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
for path in sorted(Path(os.environ["RUNS"]).glob("cv-g2-*/cv.json")):
    data = json.loads(path.read_text())
    runs = data["runs"]
    accs = [r["accuracy"] for r in runs]
    recipe = data.get("effective_recipe") or {}   # resolved, not the requested overrides
    rows.append((
        path.parent.name.removeprefix("cv-"),
        recipe.get("optimizer"),
        recipe.get("stage2_lr"),
        sum(accs) / len(accs),
        min(accs),
        max(accs),
        data.get("pooled_accuracy"),
        _floor(data),
    ))
print(f"{'config':<20}{'optim':>10}{'lr':>8}{'mean acc':>10}{'min':>8}{'max':>8}{'pooled':>8}")
for name, opt, lr, mean, lo, hi, pooled, _ in sorted(rows, key=lambda r: -(r[3] or 0)):
    print(f"{name:<20}{str(opt):>10}{('-' if lr is None else f'{lr:g}'):>8}{mean:>10.4f}{lo:>8.4f}{hi:>8.4f}"
          f"{(pooled if pooled is not None else float('nan')):>8.4f}")
if rows:
    floor = rows[0][7]
    spread = max(r[3] for r in rows) - min(r[3] for r in rows)
    print(f"\nrange across these recipes: {spread:.3f}")
    print(f"minimum detectable difference: {'n/a' if floor is None else f'{floor:.3f}'}")
    if floor is not None and spread < floor:
        print("The whole spread is within the pooled floor. That floor ignores that every optimiser scores the")
        print("same frames, so it is conservative: quote scripts/paired_cv_diff.py, not this line.")
PY
