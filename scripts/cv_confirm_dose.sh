#!/usr/bin/env bash
# Confirm the half-dose augmentation on seeds never used for selection.
#
# The dose grid found the default ranges (8 degrees, 8% zoom, 4% shift) mildly too strong: halving
# every range gained 0.49 points on all five folds with an interval clear of zero. That was selected
# on the test folds, so it is biased upward until it repeats on seeds the selection never saw.
#
# The default comes along as the anchor, because a confirmation with no baseline on the same seeds is
# a single-arm measurement rather than a paired comparison.
#
# Run with JOBS=2 after the leaders' confirmation finishes:
#
#     mkdir -p runs/confirm-dose/logs && JOBS=2 nohup scripts/cv_confirm_dose.sh > runs/confirm-dose/logs/run.log 2>&1 &

set -u
cd "$(dirname "$0")/.."

JOBS=${JOBS:-1}
RUNS=${RUNS:-runs/confirm-dose}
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
        --manifest captures/manifest.csv --k 5 --seeds 1 2 --device cuda \
        --out "$RUNS/cv-$name" --resume "$@" >> "$RUNS/logs/cv-$name.log" 2>&1
    echo "    exit $? ($name)"
}

# The anchor: the default dose, on seeds the selection never touched.
launch doseconf-default --purge 0.85
# The candidate: half of every range.
launch doseconf-half    --purge 0.85 --aug-rotation-deg 4 --aug-zoom 0.04 --aug-shift 0.02

wait

PYTHONPATH=src .venv/bin/python scripts/paired_cv_diff.py "$RUNS" --match "doseconf-*" --baseline doseconf-default | tee "$RUNS/summary.txt"
