#!/usr/bin/env bash
# Confirm the one distinguishable result from the first grid on seeds never used for selection.
#
# The first grid compared stage 2 at 1e-4 against the inherited 7e-5 on seed 0 across five folds and
# found +0.68 points with an interval clear of zero (all five folds better). That comparison was made
# on the test folds, so the rate was chosen on the same frames it is quoted from and the number is
# biased upward. The only way to learn whether it survives is to re-run BOTH rates on seeds the
# selection never touched, and compare them paired by fold again.
#
# Both rates are here on purpose: a confirmation with no baseline on the same seeds is not a paired
# comparison, it is a second single-arm measurement.
#
# Run with JOBS=2 after the dose grid finishes:
#
#     JOBS=2 nohup scripts/cv_confirm_stage2_lr.sh > runs/cv-confirm-lr.log 2>&1 &

set -u
cd "$(dirname "$0")/.."

JOBS=${JOBS:-1}
RUNS=${RUNS:-runs}
MIN_FREE_MB=${MIN_FREE_MB:-2500}
mkdir -p "$RUNS"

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
        --out "$RUNS/cv-$name" --resume "$@" >> "$RUNS/cv-$name.log" 2>&1
    echo "    exit $? ($name)"
}

# The inherited rate, re-run on the fresh seeds: the arm this result has to beat.
launch lrconf-7e5 --purge 0.85
# The candidate.
launch lrconf-1e4 --purge 0.85 --stage2-lr 1e-4

wait

PYTHONPATH=src .venv/bin/python scripts/paired_cv_diff.py "$RUNS" --match "lrconf-*" --baseline lrconf-7e5 | tee "$RUNS/cv-confirm-lr-summary.txt"
