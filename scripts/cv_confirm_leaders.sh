#!/usr/bin/env bash
# Confirm the two candidate recipes on seeds never used for selection.
#
# The first grid found stage 2 at 1e-4 better than the inherited 7e-5 (+0.68 points, five of five
# folds). The optimiser grid then found Adafactor at 1e-2 better still (+1.11 points, five of five).
# Both were selected on the test folds, so both numbers are biased upward and neither is a result
# until it repeats on seeds the selection never saw.
#
# Three arms, for two reasons. The inherited rate is re-run as the anchor, because a confirmation
# with no baseline on the same seeds is a single-arm measurement rather than a paired comparison.
# And both candidates come along, because they are the two the previous grids produced; confirming
# only the current leader would quietly drop the other without evidence.
#
# Run with JOBS=2 after the dose grid finishes:
#
#     mkdir -p runs/confirm-recipe/logs && JOBS=2 nohup scripts/cv_confirm_leaders.sh > runs/confirm-recipe/logs/run.log 2>&1 &

set -u
cd "$(dirname "$0")/.."

JOBS=${JOBS:-1}
RUNS=${RUNS:-runs/confirm-recipe}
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

# The anchor: the inherited recipe, on seeds the selection never touched.
launch lead-anchor       --purge 0.85
# Candidate one: the same optimiser, a higher stage-2 rate.
launch lead-adam-1e4     --purge 0.85 --stage2-lr 1e-4
# Candidate two: the optimiser grid's leader.
launch lead-adafactor-1e2 --purge 0.85 --optimizer adafactor --stage2-lr 1e-2

wait

PYTHONPATH=src .venv/bin/python scripts/paired_cv_diff.py "$RUNS" --match "lead-*" --baseline lead-anchor | tee "$RUNS/summary.txt"
