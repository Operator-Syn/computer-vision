#!/usr/bin/env bash
# Confirm the one recipe that looked best in scripts/cv_sweep.sh on seeds it never saw.
#
# The sweep compared recipes on the test folds with seed 0, so the winner's number is
# selected on test and biased upward. Seeds 1 and 2 were not used to choose it. Both
# recipes run on the same five folds with the same purge, so the per-fold differences
# are paired exactly as in the sweep.
#
# Run it from a frozen checkout of the commit (see docs/method/04-pipeline.md) and start
# it in the background; a killed run is resumed by running it again, because every call
# passes --resume. Then compare the three confirm rows against each other with:
#
#     python3 scripts/paired_cv_diff.py \
#         runs --baseline confirm-baseline --match 'confirm-*'

set -u
cd "$(dirname "$0")/.."

# Settings, all optional. JOBS is how many configurations run at once. Two at once finishes
# sooner than one after the other and gives identical results (checked run for run), and two
# is also the memory ceiling: a run holds about 1.8 GB and the desktop leaves roughly 4 GB
# free. MIN_FREE_MB stops a launch when free memory is lower.
# RUNS and CV_EXTRA exist so the scheduling can be tested on a scratch directory with a tiny
# recipe (for example CV_EXTRA="--stage1-epochs 1 --stage2-epochs 1"); leave them unset.
JOBS=${JOBS:-1}
RUNS=${RUNS:-runs/regularisation-confirm}
CV_EXTRA=${CV_EXTRA:-}
MIN_FREE_MB=${MIN_FREE_MB:-2500}
mkdir -p "$RUNS/logs"

free_mb() { awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo; }

# Start a configuration in the background, once a slot and enough memory are free.
launch() {
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ] || { [ "$(jobs -rp | wc -l)" -gt 0 ] && [ "$(free_mb)" -lt "$MIN_FREE_MB" ]; }; do
        wait -n
    done
    run "$@" &
}

run() {
    local name=$1
    shift
    echo "=== $name: $*"
    PYTHONPATH=src .venv-gpu/bin/python -u -m totbb.crossval \
        --manifest captures/manifest.csv --k 5 --seeds 1 2 --device cuda --purge 0.85 \
        --out "$RUNS/cv-$name" --resume $CV_EXTRA "$@" >> "$RUNS/logs/cv-$name.log" 2>&1
    echo "    exit $? ($name)"
}

launch confirm-baseline
launch confirm-epochs20 --stage2-epochs 20
launch confirm-combined --stage2-epochs 20 --stage2-schedule cosine --label-smoothing 0.1 --weight-decay 0.01

wait  # every launched configuration
