#!/usr/bin/env bash
# The crossed grid: every combination of the knobs that looked worth keeping, not one change at a time.
#
# The earlier grids moved one setting away from the inherited recipe and compared each to it. That
# says which single change helped, and nothing about whether two changes stack or interfere. This
# script crosses four axes (24 configurations on the same five group folds, seeds 0, 1 and 2):
#
#     stage-2 epochs   10 (inherited), 20
#     unfreeze depth   4 (inherited), 8
#     optimiser, rate  Adam 7e-5 (inherited), Adam 1e-4, Adafactor 1e-2
#     augmentation     default dose, half dose (4 degrees, 4% zoom, 2% shift)
#
# The anchor is x-e10-u4-adam-7e5-full, the inherited recipe. Every configuration is compared to it
# by the per-fold paired difference.
#
# The GPU kernels are left free, so each run is one draw and two runs of one seed differ slightly.
# That is why every configuration is repeated on three seeds and quoted as a mean with its spread.
# The winner of a grid chosen on its own test folds is still biased upward, so the leaders and the
# anchor are repeated again on fresh seeds before anything is believed.
#
#     mkdir -p runs/crossed-grid/logs && JOBS=2 nohup scripts/cv_crossed_grid.sh > runs/crossed-grid/logs/run.log 2>&1 &
#
# Resumable: run it again after a kill and finished runs are reused.

EXPERIMENT=crossed-grid
SEEDS="0 1 2"
source "$(dirname "$0")/lib/grid.sh"

PURGE="--purge 0.85"
HALF_DOSE="--aug-rotation-deg 4 --aug-zoom 0.04 --aug-shift 0.02"

for epochs in 10 20; do
    for depth in 4 8; do
        for recipe in "adam 7e-5" "adam 1e-4" "adafactor 1e-2"; do
            read -r optimizer rate <<< "$recipe"
            for dose in full half; do
                dose_args=""
                [ "$dose" = half ] && dose_args="$HALF_DOSE"
                name="x-e${epochs}-u${depth}-${optimizer}-${rate//-/}-${dose}"
                launch "$name" $PURGE --stage2-epochs "$epochs" --unfreeze-blocks "$depth" \
                    --optimizer "$optimizer" --stage2-lr "$rate" $dose_args
            done
        done
    done
done
wait

.venv/bin/python scripts/paired_cv_diff.py "$RUNS" --baseline x-e10-u4-adam-7e5-full | tee "$RUNS/summary.txt"
