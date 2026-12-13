#!/usr/bin/env bash
# Confirm the crossed grid's leaders on seeds the grid never used.
#
# The crossed grid ran seeds 0, 1 and 2 over 24 configurations and ranked them on the test folds, so
# its winner is the best of 24 noisy draws and its number is biased upward. This run repeats the
# leading recipes and the inherited anchor on seeds 3 and 4, which the selection never saw, and
# compares each arm with the anchor fold by fold.
#
# Four arms:
#   anchor              the inherited recipe, re-run on the new seeds as the paired baseline
#   e20-u8-adam-1e4     the grid's leader
#   e20-u8-adam-7e5     the same depth and epochs with the inherited learning rate, to separate the
#                       effect of depth and epochs from the effect of the learning rate
#   e20-u8-adafactor-half  the best Adafactor arm, at half the augmentation dose
#
# Run from a frozen copy of the repository so later edits cannot reach a running job, with JOBS=2:
#
#     JOBS=2 RUNS=/path/to/repo/runs/confirm-crossed bash scripts/cv_confirm_crossed.sh

EXPERIMENT=confirm-crossed
SEEDS="3 4"
source "$(dirname "$0")/lib/grid.sh"

launch conf-anchor --purge 0.85
launch conf-e20-u8-adam-1e4 --purge 0.85 --stage2-epochs 20 --unfreeze-blocks 8 --stage2-lr 1e-4
launch conf-e20-u8-adam-7e5 --purge 0.85 --stage2-epochs 20 --unfreeze-blocks 8
launch conf-e20-u8-adafactor-half --purge 0.85 --stage2-epochs 20 --unfreeze-blocks 8 \
    --optimizer adafactor --stage2-lr 1e-2 --aug-rotation-deg 4 --aug-zoom 0.04 --aug-shift 0.02

wait

PYTHONPATH=src .venv/bin/python scripts/paired_cv_diff.py "$RUNS" --match "conf-*" --baseline conf-anchor | tee "$RUNS/summary.txt"
