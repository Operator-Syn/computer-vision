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

EXPERIMENT=confirm-dose
SEEDS="1 2"
source "$(dirname "$0")/lib/grid.sh"

# The anchor: the default dose, on seeds the selection never touched.
launch doseconf-default --purge 0.85
# The candidate: half of every range.
launch doseconf-half    --purge 0.85 --aug-rotation-deg 4 --aug-zoom 0.04 --aug-shift 0.02

wait

PYTHONPATH=src .venv/bin/python scripts/paired_cv_diff.py "$RUNS" --match "doseconf-*" --baseline doseconf-default | tee "$RUNS/summary.txt"
