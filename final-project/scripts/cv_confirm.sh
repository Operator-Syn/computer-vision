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

EXPERIMENT=regularisation-confirm
SEEDS="1 2"
FIXED_ARGS="--purge 0.85"
source "$(dirname "$0")/lib/grid.sh"

launch confirm-baseline
launch confirm-epochs20 --stage2-epochs 20
launch confirm-combined --stage2-epochs 20 --stage2-schedule cosine --label-smoothing 0.1 --weight-decay 0.01

wait  # every launched configuration
