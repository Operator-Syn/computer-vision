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
#     python3 ~/.hermes/skills/research/small-dataset-finetuning/scripts/paired_cv_diff.py \
#         runs --baseline confirm-baseline --match 'confirm-*'

set -u
cd "$(dirname "$0")/.."

run() {
    local name=$1
    shift
    echo "=== $name: $*"
    PYTHONPATH=src .venv-gpu/bin/python -u -m totbb.crossval \
        --manifest captures/manifest.csv --k 5 --seeds 1 2 --device cuda --purge 0.85 \
        --out "runs/cv-$name" --resume "$@" >> "runs/cv-$name.log" 2>&1
    echo "    exit $?"
}

run confirm-baseline
run confirm-epochs20 --stage2-epochs 20
run confirm-combined --stage2-epochs 20 --stage2-schedule cosine --label-smoothing 0.1 --weight-decay 0.01
