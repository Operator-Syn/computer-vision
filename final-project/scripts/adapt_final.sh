#!/usr/bin/env bash
# The network's adaptation curve on the test half, scored once.
#
# Two recipes were fixed on the validation half before any test frame was scored, so the choice cannot
# follow the result:
#
#   A  the validation winner of two selection rounds (scripts/adapt_select.sh): rate 1e-5, 10 epochs,
#      one trailing block opened. Of twelve recipes it changed the base model least and scored best.
#   B  the provisional recipe the harness started with: rate 1e-4, 10 epochs, eight blocks opened. It
#      shows what adapting in the usual way costs on this task.
#
# N runs from 0 (the base model unchanged) to the whole pool, ten draws for every size below it. The
# two recipes run side by side on the GPU.
#
#     BASE=/path/to/repo/runs/single-split/final RUNS=/path/to/repo/runs/adaptation bash scripts/adapt_final.sh

set -u
BASE=${BASE:-runs/single-split/final}
RUNS=${RUNS:-runs/adaptation}
mkdir -p "$RUNS/logs"

run() {
    local name=$1 lr=$2 blocks=$3
    echo "=== $name"
    PYTHONPATH=src .venv-gpu/bin/python -u -m totbb.training.adapt cnn \
        --base-run "$BASE" --manifest captures/manifest.csv --on test --device cuda \
        --lr "$lr" --epochs 10 --unfreeze-blocks "$blocks" \
        --out "$RUNS/$name" > "$RUNS/logs/$name.log" 2>&1
    echo "    exit $? ($name)"
}

run cnn-a-lr1e-5-u1-test 1e-5 1 &
run cnn-b-lr1e-4-u8-test 1e-4 8 &
wait
