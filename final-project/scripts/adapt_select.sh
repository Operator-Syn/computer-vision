#!/usr/bin/env bash
# Choose the adaptation recipe for the network, on the validation half only.
#
# The adaptation curve fine-tunes the single-split base model on N frames from the held-out pool and
# scores the result. Its settings (learning rate, epochs, how many blocks to open) are not tuned
# anywhere yet, so this sweep picks them, and it must do so without looking at the test half: every
# invocation scores the validation frames (--on validation). The test half is scored once, after the
# choice, by scripts/adapt_final.sh.
#
# Eight recipes cross two learning rates, two epoch counts and two depths, each at three sizes of N
# (10, 40 and 160) with three draws, so a recipe that only helps at one size shows up. A recipe is
# chosen by its mean validation accuracy across those cells.
#
# LRS, EPOCHS and BLOCKS replace the default values, so a second round can extend the search where the
# first round's winner sat on its edge (RUNS then names a new folder).
#
# Run from a frozen copy of the repository, on the GPU:
#
#     RUNS=/path/to/repo/runs/adaptation-select bash scripts/adapt_select.sh

set -u
BASE=${BASE:-runs/single-split/final}
RUNS=${RUNS:-runs/adaptation-select}
mkdir -p "$RUNS/logs"

for lr in ${LRS:-1e-4 3e-4}; do
    for epochs in ${EPOCHS:-10 20}; do
        for blocks in ${BLOCKS:-4 8}; do
            name="lr${lr}-e${epochs}-u${blocks}"
            echo "=== $name"
            PYTHONPATH=src .venv-gpu/bin/python -u -m totbb.training.adapt cnn \
                --base-run "$BASE" --manifest captures/manifest.csv --on validation --device cuda \
                --n 10 40 160 --draws 3 --lr "$lr" --epochs "$epochs" --unfreeze-blocks "$blocks" \
                --out "$RUNS/$name" > "$RUNS/logs/$name.log" 2>&1
            echo "    exit $?"
        done
    done
done

PYTHONPATH=src .venv/bin/python - "$RUNS" <<'PYEOF'
import json, statistics, sys
from pathlib import Path

rows = []
for path in sorted(Path(sys.argv[1]).glob("*/curve.json")):
    curve = json.loads(path.read_text())
    cells = curve["methods"][0]["summary"]
    by_n = {row["n"]: row["accuracy_mean"] for row in cells}
    rows.append((statistics.mean(by_n.values()), path.parent.name, by_n))
print(f"{'recipe':22s} {'mean':>7s} " + " ".join(f"N={n:<4d}" for n in sorted(rows[0][2])))
for mean, name, by_n in sorted(rows, reverse=True):
    print(f"{name:22s} {mean:7.4f} " + " ".join(f"{by_n[n]:.4f}" for n in sorted(by_n)))
PYEOF
