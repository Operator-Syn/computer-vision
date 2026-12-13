#!/usr/bin/env bash
# Group 5-fold sweep of regularisation settings on the public silhouette dataset.
#
# Every configuration runs on the same five folds, so differences between rows are
# differences between recipes and not between splits. One seed per configuration:
# the five folds already give five draws, and the table reports their spread.
#
# Run from anywhere; it changes into the repository root. It uses the GPU
# environment (.venv-gpu, see docs/method/04-pipeline.md), takes roughly 7 minutes per
# configuration (about 3 with the cached input pipeline), and writes one directory per
# configuration under runs/regularisation-sweep/ plus summary.txt. JOBS=2 runs two configurations at
# once; see the settings below. Start it in the background:
#
#     mkdir -p runs/regularisation-sweep/logs && nohup scripts/cv_sweep.sh > runs/regularisation-sweep/logs/run.log 2>&1 &
#
# A killed sweep is resumed by running it again. Every configuration is called
# with --resume, which reuses a finished (fold, seed) run only when its fingerprint
# (recipe, seed, purge, fold and the exact frames in every set) matches, so a
# completed configuration costs seconds and a changed recipe is refused, not
# spliced in. There is deliberately no separate skip based on cv.json.
#
# Read the summary against the noise floor it prints, not against the best row.

set -u
cd "$(dirname "$0")/.."

# Settings, all optional. JOBS is how many configurations run at once. Two at once finishes
# sooner than one after the other and gives identical results (checked run for run), and two
# is also the memory ceiling: a run holds about 1.8 GB and the desktop leaves roughly 4 GB
# free. MIN_FREE_MB stops a launch when free memory is lower.
# RUNS and CV_EXTRA exist so the scheduling can be tested on a scratch directory with a tiny
# recipe (for example CV_EXTRA="--stage1-epochs 1 --stage2-epochs 1"); leave them unset.
JOBS=${JOBS:-1}
RUNS=${RUNS:-runs/regularisation-sweep}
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
        --manifest captures/manifest.csv --k 5 --seeds 0 --device cuda \
        --out "$RUNS/cv-$name" --resume $CV_EXTRA "$@" >> "$RUNS/logs/cv-$name.log" 2>&1
    echo "    exit $? ($name)"
}

# The leak, measured: the same recipe with and without the near-twin purge.
launch baseline-nopurge
launch baseline --purge 0.85

# One change at a time, all purged, all against `baseline`.
launch epochs20 --purge 0.85 --stage2-epochs 20
launch smoothing0.1 --purge 0.85 --label-smoothing 0.1
launch decay0.01 --purge 0.85 --weight-decay 0.01
launch dropout0.5 --purge 0.85 --head-dropout 0.5
launch cosine20 --purge 0.85 --stage2-epochs 20 --stage2-schedule cosine

# Everything that helped on its own, together.
launch combined --purge 0.85 --stage2-epochs 20 --stage2-schedule cosine \
    --label-smoothing 0.1 --weight-decay 0.01

wait  # every launched configuration, before the summary reads their results

PYTHONPATH=src RUNS="$RUNS" .venv-gpu/bin/python - <<'PY' | tee "$RUNS/summary.txt"
import json
import os
from pathlib import Path

rows = []
for path in sorted(Path(os.environ["RUNS"]).glob("cv-*/cv.json")):
    record = json.loads(path.read_text())
    per_fold = {}
    for run in record["runs"]:
        per_fold.setdefault(run["fold"], []).append(run["accuracy"])
    folds = [sum(values) / len(values) for _, values in sorted(per_fold.items())]
    scored = sum(fold["test"] for fold in record["folds"])
    rows.append((path.parent.name[3:], record["accuracy_mean"], record["accuracy_std"],
                 record["macro_f1_mean"], scored, folds))

baseline = next((row[1] for row in rows if row[0] == "baseline"), None)
print(f"{'configuration':18s} {'accuracy':>9s} {'sd':>7s} {'macro-F1':>9s} {'test frames':>12s} {'vs baseline':>12s}   per fold")
for name, mean, sd, f1, scored, folds in rows:
    delta = "" if baseline is None or name == "baseline" else f"{(mean - baseline) * 100:+.2f} pts"
    print(f"{name:18s} {mean:9.4f} {sd:7.4f} {f1:9.4f} {scored:12d} {delta:>12s}   {' '.join(f'{v:.3f}' for v in folds)}")
print()
print("A difference smaller than the fold-to-fold sd divided by sqrt(5) is not distinguishable from noise.")
PY
