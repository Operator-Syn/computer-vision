# Shared by every cross-validation script in this folder. Source it; do not run it.
#
#     EXPERIMENT=trial-grid          # the folder under runs/ this script owns (required)
#     SEEDS="0"                      # seeds for every configuration (default 0)
#     FIXED_ARGS=""                  # arguments every configuration gets (default none)
#     source "$(dirname "$0")/lib/grid.sh"
#     launch <name> [crossval options ...]
#     wait
#
# Why this exists. Seven scripts each carried their own copy of the launcher, so the layout of
# `runs/` was seven separate conventions, and a bug fixed in three of them survived in the fourth.
# The layout now lives here and nowhere else: results go to `runs/$EXPERIMENT/cv-<name>`, each
# configuration's log to `runs/$EXPERIMENT/logs/cv-<name>.log`, and a script writes nothing
# anywhere else. `RUNS` may be overridden to point at a scratch folder, but never at `runs` itself.
#
# Settings, all optional. JOBS is how many configurations run at once. Two at once finishes sooner
# than one after the other and gives identical results (checked run for run), and two is also the
# memory ceiling: a run holds about 1.8 GB and the desktop leaves roughly 4 GB free. MIN_FREE_MB
# stops a launch when free memory is lower. CV_EXTRA adds options to every configuration; it exists
# so the scheduling can be tested into a scratch folder with a tiny recipe (for example
# CV_EXTRA="--stage1-epochs 1 --stage2-epochs 1"), so leave it unset for a real run.

set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

: "${EXPERIMENT:?set EXPERIMENT (the folder under runs/) before sourcing lib/grid.sh}"
SEEDS=${SEEDS:-0}
FIXED_ARGS=${FIXED_ARGS:-}
JOBS=${JOBS:-1}
RUNS=${RUNS:-runs/$EXPERIMENT}
CV_EXTRA=${CV_EXTRA:-}
MIN_FREE_MB=${MIN_FREE_MB:-2500}

# The layout is a rule and not a default: refuse a folder that is `runs` itself, because results
# written there are exactly the flat layout this library exists to prevent.
case "${RUNS%/}" in
    runs | */runs)
        echo "error: RUNS=$RUNS would put results directly inside runs/." >&2
        echo "       Use runs/<experiment>, for example runs/$EXPERIMENT." >&2
        exit 2
        ;;
esac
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
    local name="$1"; shift
    echo "=== $name: $*"
    # $SEEDS, $FIXED_ARGS and $CV_EXTRA are left unquoted on purpose: each holds several words.
    PYTHONPATH=src .venv-gpu/bin/python -u -m totbb.training.crossval \
        --manifest captures/manifest.csv --k 5 --seeds $SEEDS --device cuda $FIXED_ARGS \
        --out "$RUNS/cv-$name" --resume $CV_EXTRA "$@" >> "$RUNS/logs/cv-$name.log" 2>&1
    echo "    exit $? ($name)"
}
