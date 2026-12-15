#!/bin/bash
# Launch the paper's minimal ablation (tier "minimal" in ablation.py) on this Mac, in the background.
#
#   scripts/ablation/run_minimal.sh on|off [OUT_ROOT]
#
#   on|off    SOM empty-slot borrowing (--som_borrow) for every SOM arm; pick it from the G20 pilot.
#   OUT_ROOT  default: SOMtoy/runs/minimal_wind_g2000 (fixed, so a resume on another day finds it).
#             Re-running with the same arguments resumes: finished runs are skipped and stage 2
#             reuses distance_choice.txt. A second runner on the same OUT_ROOT is refused.
#
# What it runs (wind, 2,000 returned genomes, N = 45 everywhere, 10 replicates, 110 runs):
#   stage 1  isl_3x15 isl_5x9 isl_9x5  map_9x5 map_3x3c5  cel_5x9 (45 islands of 1)
#            som_1x3_{scaled,raw,inclusion}
#   stage 2  som_3x3_<best> som_5x9_<best>, at the distance chosen from the 1x3 arms
#            (rule in ablation.py choose_distance; written to OUT_ROOT/distance_choice.txt)
#
# Plain EXAMM in every run: --is_sweet 0 --is_harada_selection 0 (checked before launch), default
# (Xavier) weight initialisation.
# Settings: 4 threads x 2 runs at a time (as the baselines and the pilot), the sanitizer-free
# binary from build_noasan, copied into OUT_ROOT so a rebuild during the batch changes nothing.
# The batch waits until no other examm_mt runs on this machine (the borrowing pilot) and keeps the
# Mac awake (caffeinate). It survives closing the terminal.
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RUNS=~/Desktop/dsci650/HPC/som-neuroevolution/SOMtoy/runs
BORROW=${1:-}
OUT=${2:-$RUNS/minimal_wind_g2000}
BUILD=${EXAMM_MT:-$REPO/build_noasan/multithreaded/examm_mt}

if [ "$BORROW" != on ] && [ "$BORROW" != off ]; then
    echo "usage: $0 on|off [OUT_ROOT]   (on|off = --som_borrow for the SOM arms)" >&2
    exit 2
fi
if [ ! -x "$BUILD" ]; then
    echo "no examm_mt at $BUILD; build it (ABLATION_PLAN.md, 'Faster binary')" >&2
    exit 1
fi

# Plain EXAMM: SWEET and Harada stay off in every run. ablation.py pins them (PURE_EXAMM); refuse
# to launch if any command of the batch lacks them.
PINNED="--is_sweet 0 --is_harada_selection 0"
CMDS=$(python3 "$REPO/scripts/ablation/ablation.py" minimal "$OUT" --borrow "$BORROW" --dry-run 2>/dev/null)
if [ -z "$CMDS" ]; then
    echo "nothing left to run in $OUT (every run has finished)"
    exit 0
fi
if printf '%s\n' "$CMDS" | grep -v -q -- "$PINNED"; then
    echo "refusing to launch: a minimal-tier command does not pin '$PINNED'" >&2
    exit 1
fi

mkdir -p "$OUT"
if [ ! -x "$OUT/examm_mt" ]; then
    cp -p "$BUILD" "$OUT/examm_mt"
    echo "binary: copied $BUILD -> $OUT/examm_mt"
else
    echo "binary: reusing $OUT/examm_mt (frozen at the first launch)"
fi

LOG="$OUT.log"
cd "$REPO"
nohup python3 scripts/ablation/ablation.py minimal "$OUT" \
    --borrow "$BORROW" --examm "$OUT/examm_mt" --threads 4 --slots 2 --wait-for-idle \
    >> "$LOG" 2>&1 < /dev/null &
PID=$!
nohup caffeinate -i -w "$PID" > /dev/null 2>&1 &   # keeps the Mac awake until the runner exits
echo "started (pid $PID), log: $LOG"
echo "watch:  tail -f $LOG"
echo "stop:   kill $PID   (stops its EXAMM runs too; unfinished runs are re-run on restart)"
echo "resume: $REPO/scripts/ablation/run_minimal.sh $BORROW $OUT"
