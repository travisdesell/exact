#!/bin/bash
# Smoke test: islands of one genome (cellular EA) must run to the end without a sanitizer report.
#
# An island of one genome is "full" but cannot supply two parents for intra-island crossover.
# Before the fix, every --island_size 1 run aborted with an AddressSanitizer heap-buffer-overflow
# in Island::copy_two_random_genomes.
#
# Run from the repository root after building examm_mt (the default build has ASan on):
#   scripts/tests/cellular_islands_smoke.sh [islands] [island_size] [max_genomes] [extra examm args...]
# Defaults: 45 islands of 1 genome, 245 genomes (about 200 evaluations), wind dataset.
# Example with Harada selection:
#   scripts/tests/cellular_islands_smoke.sh 45 1 245 --is_harada_selection 1
# (--is_sweet 1 is inert in examm_mt until SWEET's evaluating pool is wired up there, and with it
# set Harada is skipped too, so "--is_harada_selection 1 --is_sweet 1" runs plain selection.)
#
# Exits 0 when the run finishes and neither stdout nor stderr has an AddressSanitizer report.
# Prints the end-of-run count of intra-island crossovers redirected to inter-island crossover or mutation.

ISLANDS=${1:-45}
SIZE=${2:-1}
MAX_GENOMES=${3:-245}
shift 3 2>/dev/null || shift $#

EXAMM=build/multithreaded/examm_mt
if [ ! -x "$EXAMM" ]; then
    echo "missing $EXAMM: build it first (cd build && make -j8 examm_mt)"
    exit 2
fi

D=datasets/2020_wind_engine
OUT=${OUT:-test_output/cellular_smoke_${ISLANDS}x${SIZE}}
rm -rf "$OUT"
mkdir -p "$OUT"

timeout ${TIMEOUT:-1800} "$EXAMM" --number_threads 4 \
    --training_filenames $D/turbine_R80711_2017-2020_[1-9].csv $D/turbine_R80711_2017-2020_1[0-9].csv \
        $D/turbine_R80711_2017-2020_2[0-4].csv \
    --validation_filenames $D/turbine_R80711_2017-2020_2[5-9].csv $D/turbine_R80711_2017-2020_3[0-1].csv \
    --time_offset 1 \
    --input_parameter_names Ba_avg Rt_avg DCs_avg Cm_avg P_avg S_avg Cosphi_avg Db1t_avg Db2t_avg Dst_avg \
        Gb1t_avg Gb2t_avg Git_avg Gost_avg Ya_avg Yt_avg Ws_avg Wa_avg Ot_avg Nf_avg Nu_avg Rbt_avg \
    --output_parameter_names P_avg \
    --normalize min_max \
    --number_islands "$ISLANDS" --island_size "$SIZE" --max_genomes "$MAX_GENOMES" \
    --bp_iterations 5 --num_mutations 2 \
    --possible_node_types simple UGRNN MGU GRU delta LSTM \
    --output_directory "$OUT" \
    --std_message_level WARNING --file_message_level INFO \
    "$@" > "$OUT/stdout.txt" 2> "$OUT/stderr.txt"
STATUS=$?

grep -rh "intra-island crossover drawn on an island of fewer than 2 genomes" "$OUT" 2>/dev/null | tail -1

if grep -q AddressSanitizer "$OUT/stdout.txt" "$OUT/stderr.txt"; then
    echo "FAIL: AddressSanitizer report, see $OUT/stderr.txt"
    exit 1
fi
if [ $STATUS -ne 0 ]; then
    echo "FAIL: examm_mt exited with status $STATUS (124 = timeout), see $OUT/stderr.txt"
    exit 1
fi
echo "PASS: ${ISLANDS}x${SIZE}, $MAX_GENOMES genomes, no sanitizer report"
