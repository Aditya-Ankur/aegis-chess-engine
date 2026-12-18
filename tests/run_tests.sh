#!/bin/sh
# Runs every correctness test. Usage:  sh tests/run_tests.sh   (from anywhere)
set -e
cd "$(dirname "$0")/.."
HIDDEN="${HIDDEN:-512}"
make -s HIDDEN="$HIDDEN"
echo "== perft (move generator) =="; ./chess test 4 | tail -2
OUT="${TMPDIR:-/tmp}"
for t in pseudo_test hash_test rep_test; do
    echo "== $t =="
    g++ -std=c++17 -O2 -I. tests/$t.cpp bitboard.cpp position.cpp movegen.cpp -o "$OUT/$t"
    "$OUT/$t"
done
if python3 -c "import numpy" 2>/dev/null; then
    echo "== nnue_test (incremental accumulators == from-scratch evaluation) =="
    python3 nnue/make_random_net.py "$OUT/random_net.bin" "$HIDDEN" >/dev/null
    g++ -std=c++17 -O2 -march=native -DNNUE_HIDDEN="$HIDDEN" -I. tests/nnue_test.cpp bitboard.cpp position.cpp movegen.cpp nnue.cpp -o "$OUT/nnue_test"
    "$OUT/nnue_test" "$OUT/random_net.bin"
else
    echo "== nnue_test skipped (numpy not installed) =="
fi
echo "== bench (search fingerprint, classical eval; expected: nodes 91525) =="; ./chess bench 8 | tail -1
