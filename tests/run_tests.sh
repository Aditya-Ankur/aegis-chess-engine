#!/bin/sh
# Runs every correctness test. Usage:  sh tests/run_tests.sh   (from anywhere)
set -e
cd "$(dirname "$0")/.."
HIDDEN="${HIDDEN:-512}"
if command -v make >/dev/null 2>&1; then
    make -s HIDDEN="$HIDDEN"
else
    g++ -std=c++17 -O3 -march=native -DNDEBUG -DNNUE_HIDDEN="$HIDDEN" -Wall -Wextra -pthread \
        main.cpp bitboard.cpp position.cpp movegen.cpp eval.cpp see.cpp tt.cpp movepick.cpp \
        search.cpp uci.cpp nnue.cpp datagen.cpp params.cpp -o chess
fi
echo "== perft (move generator) =="; ./chess test 4 | tail -2
OUT="${TMPDIR:-/tmp}"
for t in pseudo_test hash_test rep_test; do
    echo "== $t =="
    g++ -std=c++17 -O2 -I. tests/$t.cpp bitboard.cpp position.cpp movegen.cpp -o "$OUT/$t"
    "$OUT/$t"
done
PY=""
for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import numpy" 2>/dev/null; then
        PY="$cand"
        break
    fi
done
if [ -n "$PY" ]; then
    echo "== nnue_test (v1, v2, v3 + mid-run net switch) =="
    "$PY" nnue/make_random_net.py "$OUT/random_v3.bin" --v3 --hidden 1024 --seed 23 >/dev/null
    "$PY" nnue/check_net.py --engine ./chess --net "$OUT/random_v3.bin" --epd tests/sweetspot_50.epd
    "$PY" nnue/make_random_net.py "$OUT/random_v1_$HIDDEN.bin" "$HIDDEN" >/dev/null
    "$PY" nnue/make_random_net.py "$OUT/random_v2_screlu_1024.bin" --v2 --hidden 1024 --arch screlu --seed 7 >/dev/null
    "$PY" nnue/make_random_net.py "$OUT/random_v2_pairwise_1024.bin" --v2 --hidden 1024 --arch pairwise --seed 11 >/dev/null
    g++ -std=c++17 -O2 -march=native -DNNUE_HIDDEN="$HIDDEN" -I. tests/nnue_test.cpp bitboard.cpp position.cpp movegen.cpp nnue.cpp -o "$OUT/nnue_test"
    "$OUT/nnue_test" "$OUT/random_v1_$HIDDEN.bin" "$OUT/random_v2_screlu_1024.bin" "$OUT/random_v2_pairwise_1024.bin" "$OUT/random_v3.bin" "$OUT/random_v1_$HIDDEN.bin"
else
    echo "== nnue_test skipped (numpy not installed) =="
fi
echo "== bench (search fingerprint, classical eval; expected: nodes 91525) =="; ./chess bench 8 | tail -1
