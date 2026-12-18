# Aegis chess engine (C++17) - Parts 1 to 5

**NNUE workflow (data generation, Colab training, using the net): see NNUE_GUIDE.md**
**Testing / tuning (SPRT, SPSA, new search techniques): see TUNING_GUIDE.md**

## Build and run
    make                 # needs g++ with C++17; produces ./chess
    ./chess              # starts the UCI engine (what a chess GUI runs)
    ./chess test 5       # perft suite (move generator correctness)
    ./chess perft 5 [fen]   /   ./chess divide 4 [fen]
    ./chess datagen --help  # self-play training-data generator (see NNUE_GUIDE.md)
    ./chess bench 8      # fixed-depth search benchmark (1 thread, classical eval); must print exactly 91525 nodes
    ./chess params       # all tunable search parameters (name, value, min, max)
                         # (any change to search behaviour changes this number on purpose)
    sh tests/run_tests.sh   # every correctness test

## Files

### Foundation (Part 1)
| File | What it does |
|---|---|
| types.h | Colors, pieces, squares, directions, castling rights, and the 16-bit move encoding (from, to, 4-bit flag). |
| prng.h | Tiny deterministic random generator, used for magic-number search and Zobrist keys. |
| bitboard.h / .cpp | 64-bit board sets: file/rank masks, bit tricks, shift(), pawn/knight/king attack tables, magic bitboards for rook/bishop/queen attacks, BetweenBB / LineBB tables. |
| position.h / .cpp | The game state: piece placement, side to move, castling, en passant, Zobrist hash. FEN in/out, makeMove/unmakeMove, null move, check and pin detection, isLegal(), repetition detection. |
| movegen.h / .cpp | Move generation (CAPTURES / QUIETS / ALL), legal filtering, UCI move parsing, and isPseudoLegal() for validating TT/killer moves from other positions. |
| main.cpp | Entry point. No arguments = UCI mode. Also the perft / divide / test / bench / datagen commands. |
| perft.h | Declarations for the perft helpers used by main.cpp and uci.cpp. |

### Search and evaluation (Part 2)
| File | What it does |
|---|---|
| score.h | Score constants: INF, MATE, mate-distance convention. |
| history.h | (Part 3) Learned move-ordering tables: butterfly, continuation and capture history, killers; plus the per-ply StackEntry. |
| eval.h / .cpp | evaluate(): placeholder material + piece-square tables. The only eval entry point; Part 4 swaps in NNUE here. Also insufficientMaterial(). |
| see.h / .cpp | Static Exchange Evaluation: does a capture sequence on a square win or lose material? |
| tt.h / .cpp | Transposition table: 32-byte clusters of 3 entries, aging-based replacement, mate-score adjustment. |
| movepick.h / .cpp | Staged move picker (TT move, good captures, killers, quiets by history, bad captures). Part 3: orders quiets by butterfly+continuation history, captures by MVV+capture history, supports skipQuiets(), and in quiescence also offers losing captures so the search can try the ones that give check. |
| search.h / .cpp | Part 3 rewrite (Part 4: evaluation goes through the NNUE accumulator stack; every thread pool can own its TT; Part 5: parameters from params.h, ttPv, correction history, ProbCut, history pruning, node-based time management). Searcher (one per thread): iterative deepening, aspiration windows, PVS, quiescence, plus reverse futility, null-move pruning, late move reductions, late move pruning, futility and SEE pruning, internal iterative reduction, singular extensions, history updates. ThreadPool: Lazy SMP (shared TT), time management. |
| uci.h / uci.cpp | UCI protocol loop (uci, isready, position, go, stop, setoption Hash / Threads / Move Overhead, ...) running the search on its own thread, plus the bench command. |
| Makefile | Build rules. |

### Tuning (Part 5)
| File | What it does |
|---|---|
| params.h / params.cpp | Every search margin as a run-time UCI option, switches for the new techniques, loading of `params.txt`. |
| tests/sprt.py | Sequential probability ratio test: plays games until a change is statistically accepted or rejected. |
| tests/spsa.py | SPSA tuner: tunes all parameters at once by playing games; writes `params.txt`. |
| tests/matchlib.py | Shared game-playing code for sprt.py / spsa.py. |
| TUNING_GUIDE.md | The workflow and what was verified. |

### NNUE (Part 4)
| File | What it does |
|---|---|
| nnue.h / nnue.cpp | The network: file loading, lazily updated incremental accumulators, AVX2 SCReLU dot product (scalar fallback gives identical results). `evaluate` in the search uses it when a network is loaded. |
| datagen.h / datagen.cpp | `./chess datagen`: multi-threaded self-play that writes 32-byte training records to datagen.bin. |
| nnue/nnue_format.py | Record layout, input numbering, quantisation, network file format, integer reference implementation (the single source of truth shared with the C++). |
| nnue/train.py | PyTorch trainer (GPU-resident data, decoded on the GPU), writes nn.bin + checkpoint.pt after every epoch. |
| nnue/train_colab.ipynb | Ready-to-run Colab notebook around train.py. |
| nnue/check_net.py | Verifies the engine evaluates nn.bin exactly like the Python reference. |
| nnue/make_random_net.py | Writes a random (untrained) net, used by the tests. |
| NNUE_GUIDE.md | Step-by-step workflow and expectations. |

### Tests (tests/)
| File | What it does |
|---|---|
| run_tests.sh | Builds and runs everything below. |
| pseudo_test.cpp | Checks isPseudoLegal() against the generator on 67M candidate moves. |
| hash_test.cpp | Plays random games; the incremental Zobrist key must equal a from-scratch key, and unmake must restore everything. |
| rep_test.cpp | Repetition detection and null-move round trips. |
| match.py | Plays games against Stockfish (python-chess) and prints a rough Elo. |
| duel.py | Plays two engines (or two settings, e.g. `--new-option EvalFile=nn.bin --old-option EvalFile=none`) against each other and prints the Elo difference with a 95% error bar. |
| nnue_test.cpp | Checks that incremental NNUE accumulators equal a from-scratch evaluation (random games with promotions, castling, en passant, null moves). |

## Testing against another engine
    SF=/path/to/stockfish OURS=./chess python3 tests/match.py 0.1 10 2400 2600 2800   # vs Stockfish (UCI_LimitStrength)
    python3 tests/duel.py ./chess_new ./chess_old --seconds 0.1 --pairs 25            # new version vs old version

## UCI options
    Hash (MB, default 64)   Threads (default 1; Lazy SMP)   Move Overhead (ms, default 10)
    EvalFile (path to an NNUE network, or 'none'; nn.bin in the working directory is loaded automatically)
    + 21 search parameters and 5 UseXxx switches (see ./chess params and TUNING_GUIDE.md); params.txt in the working directory is loaded automatically
