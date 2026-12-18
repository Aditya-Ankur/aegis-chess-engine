# Aegis — C++ NNUE Chess Engine

A UCI chess engine written from scratch in C++17 with bitboard move generation, Lazy SMP alpha-beta search, an AVX2-accelerated quantized SCReLU NNUE evaluation, self-play data generation, and SPRT/SPSA search tuning.

---

## Benchmarks & Strength

# **~3249 Elo**

Matched in Cute Chess GUI against **Stockfish 19** (`UCI_LimitStrength = true`, `UCI_Elo = 3190`, `1 Thread`, `128 MB Hash`, `60s + 0.6s` / `40/60+0.6` TC) using 50 ECO-balanced openings (`A–E`, `sweetspot_50.epd`, `8` games/opening with colors swapped):

* **400 games `118 - 52 - 230`, score `0.583`):** `+59.0 +/- 19.8` Elo vs. Stockfish `3190` (*`~3249` Elo** on SF `UCI_Elo` scale, `DrawRatio: 57.5%`)
* **White `200` games):** `+72 -18 =110` (`63.5%`)
* **Black `200` games):** `+46 -34 =120` (`53.0%`)

---

## Architecture & Technologies

### 1. Board Representation & Move Generation
* **Bitboards & Magic Bitboards:** `uint64_t` bitboards with Carry-Rippler magic tables (`RookTable[102400]`, `BishopTable[5248]`) seeded via deterministic `xorshift64*` PRNG, plus precomputed `PawnAttacks`, `KnightAttacks`, `KingAttacks`, `BetweenBB`, and `LineBB`.
* **Incremental State Stack (`StateInfo`):** 64-entry mailbox + bitboards, incremental Zobrist `key` and `pawnKey`, castling masks, en-passant legality validation, check/pin bitboards, 2-fold/3-fold repetition detection, and `DirtyPiece` tracking (up to 3 changed pieces per move).
* **Split Pseudo-Legal Generator:** Separate `CAPTURES` (captures + queen promotions) and `QUIETS` generation, check evasion filtering, independent `isPseudoLegal()` validator for TT/killer moves, and `perft` / `divide` verification (`>100 Mnps` on perft).

### 2. NNUE Evaluation (`AEGISNN1`)
* **Topology:** `768 -> 512 x 2 -> 8` (`2 x 6 x 64` perspective inputs with vertical rank flip `sq ^ 56` for Black, shared layer-1 accumulator of `512` `int16` values per side, **SCReLU** activation `clamp(x, 0, 1)^2`, and `8` piece-count output buckets).
* **Quantization:** `QA = 255` (accumulator, clipped at `±1.98`), `QB = 64` (output weights clipped at `|w * QB| <= 127`), `SCALE = 400` centipawns.
* **Inference:** Lazy per-ply `AccumulatorStack` (updates only when evaluated) with AVX2 SIMD (`_mm256_mullo_epi16` + `_mm256_madd_epi16`) and an exact scalar fallback (`nn.bin`, `803,904` bytes), plus 50-move clock score damping `(200 - min(halfmove, 100)) / 200`).

### 3. Search & Move Ordering
* **Parallelism & Driver:** Lazy SMP (`ThreadPool`) with depth-skipping helpers, Iterative Deepening, and Aspiration Windows (`AspDelta = 19`).
* **Transposition Table (`TT`):** Cache-aligned 32-byte clusters of 3 entries, 128-bit index scaling, ply-adjusted mate scores (`MATE = 31000`), and age/depth replacement.
* **Move Ordering (`MovePicker`):** Staged lazy selection sort (`TT move` → good captures (`SEE >= 0` by `MVV + captureHist`) → `2` killers → quiet moves by `2*butterfly + 2*cont[0] + cont[1]` → bad captures), with gravity-damped history tables (`MAX_HISTORY = 16384`).
* **Pruning & Extensions:**
  * Internal Iterative Reduction (`depth >= 4`, no TT move)
  * Reverse Futility Pruning (`RfpMargin = 87`, `RfpImproving = 64`)
  * Null-Move Pruning (`NmpBase = 2`, `NmpDepthDiv = 3`, `NmpEvalDiv = 197`)
  * Late Move Pruning (`LmpBase = 5`), Futility Pruning (`FutBase = 102`, `FutMult = 92`), SEE Pruning (`SeeNoisyMult = 99`, `SeeQuietMult = 58`), and History Pruning (`HistPruneMult = 2935`)
  * Late Move Reductions (`LmrQuietBase = 73`, `LmrQuietDiv = 227`, `LmrNoisyDiv = 324`, `LmrHistDiv = 8223`)
  * Singular Extensions (`SingularMult = 2`, multi-cut, and `-1` negative extensions) + Check Extensions
  * `UseTtPv = true`, `UseCorrHist = true` (`16384`-entry pawn correction history, `±64` cp cap)
  * `UseProbCut = false`, `UseHistPrune = true`, `UseNodeTM = false` (confirmed via `tests/sprt.py` ablation)
* **Quiescence Search:** Delta pruning, SEE capture filtering, and losing captures searched when giving check.

---

## NNUE Training & Tuning Workflow

### 1. Data Generation & Training (~90M Positions, ~2.92GB of data Across 2 Generations)
* **Generation 0 (`nn_gen0.bin`, `803,904` bytes):** Trained on `~30M` quiet self-play positions (`985 MB`, `32` bytes/record) generated with the classical evaluation (`./chess datagen`).
* **Generation 1 (`gen1.bin` → `nn.bin`, `803,904` bytes):** Generated `60,001,569` quiet positions (`1,920,050,208` bytes / `1.92 GB`, `32` bytes/record) using the gen-0 network (`./chess datagen --eval nn_gen0.bin`), then retrained from scratch to produce `nn.bin`.
* **Training (`nnue/train.py` on Google Colab GPU):** GPU-resident PyTorch trainer with fp16 AMP, cosine LR decay, and mixed target `lam * sigmoid(score / 400) + (1 - lam) * result`.
* **Verification:** Checked exact integer parity (`200/200` matches, `0 cp` max diff) with `nnue/check_net.py`.

### 2. Search Ablation & SPSA Tuning
* **Feature toggles (`tests/sprt.py`):** Kept `UseTtPv`, `UseCorrHist`, and `UseHistPrune`; disabled `UseProbCut` and `UseNodeTM`.
* **SPSA parameter tuning (`tests/spsa.py`):** Tuned all 21 search margins (`spsa_state.json`: `2,178` iterations = `4,356` games) and baked the final values into `params.h` (`params.txt`).

---

## Build & Run

```bash
g++ -std=c++17 -O3 -march=native -DNDEBUG -DNNUE_HIDDEN=512 -Wall -Wextra -pthread \
    -o chess.exe main.cpp bitboard.cpp position.cpp movegen.cpp eval.cpp see.cpp \
    tt.cpp movepick.cpp search.cpp uci.cpp nnue.cpp datagen.cpp params.cpp
```
---
I did include `./chess.exe` with `nn.bin` as evalfile in this repository.
