# Aegis

I built Aegis, a C++17 chess engine, to explore how much playing strength I could gain by changing the neural network while keeping the same search. I tested three builds against Stockfish 19 in Cute Chess.

## My approximate Elo estimates

I use **Stockfish 19 at UCI Elo 3190** as an assumed reference for my three 100-game matches. My Cute Chess summaries don't show the strength settings, so these estimates depend on that assumption. I haven't established an independent rating for any build.

## **≈ 3380 Elo · Aegis + Stockfish 19 NNUE**

I paired my Aegis search with Stockfish 19’s pretrained network and NNUE inference code. This was my strongest result at **75/100**.

## **≈ 3277 Elo · Aegis Distill 130M**

I trained my own V3 network on 130 million positions using Stockfish 19 as the teacher. I scored **62.5/100** with this build, which runs independently of Stockfish.

## **≈ 3234 Elo · Aegis V3 E4 Endgame**

I used my original 1,024-unit V3 network from epoch four and added Syzygy endgame probing. I scored **56.5/100** with this build.

## How I estimated the ratings

I added each Elo difference reported by Cute Chess to 3190 and rounded to the nearest ten. I counted each draw as half a point. The error bars below describe the match results alone. They exclude uncertainty about the reference rating.

| My build against Stockfish 19 | Wins | Losses | Draws | Score | Reported Elo difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Aegis + Stockfish 19 NNUE](sf19/results/README.md#cute-chess-at-30--06) | 54 | 4 | 42 | 75.0% | +190.8 ± 52.8 |
| Aegis Distill 130M | 36 | 11 | 53 | 62.5% | +87.2 ± 47.1 |
| Aegis V3 E4 Endgame | 30 | 17 | 53 | 56.5% | +44.1 ± 48.6 |

I played the hybrid match at 30 seconds plus 0.6 seconds per move. I don't have the clocks in the other two summaries. I included adjudicated results in all three scores, including five draws I declared manually in the Distill match.

### My separate fastchess results

I also tested the hybrid and Distill builds with Stockfish’s strength limit confirmed at 3190. I used one thread per engine and played each [opening](tests/Aegis_Competitive_100.epd) twice with colors reversed. I kept these shorter matches separate from the estimates above.

| My build | Opponent | Clock | Wins | Losses | Draws | Score | Reported Elo difference |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Hybrid](sf19/results/README.md) | Stockfish 19, UCI 3190 | 4 + 0.08 s | 28 | 7 | 13 | 71.9% | +163.0 ± 77.7 |
| [Distill 130M](nnue/distill/130m.md) | Stockfish 19, UCI 3190 | 4 + 0.08 s | 20 | 12 | 16 | 58.3% | +58.4 ± 62.5 |
| [Hybrid](sf19/results/README.md) | V3 E4 Endgame | 1 + 0.02 s | 28 | 2 | 8 | 84.2% | +290.8 ± 119.1 |

## How I build and run Aegis

On Windows, I run PowerShell from the repository root with MinGW GCC 15.2. I use a compiler that supports `#embed` and build for the local CPU.

| Build | My PowerShell command | My Cute Chess setup |
| --- | --- | --- |
| Aegis + Stockfish 19 NNUE | `.\build.ps1 -SF19` | I [set up the official weights](sf19/README.md) before building and keep `nn-1a298aa575a0.nnue` beside the executable. |
| Aegis Distill 130M | `.\build.ps1 -Distill` | I keep `EvalFile` set to `embedded` for the trained student. |
| Aegis V3 E4 Endgame | `.\build.ps1 -V3E4 -Syzygy` | I keep `EvalFile` set to `embedded` for my original V3 network. |

I add each executable as a separate UCI engine in Cute Chess.

### [Download the 3–5 piece Syzygy tablebases (ZIP)](https://codeload.github.com/andygun111/syzygy-3-4-5-piece-tablebases/zip/77385b3d79b6244d3364eae961cd9b9704f75826)

I keep the 290 optional tablebase files separate from the repository. They take about 984 MB after extraction. I extract the ZIP, rename the inner `files` folder to `syzygy`, and put it beside the executable. If I keep the tables elsewhere, I set `SyzygyPath` in Cute Chess to the folder containing the `.rtbw` and `.rtbz` files.

I can also run `python -B tests/install_syzygy.py` from the repository root to download missing tables and verify all 290 files in `syzygy/` against my [SHA-256 manifest](tests/syzygy.sha256). I use these [endgame checks](tests/endgame_e4/README.md) to confirm probing works.

On Linux, I run `make` and then `./chess` from the repository root. I use the original [Aegis network](nn.bin) by default. To switch to V3, I set `EvalFile` to the absolute path of `nn_best_v3.bin`.

## How I built the engine

- **Move generation.** I represent the [position](position.cpp) with bitboards, update Zobrist keys incrementally and use magic bitboards for sliding pieces. I generate [captures and quiet moves](movegen.cpp) in separate stages.
- **Search.** I use the same [search](search.cpp) in all three builds. I combine iterative deepening, aspiration windows, principal variation search, late move reductions, correction history and Lazy SMP.
- **Evaluation.** I support AEGISNN1 through AEGISNN3 in my [native evaluator](nnue.cpp). For V3, I added threat features and a residual evaluation branch to a king-bucketed network. In the hybrid, I use an [adapter](sf19/bridge.cpp) to update Stockfish’s evaluator as pieces move and convert its output to Aegis search units.
- **Training.** I used Aegis self-play and converted Leela Chess Zero T80 positions in my [PyTorch trainer](nnue/train.py). I documented the [V3 architecture](nnue/v3.md), [training audit](nnue/training_audit.md) and conversion details for the [47M](lc0_t80_47m.json) and [23M](lc0_t80_23m.json) datasets. I keep the raw data outside the repository. My notebooks cover [V3 training](nnue/train_v3.ipynb) and [distillation](nnue/train_distill.ipynb).

## How I verify a build

I check move generation, hashing, repetition and incremental evaluation. I also compare the embedded network’s scores with my Python integer reference. For V3 E4 Endgame, I run the following commands with NumPy and python-chess installed.

```powershell
.\Aegis-V3-E4-Endgame.exe test 4
.\tests\run_tests.ps1 -Binary (Resolve-Path .\Aegis-V3-E4-Endgame.exe).Path
python -B nnue/check_net.py --engine .\Aegis-V3-E4-Endgame.exe --embedded --net nn_best_v3.bin --epd tests/sweetspot_50.epd
