# Aegis + Stockfish 19 NNUE match record

2026-12-20. Fastchess, six concurrent games on eight physical cores,
one thread per engine. Both matches used Aegis_Competitive_100.epd,
reversed colors on every opening and the same five-piece Syzygy directory.
No score-based resign or draw adjudication. All 86 games parsed without
errors and ended normally. PGN player tags expand New and Old to the
engine names. New in both logs is Aegis + Stockfish 19 NNUE.

| Opponent | W / L / D | Score | Relative Elo from fastchess | Aegis White | Aegis Black |
| --- | --- | --- | --- | --- | --- |
| V3 E4 Endgame, 1+0.02 | 28 / 2 / 8 | 84.21% | +290.80 +/- 119.09 | 13 / 1 / 5 | 15 / 1 / 3 |
| Stockfish 19, UCI 3190, 4+0.08 | 28 / 7 / 13 | 71.88% | +162.99 +/- 77.72 | 16 / 2 / 6 | 12 / 5 / 7 |

The first match was a sequential test with early stopping. The second
was a fixed 24 pairs. Its reported interval extends below +110.
Neither establishes an absolute rating or a result at 30+0.6.

## Cute Chess at 30 + 0.6

The project owner separately reported this 100-game match against
Stockfish 19 at 30 seconds plus 0.6 seconds per move. It is recorded
from the GUI summary. The PGN, opening order, hardware settings and
Stockfish strength options were unavailable for independent verification.

| Aegis color | Wins | Losses | Draws | Score |
| --- | ---: | ---: | ---: | ---: |
| White | 26 | 2 | 22 | 74% |
| Black | 28 | 2 | 20 | 76% |
| Both | 54 | 4 | 42 | 75% |

Cute Chess reported a relative difference of +190.8 ± 52.8 Elo. Adjudication
accounted for 34 wins, three losses and 13 draws. The commands below
cover only the two fastchess matches.

## Speed and correctness checks

Depth 12, Kiwipete and every tenth entry of opening-suite.epd, 16 MiB
hash, one thread, two runs with hash cleared between positions.
V3 searched 587120 nodes in 389 and 379 ms. The hybrid searched 469321
nodes in 629 and 565 ms. Median throughput was 1.529 and 0.786 Mnps.
Selecting nn_best_v3.bin in the hybrid reproduced the baseline
search signatures on all six positions.

The raw forward pass matched the Stockfish 19 binary on 200/200
positions. The incremental adapter matched 13092 scratch evaluations.
Perft depth 4, pseudo-legal, hash, repetition and Aegis V1/V2/V3
accumulator tests passed. V3 also matched Python on 200/200 records
from gen2.bin with zero centipawn difference.

## Reproduction

Run from a scratch directory. Set $root to the repository path and
$sf to the Stockfish 19 executable. The hybrid needs its default network
beside it. Wall-clock matches will vary.

~~~powershell
python -B "$root\tests\sprt.py" "$root\Aegis-SF19-NNUE.exe" "$root\Aegis-V3-E4-Endgame.exe" --tc 1+0.02 --book "$root\tests\Aegis_Competitive_100.epd" --elo0 0 --elo1 60 --model logistic --max-pairs 500 --concurrency 6 --hash 16 --seed 24562 --no-resign --no-draw --pgnout gate.pgn --interval 3
python -B "$root\tests\duel.py" "$root\Aegis-SF19-NNUE.exe" "$sf" --old-option UCI_LimitStrength=true --old-option UCI_Elo=3190 --old-option "SyzygyPath=$root\syzygy" --pairs 24 --tc 4+0.08 --concurrency 6 --threads 1 --hash 32 --book "$root\tests\Aegis_Competitive_100.epd" --order sequential --no-resign --no-draw --max-plies 0 --interval 3 --pgnout stockfish.pgn
~~~

## SHA-256

~~~text
1A3802B4EF38E8C4F0F4441F5532237F83C0F52D0A42F8DA95AA33B646C80FAC Aegis-SF19-NNUE.exe
ED4C2C3956A23B88402DE1F21A97AA5C39D0015B6DD2A222DEDBD34B9AF00774 Aegis-V3-E4-Endgame.exe
45BC8E4969147DB9C2EB533810637994619BFF0EACC81CCFD9854394901BCBD0 stockfish-windows-x86-64-universal.exe
9445D37A811CD98F3FF7BD6B0489896948DB7E063E2796E95CB3C2066FED08A7 Aegis_Competitive_100.epd
1A298AA575A085434D29027978DC36867FE9C5BCEA9376654B7A8EBA1E52DFC2 nn-1a298aa575a0.nnue
~~~
