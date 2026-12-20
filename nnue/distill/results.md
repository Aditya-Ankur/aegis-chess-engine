# Aegis V3 distillation pilot results

The 5M student beat the original V3 at 1+0.02 and remained substantially behind the hybrid. No defaults changed. The [reproduction instructions](README.md) identify the model, data and test setup.

| Opponent | Wins | Losses | Draws | Score | Fastchess Elo difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| V3 E4 Endgame | 80 | 51 | 85 | 56.71% | +46.93 ± 33.35 |
| Aegis + Stockfish 19 NNUE | 2 | 25 | 13 | 21.25% | −227.56 ± 85.99 |

The first match passed the sequential test, LLR 3.42 against a boundary of 2.94. Its 108 color-swapped pairs covered 100 distinct openings, with eight repeated. The second match used 20 distinct paired openings. Four games in the first match and three in the second reached the 300-ply cap. All other games ended normally. These are short-clock results only. The hybrid is a different opponent from UCI-limited Stockfish.

## Teacher agreement

| Independent test subset | Boards | Original V3 error (cp) | Student error (cp) |
| --- | ---: | ---: | ---: |
| All | 100,000 | 85.46 | 78.23 |
| Gen2 | 20,000 | 163.21 | 160.56 |
| Lc0 47M | 50,000 | 65.36 | 57.07 |
| Lc0 23M | 30,000 | 67.13 | 58.61 |
| 6–10 pieces | 13,640 | 112.04 | 108.29 |
| Teacher within ±100 cp | 66,086 | 57.18 | 46.05 |
| Teacher beyond ±300 cp | 13,779 | 226.13 | 245.25 |

Errors are mean absolute differences in Aegis score units. In the last group, the average absolute teacher score was 636 cp. V3 averaged 445 cp and the student 406 cp. The student compressed large advantages even further. This suggests testing an additional score loss for those positions in a separate pilot. It does not establish the cause of any game loss.

One CPU epoch took 265 seconds. Quantized validation loss fell from 0.0036852 to 0.0029673. On the separate test set, sigmoid MSE fell from 0.0038720 to 0.0033679. The trainer reported 25.81 cp mean absolute difference between floating-point and integer predictions. Python integer inference matched C++ on 200/200 positions. Teacher labels matched UCI on 400/400 sampled positions.

Median depth-12 throughput across four six-position passes was 2.082 Mnps for V3 and 2.135 Mnps for the student. Different evaluations produce different search trees, so this is a speed check only.

To try the experimental student locally, set EvalFile in Aegis-V3-E4-Endgame.exe to the absolute path of `.local/distill/Aegis-V3-Distilled-5M.bin`. The same bytes are in `.local/distill/fit/nn_best.bin`. Set EvalFile to `embedded` to restore V3. The native engine runs the student without the teacher network.

Student SHA-256 is `ef285322d7b5db48ca658e3aad0d1f104a3e149a163286f763f4485458f183f9`.

## Loss and spatial feature tests

Both follow-ups used the original 5M pilot data, seed, split, learning rate
and one epoch. The first added a 0.05 Smooth L1 term. The second kept
that term and added the 9,216 target-square attack and defense rows.
The effects of spatial features under the original loss remain untested.

| New vs old | Wins | Losses | Draws | Relative Elo | LLR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Auxiliary loss vs original distilled student | 51 | 52 | 53 | −2.23 ± 46.68 | −3.24 |
| Spatial plus auxiliary loss vs auxiliary loss | 31 | 36 | 29 | −18.11 ± 60.32 | −3.13 |

Both logistic SPRTs rejected +60 against 0 Elo at boundaries ±2.94.
The intervals include zero. Both sides used the same experimental executable,
8,192 nodes per move, one thread and 16 MiB hash. The first 100 starts
were from the competitive suite. The tests stopped at 78 and 48 complete
color-swapped pairs respectively. Two games reached the 300-ply cap in
the first match. The spatial PGN includes two additional unpaired games
in rounds 49 and 50, excluded from the fastchess verdict.

| Absolute error vs teacher, cp | Original distilled | Auxiliary loss | Spatial plus auxiliary loss |
| --- | ---: | ---: | ---: |
| All 100,000 boards | 78.23 | 77.71 | 77.65 |
| Teacher within ±100 cp | 46.05 | 47.69 | 47.72 |
| Teacher beyond ±300 cp | 245.25 | 231.92 | 231.46 |
| 6–10 pieces | 108.29 | 106.46 | 106.42 |

At depth 12 with identical 587,120-node search trees, the same executable
ran at 1.142 Mnps with the original V3 seed and 0.785 Mnps with zero
spatial offsets enabled. The extra computation cost about 31% throughput.
Both trained exports matched Python on 200/200 positions. Neither was
promoted. See the [isolated training kit](README.md#full-colab-run).
