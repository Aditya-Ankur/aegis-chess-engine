# Aegis NNUE training audit · 20 December 2026

## Decision

Keep the original `nn.bin` as the reference. The Run 3 loss was partly a score calibration problem. The corrected 512-unit pilot uses the same network layout as the original and starts from its weights. The full Gen1 + T80 run remains a separate experiment.

## Checks on the original failure

- Verified SHA-256 of both T80 files against their conversion manifests. Of 1,000 evenly spaced positions per public file and another 1,000 from Gen2, all decoded as legal positions outside check. On approximately 200,000 samples per public file, the correlations between White's stored score and game result were positive for White and Black to move (+0.53 to +0.54). The original conversion also checked sampled FENs and labels against the binpacks. No evidence of a systematic sign reversal. These are Lc0 scores, without a guarantee of deep Stockfish search.
- The original model and both Run 3 exports matched the Python integer reference on 200/200 Gen2 positions each. Incremental versus full evaluation on the three real networks and a switch back to the original produced zero mismatches over 52,801 checks. The sparse 512-unit model also matched a dense forward and backward test.
- The 47M public shard showed memorization. Replaying the epoch 1 and epoch 10 exports on a fixed random 100,000-record training sample gave approximately 0.01652 and 0.01272 mixed-target MSE. On the held-out tail the same exports gave 0.01897 and 0.01939. The 23M shard showed the same direction, 0.01682 to 0.01279 in training and 0.02054 to 0.02097 on the tail. These are local estimates with refitted scales, so they differ slightly from the exact Colab logs.
- The most common king bucket in the two public samples accounted for about 31–32% of perspectives, while the rarest accounted for about 3.7%. The eight buckets divide the samples unevenly. Coverage and short training controls do not establish an inherent defect in king buckets.

## Calibration

Run 3 fitted each source's search scores to game results. The engine still interpreted one output unit as 400 cp. The fitted sigmoid denominator K is a probability calibration quantity. Replacing the original 400 by K in the targets also changes the scores seen by pruning, aspiration windows and correction history.

On 70,000 Gen2 positions the least-squares multiplier mapping epoch 10 evaluations back to the baseline was 0.647. In a separate match experiment I scaled the epoch 10 output weights and biases by 0.64 and rounded to their integer representation. That fixed a large part of the deficit against epoch 10, but the adjusted network still failed the timed comparison against the original. The factor is specific to that network.

Run 4 instead fits K on training rows and uses a denominator of **400 × K(source) / K(Aegis)**. Aegis always keeps its original 400. In the local pilot the fitted values 194.42, 292.49 and 293.38 translated to denominators 400, 601.78 and 603.61. The notebook recalculates them with Gen1 first. This preserves the units of the score target. It cannot guarantee a particular distribution of predictions.

## Controlled CPU experiments

Gen1 was unavailable locally. The pilot sampled 120,000 records from unfinished Gen2, 94,000 from the first T80 file and 46,000 from the second. Training used 245,464 positions after reserving 13,000 validation positions and three 512-record gaps. Gen2 was generated using the incumbent, and Gen1 was used to train the incumbent. Neither is an independent benchmark for absolute playing strength.

The following controls used one epoch from scratch on identical samples and matched step counts, with learning rate 0.001 and 75% score weight. Lower is better.

| Layout | Quantized mixed-target validation MSE |
|---|---:|
| V1, 512 | 0.0288522 |
| V2, mirrored, one bucket, 512 | 0.0289718 |
| V2, mirrored, eight buckets, 512 | 0.0314596 |
| V2, mirrored, eight buckets, 1024 | 0.0308284 |

The warm-start controls used the deployed 512-unit net and a four-epoch cosine schedule. With the mixed target, 0.001 peaked at epoch 1 (0.0121118), then stopped early at epoch 3. At 0.0001 the best was epoch 4 (0.0120261). That validation improvement did not pass match testing.

With score-only training, game outcomes still calibrate relative source scales. Losses trained against different targets cannot be compared directly. On separate 40,000-row slices per file outside this pilot’s training sample, mean absolute errors in Aegis score units were as follows.

| Network | Gen2 | T80 47M | T80 23M |
|---|---:|---:|---:|
| Original | 98.96 | 111.13 | 121.16 |
| Mixed 0.001 | 109.66 | 118.53 | 126.80 |
| Mixed 0.0001 | 99.74 | 112.62 | 121.21 |
| Score-only 0.0001 | 97.33 | 108.51 | 118.36 |

## Match results

Each SPRT used the same Aegis binary on both sides, one thread, 16 MB hash, alternating colors, 16 opening plies from [8moves_v3](https://github.com/official-stockfish/books/blob/master/8moves_v3.pgn.zip), logistic Elo hypotheses 0 and +20, alpha and beta 0.05. Elo and approximate 95% margins are fastchess estimates at stopping. They can be affected by selection and sequential stopping. All rows compare to the original nn.bin except the first.

| Experiment | Limit | W / D / L | Elo | LLR | Verdict |
|---|---|---:|---:|---:|---|
| 0.64 rescale vs unchanged epoch 10 | 12k nodes | 73 / 24 / 23 | +154.1 ± 60.9 | +2.99 | H1 |
| 0.64 rescale | 0.8+0.01 | 54 / 67 / 83 | −49.7 ± 38.8 | −2.98 | H0 |
| Mixed pilot | 12k nodes | 139 / 103 / 162 | −19.8 ± 27.6 | −3.00 | H0 |
| Score-only pilot | 12k nodes | 197 / 193 / 144 | +34.6 ± 24.9 | +3.01 | H1 |
| Score-only pilot | 0.8+0.01 | 203 / 301 / 156 | +24.8 ± 19.4 | +2.97 | H1 |

The score-only file is `nn_pilot.bin` (SHA-256 `0b2c89e4576c79abc1cb1f78cbe6585a028c4104e799f51edfb2a4636913fd14`). Repeating the CPU training via pilot.py produced a byte-identical file. It matched Python on 200/200 positions in each of aegis_datagen.exe and chess.exe, and passed 13,086 incremental checks. The full perft, pseudo-legal, hash, repetition, and v1/v2 random net test suite passed. The 5-FEN depth-13 speed checks measured 2.76 and 3.03 Mnps for the original, 3.03 and 2.95 Mnps for the pilot. These brief runs do not establish a speed difference.

The match archive contains fastchess logs and PGNs. The rows above correspond to scale-isolation, vs-baseline, pilot, scorepilot and timedpilot, using seeds 23, 52, 538, 755 and 9347 respectively. In the logs, New is the candidate. SPRT counts complete pairs at the stopping boundary. PGNs can include additional games finishing in parallel. The two scaled-vs-* logs are exploratory 100-game duels on opening-suite.epd. There were no time forfeits in the 660-game timed pilot. A single CPU training smoke test and correctness checks overlapped part of the timed match. The same machine and time controls were used for both sides.

The short control and full pilot results should not be added together. The two pilot recipes were compared separately to the baseline with different seeds. Their difference is not a measured head-to-head gain. No absolute Elo rating was established.

## Reproduction and Colab

- Run `python -B tests/training_test.py` with CPU PyTorch and NumPy for calibration, perspective, dense/sparse equivalence, train-only scale fitting and round-trip checks.
- Run `python -B nnue/pilot.py --out pilot-replay --controls` from the project root with the original files. The optional controls use the same samples. CPU floating point and package versions can affect the final weights.
- For the full-data experiment, upload only `nnue/aegis_run4.zip` to MyDrive/nnue alongside the existing data. Open `nnue/train_colab.ipynb` in a GPU runtime. The trainer ignores old Python code in the data archives. It keeps Gen1 first, starts from a copy of the original network, checks float and integer validation on the same rows, saves epoch zero, and stops after two epochs without a new best. Run 4 uses 8,192 positions per batch, 500 warmup steps and full data. The local pilot used 1,024, 10 warmup steps and a small subset. Run 3 remains reproducible using `nnue/train_run3.ipynb`.
- `nn_best.bin` may still equal the initial network. Check any changed file for parity and run a fresh timed SPRT before promotion. Avoid comparing validation numbers across different targets.
