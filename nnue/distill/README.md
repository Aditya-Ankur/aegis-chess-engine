# Aegis V3 distillation

This is an offline experiment. The teacher is the [Aegis adapter for Stockfish 19](../../sf19/README.md) with its official pretrained network. The student starts from Aegis V3 epoch 4 and uses its native 1,024-unit SCReLU, eight king buckets, threat counts and deep residual head. The teacher supplies scalar labels. No teacher weights are transferred into the student.

## Full Colab run

The [130M candidate and verification results](130m.md) cover the completed four-epoch run. Build it with `.\build.ps1 -Distill` from the repository root.

Open [train_distill.ipynb](../train_distill.ipynb) in Colab. Upload the matching
`aegis_distill.zip` to `MyDrive/nnue/`. Reuse Gen1 and the two original Lc0 ZIPs
from the same folder or MyDrive root. The combined 70M ZIP also works.
The notebook stages 130,001,569 records and labels them with the static
teacher. The two public shards are checked by size and digest. Gen1 is
checked by size and its digest is printed. Each validation subset is a
contiguous tail separated by 512 rows from its training subset. Game IDs
are unavailable, so this does not guarantee disjoint games or deduplication.

The notebook can run the labeling cells on a CPU runtime before using a GPU.
Completed chunks are reused from a content-addressed cache on Drive.
Only two bytes of teacher scores per board plus checksums are cached.
Resume by rerunning the notebook with the same settings. The run directory
includes `nn_best.bin` selected by integer validation loss, `train.log`,
epoch exports and `checkpoint.pt`. Retain the original seed if epoch zero wins.

The [follow-up tests](results.md#loss-and-spatial-feature-tests) rejected both
experimental changes. The notebook defaults to the original V3 contacts and
sigmoid loss. Load the standard result in Aegis-V3-E4-Endgame.exe by setting
EvalFile to the absolute path of the candidate.

The notebook includes both experimental switches. For a spatial export,
use Aegis-V3-Spatial.exe and verify that the UCI load message includes
`spatial`. Its embedded default is still V3 epoch 4. To rebuild this
experimental version, work in a separate copy of the current source and run

```powershell
git apply nnue/distill/spatial-experiment.patch
.\build.ps1 -V3E4 -Syzygy -Out Aegis-V3-Spatial.exe
python -B tests/training_test.py
.\tests\run_tests.ps1 -Binary (Resolve-Path .\Aegis-V3-Spatial.exe).Path
```

### Network layout and loss

AEGISNN3 flag 16 requires flags 4 and 8 and appends 9,216 rows of 16 signed
int16 values to the residual head. The new rows use the existing QH = 4096.
The index is `((friendly * 72 + relative_side * 36 + attacker * 6 + target) * 64 + square)`.
Piece types start at zero, relative side is zero for the side to move,
and the target square is flipped vertically for a Black attacker. Each
geometric attack or defense contributes once, including pinned pieces.
Hostile rows add offsets to the original contact weights. C++ folds those
weights once at load. Zero offsets preserve the seed. Older readers reject
the unknown flag. Existing model layouts do not change.

The optional `--score-weight` term adds Smooth L1 on the difference between
the student output and the signed teacher score divided by 400, with the
transition at 400 cp. The original sigmoid objective remains available at
weight zero. Validation and training use the same objective.

### Rebuild the private transfer bundle

With the original teacher network, V3 seed and pilot test set available,
run `python -B nnue/distill/pack.py` from the unpatched project root.
It applies the experiment in a temporary directory and packs the teacher, source,
credits, reference fixture and student trainer, and pins the new ZIP digest
in the notebook. Keep those two files together. The bundle is for local
transfer and is excluded from Git.

## Pilot data

| Local source | Pilot | Independent evaluation |
| --- | ---: | ---: |
| Gen2 self-play | 500,000 | 20,000 |
| Lc0 T80 47M | 3,000,000 | 50,000 |
| Lc0 T80 23M | 1,500,000 | 30,000 |
| Total | 5,000,000 | 100,000 |

The sampler uses seed 2718, reserves a tail of each source for testing and skips a gap of 2,048 rows. It deduplicates by placement and side to move across all three sources and both partitions. The trainer randomly holds out 100,000 pilot rows for model selection. A separate 100,000 boards are used only for reporting. Game IDs are unavailable. Some Lc0 boards may have appeared in the original V3 training.

The labeler computes the hybrid's static score before halfmove damping, including material and complexity scaling. No search or tablebase probe is used. Only bytes 24 and 25 change in each copied record. The target is the sigmoid of the side-to-move score divided by 400. Game outcomes receive zero weight.

## Reproduction

Run from the project root with MinGW GCC 15.2 on the same CPU target as the hybrid. The pilot used Python 3.12, NumPy 2.4.4 and PyTorch 2.16.0+cpu. Install python-chess for the parity checks and fastchess for matches. Supply the two release executables, the official network, the V3 seed and the three source datasets at the project root. Generated data, checkpoints and games live under the Git-ignored directory `.local/distill/`. Use a fresh output directory for each reproduction.

~~~powershell
.\nnue\distill\build.ps1
python -B nnue/distill/prepare.py
$env:OMP_NUM_THREADS='6'
$env:MKL_NUM_THREADS='6'
$env:OPENBLAS_NUM_THREADS='1'
python -B -u nnue/train.py --data .local/distill/pilot.bin --init-net nn_best_v3.bin --format v3 --no-mirror --threats --deep --hidden 1024 --lam 1 --target-scale 400 --validate-quantized --seed 2718 --batch 4096 --lr 0.00012 --qat --warmup-steps 30 --val-size 100000 --epochs 1 --out .local/distill/fit
python -B -u nnue/distill/match.py
~~~

The script tests the selected integer export against Python first. It measures depth-12 throughput on six positions with alternating order. The V3 comparison uses the same executable on both sides, changing only EvalFile. The other comparison uses the default hybrid evaluator. Matches use the competitive opening suite with colors reversed, 1+0.02, one thread per engine, 16 MiB hash, six concurrent games, no score-based draw or resign adjudication and the match runner's default 300-ply limit. The V3 gate uses logistic SPRT hypotheses 0 and +60 Elo. The hybrid comparison is a fixed 20 opening pairs. New denotes the student in both sets of games.

SHA-256 of the pilot labels is 515fc73efab26c19382646d0fcffa9830c7a03ef9c690c6512ba4215a33de837. SHA-256 of the reserved evaluation set is 8136d6e15371d3eaa0d2a452f8c67a3afcb5417a59e89f0b465ed8532656d7a6.
