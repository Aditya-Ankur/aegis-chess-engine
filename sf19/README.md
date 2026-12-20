# Aegis + Stockfish 19 NNUE

## Set up the weights

The repository includes the Aegis V3 weights. This build also needs the
[official Stockfish 19 network](https://github.com/official-stockfish/networks/blob/master/nn-1a298aa575a0.nnue).
Download the actual binary into the project root. A Git LFS pointer is too small.
Alternatively, run the official Stockfish 19 executable from that directory
and enter the following commands if the file is absent.

```text
export_net nn-1a298aa575a0.nnue
quit
```

The file is 98,511,183 bytes. The build checks its SHA-256 digest against
`1a298aa575a085434d29027978dc36867fe9c5bcea9376654b7a8eba1e52dfc2`.
Run `.\build.ps1 -SF19` from the project root on a compatible CPU.

## Play

Add `Aegis-SF19-NNUE.exe` as a fresh UCI engine in Cute Chess. Keep
`nn-1a298aa575a0.nnue` alongside it. Leave EvalFile at its default.
The existing `syzygy` directory beside the executable is picked up automatically.
For a direct comparison set both engines to one thread, identical hash sizes
and the same Syzygy path. Use each opening twice with colors reversed.

This is a separate GPL hybrid for this machine. Aegis runs the search,
time management, hash table, move generator and Fathom probes. The
Stockfish 19 evaluator uses 1024 units, FullThreats, PP_3Wide and HalfKAv2_hm.
No Stockfish process is launched. The adapter mirrors piece changes lazily
and skips accumulator pushes for null moves. It applies Stockfish's
zero-optimism material and complexity adjustments and divides by two to
approximate Aegis search units. Aegis applies its existing rule-50 damping.
The conversion is a heuristic. Raw NNUE parity applies before these adjustments.

EvalFile `embedded` selects the original 1024-unit Aegis V3 E4.
A path to an Aegis V1, V2 or V3 binary also works. Select the literal
default filename to switch back to Stockfish NNUE. The external network
is required at startup for UCI and bench. Datagen retains the Aegis path.

## Rebuild in PowerShell from the repository root

The tested target uses native MinGW GCC 15.2 with AVX-512 ICL, VNNI and BMI2.
The V3 and SF19 files must both pass the build's checksum checks.

```powershell
.\build.ps1 -SF19
.\tests\run_tests.ps1 -Binary (Resolve-Path .\Aegis-SF19-NNUE.exe).Path
python -B sf19/verify.py Aegis-SF19-NNUE.exe path/to/stockfish-19.exe

. .\sf19\sources.ps1
g++ -std=c++17 -march=native -O3 -DNDEBUG @sfFlags -I. tests/nnue_test.cpp bitboard.cpp position.cpp movegen.cpp nnue.cpp @sfSources -o "$env:TEMP\aegis_sf19_test.exe"
& "$env:TEMP\aegis_sf19_test.exe" nn-1a298aa575a0.nnue
```

## Source and licensing

The Stockfish developers provide the [Stockfish 19 source](https://github.com/official-stockfish/Stockfish/tree/sf_19/src)
and [network](https://github.com/official-stockfish/networks/blob/master/nn-1a298aa575a0.nnue).
The files here came from the local Stockfish 19 Windows release and its
`export_net` command. See [AUTHORS](vendor/AUTHORS) and [GPL](vendor/Copying.txt).
On 2026-12-20 the NNUE and attack dependencies were extracted, two mirror
methods added to position.h, and position.cpp and network.cpp reduced to
the needed threat updates, external loading and inference. The adapter
also uses scoring terms from evaluate.cpp.

Treat the combined executable as GPL-3.0-or-later. Any distribution must
respect the included licenses and provide corresponding source, build
instructions and the required network files under compatible terms.
