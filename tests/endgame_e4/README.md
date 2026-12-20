# Aegis V3 E4 Endgame

## Cute Chess setup

Add `Aegis-V3-E4-Endgame.exe` as a UCI engine. Leave `EvalFile` on `embedded`. Keep the `syzygy` directory next to the executable or set `SyzygyPath` to its absolute path. The GUI can use a different working directory. To turn probing off, set `SyzygyPath` to `<empty>`.

The executable contains the original V3 epoch 4 weights. It reads the 290 local files (983,957,920 bytes) on demand. No internet connection is needed during play.

To check the setup, send these UCI commands one line at a time.

```text
uci
isready
position fen 8/8/8/8/8/6kp/1b6/6K1 b - - 65 97
go depth 12
```

Expect `info string Syzygy draw DTZ 0`, a score of `cp 0` and `tbhits 1`. This is the wrong-colored bishop and rook pawn ending from the archived V3 fastchess game with a recorded score of +6.05. The diagnostic `eval` command shows the table result and the original raw network score separately.

## What changes

* For covered positions at the root, Aegis asks Fathom for a move using distance to the next capture, pawn move or mate (DTZ). It supplies the current halfmove clock and checks the suggested move against its legal moves. It can return immediately at depth zero.
* During normal and quiescence search, Aegis probes win/draw/loss (WDL) after captures and pawn moves reset the halfmove clock. This also helps evaluate exchanges from larger positions. Only the main worker's hits appear in search output.
* The engine uses `cp 20000` and `cp -20000` as table win and loss markers. A GUI may display these as +200 or −200. They represent an outcome, not a material count. Draws including fifty-move draws score zero. A checkmate delivered by the selected move is reported as mate in one.
* The installed tables cover three to five pieces, including kings. Aegis falls back to search when castling rights remain, a probe fails, or the position exceeds coverage. Tablebases do not model the full game history. The search retains its repetition checks.

## Results

The [SPRT log](sprt.log) records 74 completed color-swapped pairs at 8,192 nodes per move, one thread per engine, 8 MB hash and four concurrent games. Both runtimes used the same V3 E4 network. There was no score, move-limit or tablebase adjudication by fastchess. The normalized hypotheses were 0 and 60 with alpha and beta of 0.05. The test accepted H1 at LLR 3.15. The score was 38 wins, 28 losses and 82 draws, an estimated +23.5 ± 13.6 Elo **on these endgames only**.

The [book](endgames.epd) contains 200 generated five-piece positions from ten material combinations. Half are wins and half are draws for the side to move. Every position has a legal move that worsens the outcome. Selection used the tables without consulting either engine. The match stopped after 38 winning and 36 drawn starts had complete pairs.

| Starting position | E4 Fast | E4 Endgame |
| --- | ---: | ---: |
| Won positions converted | 28/38 | 38/38 |
| Drawn starts held as side to move | 36/36 | 36/36 |
| Moves that worsened the table outcome | 10/3,640 | 0/3,642 |

The [raw PGN](endgame_match.pgn) includes one extra draw from an unfinished pair. The audit excludes it, matching fastchess. It uses python-chess as a second reader of the same Syzygy files. The 210-position regression includes the book and ten additional cases, so it overlaps with the match sample.

## Reproduction

From the project root with Python, python-chess, Git and MinGW GCC 15 or newer, run the following. The first command verifies an existing installation or obtains missing files. The Windows release targets the CPU used to build it.

```powershell
python -B tests/install_syzygy.py
./build.ps1 -V3E4 -Syzygy
python -B tests/syzygy_test.py ./Aegis-V3-E4-Endgame.exe --baseline ./Aegis-V3-E4-Fast.exe --pgn tests/endgame_e4/endgame_match.pgn
./tests/run_tests.ps1 -Binary (Resolve-Path ./Aegis-V3-E4-Endgame.exe).Path
python -B nnue/check_net.py --engine ./Aegis-V3-E4-Endgame.exe --net nn_best_v3.bin --data gen2.bin --count 200
```

On systems with Make, `make SYZYGY=1` builds `chess-syzygy`. Select the network with UCI EvalFile for that build.

To repeat the paired test, run fastchess in a fresh working directory because it writes a local `config.json`. Parallel scheduling can change the stopping point.

```powershell
$root = (Get-Location).Path
$run = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString()))
Push-Location $run.FullName
try {
    python -B "$root/tests/sprt.py" "$root/Aegis-V3-E4-Endgame.exe" "$root/Aegis-V3-E4-Fast.exe" --fastchess "$root/tests/bin/fastchess.exe" --nodes 8192 --concurrency 4 --hash 8 --book "$root/tests/endgame_e4/endgames.epd" --seed 4167 --no-draw --no-resign --max-plies 0 --elo0 0 --elo1 60 --max-pairs 500 --interval 10 --pgnout endgame_match.pgn
} finally {
    Pop-Location
}
```

## Sources

The engine uses [Fathom](https://github.com/jdart1/Fathom/tree/c9c6fef0dddc05d2e242c183acf5833149ab676d) under its [MIT license](../../third_party/fathom/LICENSE). The installer uses the [three-to-five-piece mirror](https://github.com/andygun111/syzygy-3-4-5-piece-tablebases/tree/77385b3d79b6244d3364eae961cd9b9704f75826) and a [local subset](../syzygy.sha256) of the [Lichess SHA-256 manifest](https://tablebase.lichess.ovh/tables/standard/sha256).
