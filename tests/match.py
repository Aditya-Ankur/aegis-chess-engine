#!/usr/bin/env python3
"""Strength benchmark vs. Stockfish (UCI_LimitStrength or full-strength with SF_TIME_FACTOR) via fastchess.

usage:
  SF=/path/to/stockfish OURS=./chess python tests/match.py <seconds_per_move> <opening_pairs> <sf_elo> [<sf_elo> ...]

optional env:
  BOOK=tests/sweetspot_50.epd  CONCURRENCY=4  HASH=64  SF_TIME_FACTOR=0.1  EVALFILE=nn.bin
  TC=6+0.06  NODES=0  THREADS=1  SF_THREADS=1  FASTCHESS=/path/to/fastchess  PGNOUT=out.pgn
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matchlib

if len(sys.argv) < 4:
    sys.exit(__doc__)

SF = os.environ.get("SF", "stockfish")
OURS = os.environ.get("OURS", "./chess")
MOVETIME = float(sys.argv[1])
PAIRS = int(sys.argv[2])
ELOS = [int(x) for x in sys.argv[3:]]
BOOK = os.environ.get("BOOK") or None
CONCURRENCY = max(1, int(os.environ.get("CONCURRENCY", "1")))
HASH = max(1, int(os.environ.get("HASH", "64")))
SF_TIME_FACTOR = float(os.environ.get("SF_TIME_FACTOR", "1"))
TC = os.environ.get("TC") or None
NODES = int(os.environ.get("NODES", "0"))
THREADS = max(1, int(os.environ.get("THREADS", "1")))
SF_THREADS = max(1, int(os.environ.get("SF_THREADS", str(THREADS))))
FASTCHESS_BIN = os.environ.get("FASTCHESS") or None
PGNOUT = os.environ.get("PGNOUT") or None
DRAW_SPEC = os.environ.get("DRAW", "40,8,15") or None
RESIGN_SPEC = os.environ.get("RESIGN", "4,1000") or None
MAX_PLIES = int(os.environ.get("MAX_PLIES", "300"))
VERBOSE = os.environ.get("VERBOSE", "0") == "1"

if any(e > 3190 for e in ELOS):
    sys.exit(
        "Stockfish's UCI_Elo only goes up to 3190. For a stronger yardstick use 0 (= full-strength Stockfish) "
        "together with SF_TIME_FACTOR=0.1 (gives Stockfish 10% of your time per move)."
    )

fc = matchlib.find_fastchess(FASTCHESS_BIN)
adj_args = matchlib.parse_adjudication(max_plies=MAX_PLIES, draw_spec=DRAW_SPEC, resign_spec=RESIGN_SPEC)


def _scale_tc(tc_str: str, factor: float) -> str:
    base, inc = matchlib.parse_tc(tc_str)
    return f"{matchlib.fmt_num(max(0.01, base * factor))}+{matchlib.fmt_num(max(0.0, inc * factor))}"


for elo in ELOS:
    openings_args, tmp_book = matchlib.prepare_openings(BOOK, random_plies=4, seed=2024 + elo)

    ours_opts: dict[str, object] = {"Hash": HASH, "Threads": THREADS}
    if os.environ.get("EVALFILE"):
        ours_opts["EvalFile"] = os.environ["EVALFILE"]

    sf_opts: dict[str, object] = {"Hash": HASH, "Threads": SF_THREADS}
    if elo > 0:
        sf_opts["UCI_LimitStrength"] = True
        sf_opts["UCI_Elo"] = elo

    if TC:
        ours_lim = [f"tc={TC}"]
        sf_lim = [f"tc={_scale_tc(TC, SF_TIME_FACTOR)}"]
    elif NODES > 0:
        ours_lim = [f"nodes={NODES}"]
        sf_lim = [f"nodes={max(1, int(round(NODES * SF_TIME_FACTOR)))}"]
    else:
        ours_lim = [f"st={matchlib.fmt_num(MOVETIME)}"]
        sf_lim = [f"st={matchlib.fmt_num(max(0.001, MOVETIME * SF_TIME_FACTOR))}"]

    sf_name = f"SF_{elo}" if elo > 0 else f"SF_x{SF_TIME_FACTOR}"
    cmd = [fc]
    cmd.extend(matchlib.build_engine_args(OURS, "Aegis", ours_opts, limit_tokens=ours_lim))
    cmd.extend(matchlib.build_engine_args(SF, sf_name, sf_opts, limit_tokens=sf_lim))
    cmd.extend(openings_args)
    cmd.extend([
        "-rounds", str(PAIRS),
        "-repeat",
        "-concurrency", str(CONCURRENCY),
        "-srand", str(2024 + elo),
        "-ratinginterval", str(max(10, PAIRS // 5)),
        "-report", "penta=true",
        "-autosaveinterval", "0",
    ])
    cmd.extend(adj_args)
    if PGNOUT:
        cmd.extend(["-pgnout", f"file={os.path.abspath(PGNOUT)}"])

    try:
        rc, s, _ = matchlib.run_fastchess(cmd, verbose=VERBOSE, echo=VERBOSE)
    finally:
        if tmp_book and os.path.exists(tmp_book):
            os.remove(tmp_book)

    if rc != 0:
        sys.exit(rc)

    game_draw_pct = (100.0 * s.draws / s.games) if s.games else 0.0
    label = f"full strength (SF_TIME_FACTOR={SF_TIME_FACTOR})" if elo == 0 else f"UCI_Elo={elo}"
    suffix = "" if elo == 0 else f"  (~ {elo + s.elo:.0f} SF-Elo scale)"
    print(
        f"vs SF {label}: +{s.wins} ={s.draws} -{s.losses}  "
        f"score {s.points:.1f}/{s.games} ({s.score_pct:.1f}%, draw {game_draw_pct:.1f}%, pair-draw {s.draw_ratio:.1f}%)  "
        f"Elo {s.elo:+.1f} +/- {s.elo_err:.1f}  penta {s.penta}{suffix}",
        flush=True,
    )
