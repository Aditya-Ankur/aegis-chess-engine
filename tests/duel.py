#!/usr/bin/env python3
"""Head-to-head match between two UCI engines (or two settings of the same engine) via fastchess.

examples
  # new search vs old search
  python tests/duel.py ./chess_new ./chess_old --seconds 0.1 --pairs 50 --concurrency 6

  # fixed nodes with UHO book
  python tests/duel.py ./chess_new ./chess_old --nodes 25000 --pairs 200 --book tests/UHO_4060_v4.epd --concurrency 12

  # a newer net vs an older net
  python tests/duel.py ./chess ./chess --new-option EvalFile=nn_v2.bin --old-option EvalFile=nn.bin \
        --nodes 25000 --pairs 200 --book tests/UHO_4060_v4.epd --concurrency 12
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matchlib

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("new")
ap.add_argument("old")
ap.add_argument("--seconds", type=float, default=0.1, help="fixed time per move in seconds")
ap.add_argument("--nodes", type=int, default=0, help="fixed nodes per move instead of time")
ap.add_argument("--depth", type=int, default=0, help="fixed depth per move instead of time")
ap.add_argument("--tc", default=None, help="clock time control BASE+INC in seconds, e.g. 6+0.06")
ap.add_argument("--pairs", type=int, default=50, help="opening pairs (= 2 games each)")
ap.add_argument("--concurrency", type=int, default=1)
ap.add_argument("--hash", type=int, default=64)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--book", help="EPD/PGN opening book file (default: temp random EPD)")
ap.add_argument("--openings-format", choices=("epd", "pgn"), default=None)
ap.add_argument("--plies", type=int, default=None, help="max book plies for PGN books")
ap.add_argument("--random-plies", type=int, default=4)
ap.add_argument("--order", choices=("random", "sequential"), default="random")
ap.add_argument("--max-plies", type=int, default=300)
ap.add_argument("--draw", default="40,8,15")
ap.add_argument("--no-draw", action="store_true")
ap.add_argument("--resign", default="4,1000")
ap.add_argument("--no-resign", action="store_true")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--interval", type=int, default=10)
ap.add_argument("--new-option", action="append", default=[], help="UCI option for NEW, e.g. EvalFile=nn.bin")
ap.add_argument("--old-option", action="append", default=[], help="UCI option for OLD")
ap.add_argument("--pgnout", default=None)
ap.add_argument("--use-affinity", action="store_true")
ap.add_argument("--fastchess", default=None)
ap.add_argument("--verbose", action="store_true")
args = ap.parse_args()

fc = matchlib.find_fastchess(args.fastchess)
common = {"Hash": args.hash, "Threads": args.threads}
opts_new = matchlib.parse_options(args.new_option, common)
opts_old = matchlib.parse_options(args.old_option, common)
limit_tokens = matchlib.format_limit_args(tc=args.tc, seconds=args.seconds, nodes=args.nodes, depth=args.depth)
adj_args = matchlib.parse_adjudication(
    max_plies=args.max_plies,
    draw_spec=None if args.no_draw else args.draw,
    resign_spec=None if args.no_resign else args.resign,
)

openings_args, tmp_book = matchlib.prepare_openings(
    args.book,
    random_plies=args.random_plies,
    seed=args.seed,
    explicit_format=args.openings_format,
    plies=args.plies,
    order=args.order,
)

cmd = [fc]
cmd.extend(matchlib.build_engine_args(args.new, "New", opts_new))
cmd.extend(matchlib.build_engine_args(args.old, "Old", opts_old))
cmd.extend(["-each", *limit_tokens])
cmd.extend(openings_args)
cmd.extend([
    "-rounds", str(args.pairs),
    "-repeat",
    "-concurrency", str(args.concurrency),
    "-srand", str(args.seed),
    "-ratinginterval", str(args.interval),
    "-report", "penta=true",
    "-autosaveinterval", "0",
])
cmd.extend(adj_args)
if args.pgnout:
    cmd.extend(["-pgnout", f"file={os.path.abspath(args.pgnout)}"])
if args.use_affinity:
    cmd.append("-use-affinity")

try:
    rc, s, _ = matchlib.run_fastchess(cmd, verbose=args.verbose, echo=True)
finally:
    if tmp_book and os.path.exists(tmp_book):
        os.remove(tmp_book)

if rc != 0:
    sys.exit(rc)

game_draw_pct = (100.0 * s.draws / s.games) if s.games else 0.0
print(
    f"NEW vs OLD: +{s.wins} ={s.draws} -{s.losses}  "
    f"score {s.points:.1f}/{s.games} ({s.score_pct:.1f}%, draw {game_draw_pct:.1f}%, pair-draw {s.draw_ratio:.1f}%)  "
    f"Elo {s.elo:+.1f} +/- {s.elo_err:.1f}  LOS {s.los:.1f}%  penta {s.penta}"
)
