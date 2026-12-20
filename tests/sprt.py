#!/usr/bin/env python3
"""
sprt.py - Sequential Probability Ratio Test (SPRT) powered by fastchess.

Uses fastchess's native pentanomial SPRT engine (normalized/logistic/bayesian Elo)
with color-swapped pairs, draw/resign adjudication, and clean progress output.

examples
  # fixed movetime
  python tests/sprt.py ./chess_new ./chess_old --seconds 0.1 --concurrency 6

  # fixed nodes (reproducible, higher concurrency ok)
  python tests/sprt.py ./chess_new ./chess_old --nodes 25000 --book tests/UHO_4060_v4.epd --concurrency 14

  # real increment time control
  python tests/sprt.py ./chess_new ./chess_old --tc 6+0.06 --book tests/UHO_4060_v4.epd --concurrency 6

  # toggle an option on the same binary
  python tests/sprt.py ./chess ./chess --new-option UseProbCut=true --old-option UseProbCut=false \
        --new-option EvalFile=nn.bin --old-option EvalFile=nn.bin --book tests/UHO_4060_v4.epd --concurrency 12

Exit code: 0 = H1 accepted (improvement), 1 = H0 accepted (no improvement), 2 = game limit reached.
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
ap.add_argument("--elo0", type=float, default=0.0)
ap.add_argument("--elo1", type=float, default=5.0)
ap.add_argument("--alpha", type=float, default=0.05)
ap.add_argument("--beta", type=float, default=0.05)
ap.add_argument("--model", choices=("normalized", "logistic", "bayesian"), default="normalized")
ap.add_argument("--max-pairs", type=int, default=5000, help="max opening pairs (= 2 games per pair)")
ap.add_argument("--max-plies", type=int, default=300, help="draw adjudication limit in plies (0 = off)")
ap.add_argument("--draw", default="40,8,15", help="draw adjudication movenumber,movecount,score")
ap.add_argument("--no-draw", action="store_true", help="disable draw adjudication")
ap.add_argument("--resign", default="4,1000", help="resign adjudication movecount,score[,twosided]")
ap.add_argument("--no-resign", action="store_true", help="disable resign adjudication")
ap.add_argument("--concurrency", type=int, default=1, help="concurrent games (use below physical cores for timed tests)")
ap.add_argument("--new-option", action="append", default=[])
ap.add_argument("--old-option", action="append", default=[])
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--hash", type=int, default=64)
ap.add_argument("--book", help="EPD/PGN opening book file (default: temp random EPD)")
ap.add_argument("--openings-format", choices=("epd", "pgn"), default=None)
ap.add_argument("--plies", type=int, default=None, help="max book plies for PGN books")
ap.add_argument("--random-plies", type=int, default=4, help="random plies when --book is omitted")
ap.add_argument("--order", choices=("random", "sequential"), default="random")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--interval", type=int, default=10, help="fastchess ratinginterval in rounds")
ap.add_argument("--pgnout", default=None, help="optional PGN output path")
ap.add_argument("--recover", action="store_true", help="enable fastchess crash recovery")
ap.add_argument("--use-affinity", action="store_true", help="pin engine threads to CPU cores")
ap.add_argument("--fastchess", default=None, help="path to fastchess binary")
ap.add_argument("--verbose", action="store_true", help="show raw fastchess warnings and PV diagnostics")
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
    "-rounds", str(args.max_pairs),
    "-repeat",
    "-concurrency", str(args.concurrency),
    "-srand", str(args.seed),
    "-sprt",
    f"elo0={args.elo0}",
    f"elo1={args.elo1}",
    f"alpha={args.alpha}",
    f"beta={args.beta}",
    f"model={args.model}",
    "-ratinginterval", str(args.interval),
    "-report", "penta=true",
    "-autosaveinterval", "0",
])
cmd.extend(adj_args)
if args.pgnout:
    cmd.extend(["-pgnout", f"file={os.path.abspath(args.pgnout)}"])
if args.recover:
    cmd.append("-recover")
if args.use_affinity:
    cmd.append("-use-affinity")

try:
    rc, summary, _ = matchlib.run_fastchess(cmd, verbose=args.verbose, echo=True)
finally:
    if tmp_book and os.path.exists(tmp_book):
        os.remove(tmp_book)

if rc != 0 and summary.games == 0:
    sys.exit(rc)

llr_str = f"{summary.llr:+.2f}" if summary.llr is not None else "n/a"
if summary.verdict == "H1":
    print(f"RESULT: ACCEPTED - the change is an improvement "
          f"({summary.elo:+.1f} +/- {summary.elo_err:.1f} Elo over {summary.games} games, "
          f"penta {summary.penta}, LLR {llr_str})")
    sys.exit(0)
if summary.verdict == "H0":
    print(f"RESULT: REJECTED - no improvement "
          f"({summary.elo:+.1f} +/- {summary.elo_err:.1f} Elo over {summary.games} games, "
          f"penta {summary.penta}, LLR {llr_str})")
    sys.exit(1)
print(f"RESULT: INCONCLUSIVE after {summary.games} games "
      f"({summary.elo:+.1f} +/- {summary.elo_err:.1f} Elo, penta {summary.penta}, LLR {llr_str})")
sys.exit(2)
