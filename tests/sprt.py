#!/usr/bin/env python3
"""
sprt.py - decides, with as few games as possible, whether a change is a real improvement.

SPRT = Sequential Probability Ratio Test: games are played until the evidence is strong enough to
accept "NEW is at least elo1 better" (H1) or "NEW is not better than elo0" (H0). A fixed-length match
needs far more games for the same confidence, and a plain "NEW scored 52%" is usually just noise.

examples
  # does the new search beat the old one?                       (typical bounds for a small gain: 0 .. 5 Elo)
  python3 tests/sprt.py ./chess_new ./chess_old --seconds 0.1 --concurrency 8

  # is ProbCut worth keeping, with your network?
  python3 tests/sprt.py ./chess ./chess --new-option UseProbCut=true --old-option UseProbCut=false \
        --new-option EvalFile=nn.bin --old-option EvalFile=nn.bin --concurrency 8

  # a simplification should only be rejected if it clearly loses:  --elo0 -3 --elo1 1

Exit code: 0 = H1 accepted (improvement), 1 = H0 accepted (no improvement), 2 = game limit reached.
needs: pip install python-chess
"""
import argparse, math, random, sys, time
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import matchlib

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("new"); ap.add_argument("old")
ap.add_argument("--seconds", type=float, default=0.1, help="time per move")
ap.add_argument("--nodes", type=int, default=0, help="fixed nodes per move instead of time (reproducible)")
ap.add_argument("--elo0", type=float, default=0.0); ap.add_argument("--elo1", type=float, default=5.0)
ap.add_argument("--alpha", type=float, default=0.05); ap.add_argument("--beta", type=float, default=0.05)
ap.add_argument("--max-pairs", type=int, default=5000)
ap.add_argument("--concurrency", type=int, default=1, help="games played in parallel (use fewer than your cores)")
ap.add_argument("--new-option", action="append", default=[]); ap.add_argument("--old-option", action="append", default=[])
ap.add_argument("--threads", type=int, default=1); ap.add_argument("--hash", type=int, default=64)
ap.add_argument("--book", help="file with one FEN per line (default: random opening moves)")
ap.add_argument("--random-plies", type=int, default=4)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()

def logistic(elo): return 1.0 / (1.0 + 10 ** (-elo / 400.0))
def elo_of(p):
    p = min(max(p, 1e-4), 1 - 1e-4); return -400 * math.log10(1 / p - 1)

def llr(w, d, l):
    """Log-likelihood ratio of H1 vs H0 (Gaussian approximation per game)."""
    n = w + d + l
    if n == 0: return 0.0
    s = (w + 0.5 * d) / n
    var = (w * (1 - s) ** 2 + d * (0.5 - s) ** 2 + l * s ** 2) / n
    if var <= 0: return 0.0
    s0, s1 = logistic(args.elo0), logistic(args.elo1)
    return n * (s1 - s0) * (2 * s - s0 - s1) / (2 * var)

lo = math.log(args.beta / (1 - args.alpha)); hi = math.log((1 - args.beta) / args.alpha)
book = matchlib.load_book(args.book)
rng = random.Random(args.seed)
common = {"Hash": args.hash, "Threads": args.threads}
opts_new = matchlib.parse_options(args.new_option, common); opts_old = matchlib.parse_options(args.old_option, common)
limit = matchlib.make_limit(args)

w = d = l = 0
done = 0
t0 = time.time()
print(f"SPRT  H0: gain <= {args.elo0}   H1: gain >= {args.elo1}   bounds [{lo:.2f}, {hi:.2f}]   (stops when the LLR leaves them)", flush=True)

def task(fen):
    return matchlib.play_pair(args.new, opts_new, args.old, opts_old, matchlib.chess.Board(fen), limit)

verdict = None
with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
    pending, submitted = set(), 0
    while True:
        while len(pending) < args.concurrency and submitted < args.max_pairs and verdict is None:
            fen = matchlib.make_opening(rng, book, args.random_plies).fen()
            pending.add(ex.submit(task, fen)); submitted += 1
        if not pending:
            break
        finished, pending = wait(pending, return_when=FIRST_COMPLETED)
        for f in finished:
            for s in f.result():
                w += s == 1.0; d += s == 0.5; l += s == 0.0
            done += 1
            L = llr(w, d, l)
            if done % 5 == 0 or L <= lo or L >= hi:
                n = w + d + l
                p = (w + 0.5 * d) / n
                print(f"pairs {done:4d}  +{w} ={d} -{l}  score {100*p:.1f}%  Elo {elo_of(p):+.1f}  LLR {L:+.2f}  "
                      f"({(time.time()-t0)/60:.1f} min)", flush=True)
            if verdict is None and L >= hi: verdict = "H1"
            if verdict is None and L <= lo: verdict = "H0"
        if verdict is not None:
            ex.shutdown(wait=False, cancel_futures=True)
            break

n = w + d + l
p = (w + 0.5 * d) / max(n, 1)
if verdict == "H1":   print(f"RESULT: ACCEPTED - the change is an improvement (about {elo_of(p):+.1f} Elo over {n} games)"); sys.exit(0)
elif verdict == "H0": print(f"RESULT: REJECTED - no improvement (about {elo_of(p):+.1f} Elo over {n} games)"); sys.exit(1)
print(f"RESULT: INCONCLUSIVE after {n} games ({elo_of(p):+.1f} Elo, LLR {llr(w,d,l):+.2f})"); sys.exit(2)
