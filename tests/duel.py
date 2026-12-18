#!/usr/bin/env python3
"""Head-to-head match between two UCI engines (or two settings of the same engine), with an Elo
difference and a 95% error bar.

examples
  # new search vs old search
  python3 tests/duel.py ./chess_new ./chess_old --seconds 0.1 --pairs 25

  # NNUE vs the classical evaluation, same binary (needs a net called nn.bin in the folder you run from)
  python3 tests/duel.py ./chess ./chess --new-option EvalFile=nn.bin --old-option EvalFile=none --seconds 0.1 --pairs 50

  # a newer net vs an older net
  python3 tests/duel.py ./chess ./chess --new-option EvalFile=gen2.bin --old-option EvalFile=gen1.bin --pairs 50

  - every opening is played twice with colours swapped; 4 random plies give variety
  - Positive Elo = NEW is stronger.   needs: pip install python-chess
"""
import argparse, math, random
import chess, chess.engine

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("new"); ap.add_argument("old")
ap.add_argument("--seconds", type=float, default=0.1, help="time per move")
ap.add_argument("--pairs", type=int, default=25, help="opening pairs (= 2 games each)")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--new-option", action="append", default=[], help="UCI option for NEW, e.g. EvalFile=nn.bin (repeatable)")
ap.add_argument("--old-option", action="append", default=[], help="UCI option for OLD (repeatable)")
ap.add_argument("--threads", type=int, default=1, help="Threads for both engines")
args = ap.parse_args()
rng = random.Random(args.seed)

def opts(lst):
    d = {"Hash": 64, "Threads": args.threads}
    for item in lst:
        k, v = item.split("=", 1)
        d[k] = int(v) if v.isdigit() else v
    return d

def play(start, new_white):
    new = chess.engine.SimpleEngine.popen_uci(args.new)
    old = chess.engine.SimpleEngine.popen_uci(args.old)
    new.configure(opts(args.new_option))
    old.configure(opts(args.old_option))
    board = start.copy()
    limit = chess.engine.Limit(time=args.seconds)
    try:
        while not board.is_game_over(claim_draw=True) and len(board.move_stack) < 300:
            eng = new if (board.turn == chess.WHITE) == new_white else old
            board.push(eng.play(board, limit).move)
        result = board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"
    finally:
        new.quit(); old.quit()
    s = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
    return s if new_white else 1.0 - s

results = []
for _ in range(args.pairs):
    b = chess.Board()
    for _ in range(4):
        b.push(rng.choice(list(b.legal_moves)))
    for new_white in (True, False):
        results.append(play(b, new_white))

n = len(results)
w, d, l = results.count(1.0), results.count(0.5), results.count(0.0)
s = sum(results) / n
se = math.sqrt(sum((r - s) ** 2 for r in results) / n / n)
def elo(p):
    p = min(max(p, 0.001), 0.999)
    return -400 * math.log10(1 / p - 1)
print(f"NEW vs OLD: +{w} ={d} -{l}  score {sum(results)}/{n} ({100*s:.1f}%)  "
      f"Elo {elo(s):+.0f}  (95% CI {elo(s - 1.96*se):+.0f} .. {elo(s + 1.96*se):+.0f})")
