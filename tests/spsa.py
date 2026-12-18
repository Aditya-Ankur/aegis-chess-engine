#!/usr/bin/env python3
"""
spsa.py - tunes the search parameters (the margins in params.h) by playing games.

SPSA (Simultaneous Perturbation Stochastic Approximation): every iteration all selected parameters are
nudged up/down at random (+delta / -delta), two copies of the engine play a game pair against each other,
and every parameter is moved a little toward the setting of the winner. After thousands of iterations
the parameters settle where they play best. It tunes ALL parameters at once, which is why it is the
standard way to tune engines.

    python3 tests/spsa.py --engine ./chess --all --iterations 8000 --seconds 0.1 --concurrency 8 \
            --option EvalFile=nn.bin

* Use your NNUE net (--option EvalFile=...) - the whole point is to find values that suit it.
* Plan for many games: 8000 iterations = 16000 games (about 3 h with 8 parallel games at 0.1 s/move).
* Progress is saved to --state after every few iterations (resume with --resume); the best-guess
  values are written to params.txt, which ./chess loads automatically when it is in the working directory.
* After tuning, confirm with tests/sprt.py: tuned (params.txt present) vs untuned, before trusting it.
needs: pip install python-chess
"""
import argparse, json, math, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matchlib

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--engine", default="./chess")
ap.add_argument("--params", help="comma separated parameter names (see: ./chess params)")
ap.add_argument("--all", action="store_true", help="tune every parameter")
ap.add_argument("--iterations", type=int, default=8000)
ap.add_argument("--seconds", type=float, default=0.1); ap.add_argument("--nodes", type=int, default=0)
ap.add_argument("--concurrency", type=int, default=1)
ap.add_argument("--option", action="append", default=[], help="UCI option for both engines, e.g. EvalFile=nn.bin")
ap.add_argument("--book"); ap.add_argument("--random-plies", type=int, default=4)
ap.add_argument("--r-end", type=float, default=0.002, help="final learning rate")
ap.add_argument("--state", default="spsa_state.json"); ap.add_argument("--out", default="params.txt")
ap.add_argument("--resume", action="store_true"); ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()

# ---- read the parameter list from the engine itself ----
raw = subprocess.run([args.engine], input="params\nquit\n", capture_output=True, text=True).stdout.split("\n")
table = {}
for line in raw:
    parts = line.split()
    if len(parts) == 4 and parts[1].lstrip("-").isdigit():
        table[parts[0]] = (int(parts[1]), int(parts[2]), int(parts[3]))
names = list(table) if args.all else [n.strip() for n in (args.params or "").split(",") if n.strip()]
if not names: sys.exit("choose parameters with --params A,B,C or --all")
for n in names:
    if n not in table: sys.exit(f"unknown parameter {n}; known: {', '.join(table)}")

N = args.iterations
A = 0.1 * N; ALPHA = 0.602; GAMMA = 0.101
theta = {n: float(table[n][0]) for n in names}
lo = {n: table[n][1] for n in names}; hi = {n: table[n][2] for n in names}
c_end = {n: max(1.0, (hi[n] - lo[n]) * 0.05) for n in names}       # perturbation size at the end of the run
c0 = {n: c_end[n] * N ** GAMMA for n in names}
a0 = {n: args.r_end * c_end[n] ** 2 * (A + N) ** ALPHA for n in names}

k_done = 0
if args.resume and os.path.exists(args.state):
    st = json.load(open(args.state)); theta.update(st["theta"]); k_done = st["k"]
    print(f"resumed at iteration {k_done}")

rng = random.Random(args.seed)
book = matchlib.load_book(args.book)
limit = matchlib.make_limit(args)
base_opts = matchlib.parse_options(args.option, {"Hash": 16})

def clampi(n, v): return int(min(max(round(v), lo[n]), hi[n]))

def one_iteration(k, delta, openingfen):
    ck = {n: c0[n] / k ** GAMMA for n in names}
    plus = dict(base_opts); minus = dict(base_opts)
    for n in names:
        plus[n] = clampi(n, theta[n] + ck[n] * delta[n]); minus[n] = clampi(n, theta[n] - ck[n] * delta[n])
    s1, s2 = matchlib.play_pair(args.engine, plus, args.engine, minus, matchlib.chess.Board(openingfen), limit)
    return k, delta, ck, (s1 + s2) - 1.0          # result in [-1, 1]: >0 means the "+" setting won

def save():
    json.dump({"theta": theta, "k": k_done}, open(args.state, "w"))
    with open(args.out, "w") as f:
        for n in names: f.write(f"{n} {clampi(n, theta[n])}\n")

print(f"tuning {len(names)} parameters over {N} iterations ({2*N} games)", flush=True)
t0 = time.time(); next_k = k_done + 1; pending = set(); finished_count = 0
with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
    while finished_count < N - k_done or pending:
        while len(pending) < args.concurrency and next_k <= N:
            delta = {n: rng.choice((-1, 1)) for n in names}
            fen = matchlib.make_opening(rng, book, args.random_plies).fen()
            pending.add(ex.submit(one_iteration, next_k, delta, fen)); next_k += 1
        if not pending: break
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for f in done:
            k, delta, ck, res = f.result()
            for n in names:
                a_k = a0[n] / (A + k) ** ALPHA
                R = a_k / ck[n] ** 2
                theta[n] = min(max(theta[n] + ck[n] * R * delta[n] * res, lo[n]), hi[n])
            finished_count += 1; k_done = max(k_done, k)
            if finished_count % 25 == 0:
                save()
                print(f"[{finished_count}/{N - 0}] {(time.time()-t0)/60:.1f} min  " +
                      "  ".join(f"{n}={clampi(n, theta[n])}" for n in names), flush=True)
save()
print("\nfinished. tuned values (also written to", args.out + "):")
for n in names: print(f"  {n:15s} {table[n][0]:6d} -> {clampi(n, theta[n])}")
print("\nNext: confirm with  python3 tests/sprt.py ./chess ./chess ...  (tuned vs untuned) before trusting it.")
