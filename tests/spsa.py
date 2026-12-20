#!/usr/bin/env python3
"""
spsa.py - tunes the search parameters (the margins in params.h) via fastchess.

SPSA (Simultaneous Perturbation Stochastic Approximation): every iteration all selected parameters
are nudged up/down at random (+delta / -delta), fastchess plays a color-swapped pair between the two
settings, and every parameter moves toward the winner.

    python tests/spsa.py --engine ./chess --all --iterations 8000 --seconds 0.1 --concurrency 8 \
            --option EvalFile=nn.bin --book tests/UHO_4060_v4.epd

* Progress is saved to --state every 25 iterations (resume with --resume); best-guess values are
  written to params.txt, which ./chess loads automatically from the working directory.
* After tuning, confirm with tests/sprt.py (tuned vs untuned) before keeping.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matchlib

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--engine", default="./chess")
ap.add_argument("--params", help="comma separated parameter names (see: ./chess params)")
ap.add_argument("--all", action="store_true", help="tune every parameter")
ap.add_argument("--iterations", type=int, default=8000)
ap.add_argument("--seconds", type=float, default=0.1)
ap.add_argument("--nodes", type=int, default=0)
ap.add_argument("--tc", default=None, help="clock time control BASE+INC in seconds, e.g. 6+0.06")
ap.add_argument("--concurrency", type=int, default=1)
ap.add_argument("--hash", type=int, default=16)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--option", action="append", default=[], help="UCI option for both engines, e.g. EvalFile=nn.bin")
ap.add_argument("--book", help="EPD/PGN opening book file (default: temp random EPD)")
ap.add_argument("--openings-format", choices=("epd", "pgn"), default=None)
ap.add_argument("--plies", type=int, default=None)
ap.add_argument("--random-plies", type=int, default=4)
ap.add_argument("--max-plies", type=int, default=300)
ap.add_argument("--draw", default="40,8,15")
ap.add_argument("--no-draw", action="store_true")
ap.add_argument("--resign", default="4,1000")
ap.add_argument("--no-resign", action="store_true")
ap.add_argument("--r-end", type=float, default=0.002, help="final learning rate")
ap.add_argument("--state", default="spsa_state.json")
ap.add_argument("--out", default="params.txt")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--fastchess", default=None)
args = ap.parse_args()

fc = matchlib.find_fastchess(args.fastchess)
engine_cmd = matchlib.resolve_engine_cmd(args.engine)

# ---- read the parameter list from the engine itself ----
raw = subprocess.run([engine_cmd], input="params\nquit\n", capture_output=True, text=True).stdout.split("\n")
table = {}
for line in raw:
    parts = line.split()
    if len(parts) == 4 and parts[1].lstrip("-").isdigit():
        table[parts[0]] = (int(parts[1]), int(parts[2]), int(parts[3]))
names = list(table) if args.all else [n.strip() for n in (args.params or "").split(",") if n.strip()]
if not names:
    sys.exit("choose parameters with --params A,B,C or --all")
for n in names:
    if n not in table:
        sys.exit(f"unknown parameter {n}; known: {', '.join(table)}")

N = args.iterations
A = 0.1 * N
ALPHA = 0.602
GAMMA = 0.101
theta = {n: float(table[n][0]) for n in names}
lo = {n: table[n][1] for n in names}
hi = {n: table[n][2] for n in names}
c_end = {n: max(1.0, (hi[n] - lo[n]) * 0.05) for n in names}
c0 = {n: c_end[n] * N ** GAMMA for n in names}
a0 = {n: args.r_end * c_end[n] ** 2 * (A + N) ** ALPHA for n in names}

k_done = 0
if args.resume and os.path.exists(args.state):
    with open(args.state, encoding="utf-8") as f:
        st = json.load(f)
    theta.update(st["theta"])
    k_done = st["k"]
    print(f"resumed at iteration {k_done}", flush=True)

rng = random.Random(args.seed)
limit_tokens = matchlib.format_limit_args(tc=args.tc, seconds=args.seconds, nodes=args.nodes)
base_opts = matchlib.parse_options(args.option, {"Hash": args.hash, "Threads": args.threads})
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
)


def clampi(n, v):
    return int(min(max(round(v), lo[n]), hi[n]))


def one_iteration(k, delta):
    ck = {n: c0[n] / k ** GAMMA for n in names}
    plus = dict(base_opts)
    minus = dict(base_opts)
    for n in names:
        plus[n] = clampi(n, theta[n] + ck[n] * delta[n])
        minus[n] = clampi(n, theta[n] - ck[n] * delta[n])
    s1, s2 = matchlib.play_pair_fastchess(
        engine_cmd,
        plus,
        engine_cmd,
        minus,
        limit_tokens=limit_tokens,
        openings_args=openings_args,
        seed=args.seed + k * 7919,
        adj_args=adj_args,
        fastchess_bin=fc,
    )
    return k, delta, ck, (s1 + s2) - 1.0  # result in [-1, 1]: >0 means "+" won


def save():
    with open(args.state, "w", encoding="utf-8") as f:
        json.dump({"theta": theta, "k": k_done}, f)
    with open(args.out, "w", encoding="utf-8") as f:
        for n in names:
            f.write(f"{n} {clampi(n, theta[n])}\n")


print(f"tuning {len(names)} parameters over {N} iterations ({2 * N} games) via fastchess", flush=True)
t0 = time.time()
next_k = k_done + 1
pending = set()
finished_count = 0
try:
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        while finished_count < N - k_done or pending:
            while len(pending) < args.concurrency and next_k <= N:
                delta = {n: rng.choice((-1, 1)) for n in names}
                pending.add(ex.submit(one_iteration, next_k, delta))
                next_k += 1
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                k, delta, ck, res = fut.result()
                for n in names:
                    a_k = a0[n] / (A + k) ** ALPHA
                    R = a_k / ck[n] ** 2
                    theta[n] = min(max(theta[n] + ck[n] * R * delta[n] * res, lo[n]), hi[n])
                finished_count += 1
                k_done = max(k_done, k)
                if finished_count % 25 == 0:
                    save()
                    print(
                        f"[{finished_count}/{N}] {(time.time() - t0) / 60:.1f} min  "
                        + "  ".join(f"{n}={clampi(n, theta[n])}" for n in names),
                        flush=True,
                    )
finally:
    if tmp_book and os.path.exists(tmp_book):
        os.remove(tmp_book)

save()
print("\nfinished. tuned values (also written to", args.out + "):")
for n in names:
    print(f"  {n:15s} {table[n][0]:6d} -> {clampi(n, theta[n])}")
print("\nNext: confirm with  python tests/sprt.py ./chess ./chess ...  (tuned vs untuned) before trusting it.")
