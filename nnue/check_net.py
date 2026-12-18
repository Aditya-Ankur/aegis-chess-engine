#!/usr/bin/env python3
"""
check_net.py - verifies that the ENGINE evaluates a network file exactly like the Python reference.
Run it after every training run (it takes a few seconds):

    python3 nnue/check_net.py --engine ./chess --net nn.bin --data datagen.bin

It takes positions from the data file, asks the engine for its NNUE evaluation (UCI command "eval"),
computes the same number with integer arithmetic in numpy, and reports any difference.
Expected output: "exact matches 200/200".
"""
import argparse, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnue_format import read_net, read_records, decode_record, record_to_fen, evaluate_quantized

ap = argparse.ArgumentParser()
ap.add_argument("--engine", default="./chess")
ap.add_argument("--net", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--count", type=int, default=200)
args = ap.parse_args()

net = read_net(args.net)
rows = read_records(args.data)
step = max(1, rows.shape[0] // args.count)
fens, refs = [], []
for i in range(0, rows.shape[0], step)[: args.count]:
    rec = decode_record(rows[i])
    fens.append(record_to_fen(rec))
    refs.append(evaluate_quantized(net, rec["pieces"], rec["stm"]))

script = f"setoption name EvalFile value {os.path.abspath(args.net)}\n"
script += "".join(f"position fen {f}\neval\n" for f in fens) + "quit\n"
out = subprocess.run([args.engine], input=script, capture_output=True, text=True).stdout
info = [l for l in out.splitlines() if l.startswith("info string")]
print(info[0] if info else "no 'info string' line: the engine did not load the network")
got = [int(l.split(":")[1].split()[0]) for l in out.splitlines() if l.startswith("NNUE eval")]
if len(got) != len(refs):
    sys.exit(f"engine answered {len(got)} of {len(refs)} positions - is it built with the same HIDDEN as the network?")
diff = [abs(a - b) for a, b in zip(got, refs)]
print(f"{len(refs)} positions: max difference {max(diff)} cp, exact matches {sum(d == 0 for d in diff)}/{len(diff)}")
sys.exit(0 if max(diff) == 0 else 1)
