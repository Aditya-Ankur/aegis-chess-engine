#!/usr/bin/env python3
"""
check_net.py - verifies that the ENGINE evaluates a network file (AEGISNN1 through AEGISNN3)
exactly like the Python integer reference.

    python nnue/check_net.py --engine ./chess --net nn.bin --data datagen.bin
    python nnue/check_net.py --engine ./chess --net nn_v2.bin --epd tests/sweetspot_50.epd
"""
import argparse, os, shutil, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnue_format import read_net, read_records, decode_record, record_to_fen, fen_to_pieces, evaluate_quantized

ap = argparse.ArgumentParser()
ap.add_argument("--engine", default="./chess")
ap.add_argument("--net", required=True)
ap.add_argument("--embedded", action="store_true",
                help="test the standalone executable's default network against --net without setting EvalFile")
src = ap.add_mutually_exclusive_group(required=True)
src.add_argument("--data", help="32-byte datagen .bin file")
src.add_argument("--epd", help="FEN/EPD file (one position per line)")
ap.add_argument("--count", type=int, default=200)
args = ap.parse_args()

net = read_net(args.net)
fens, refs = [], []
if args.data:
    rows = read_records(args.data)
    step = max(1, rows.shape[0] // args.count)
    for i in range(0, rows.shape[0], step)[: args.count]:
        rec = decode_record(rows[i])
        fens.append(record_to_fen(rec))
        refs.append(evaluate_quantized(net, rec["pieces"], rec["stm"]))
else:
    with open(args.epd) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fen = " ".join(line.split()[:4]) + " 0 1"
            fens.append(fen)
            refs.append(evaluate_quantized(net, *fen_to_pieces(fen)))
            if len(fens) >= args.count:
                break

script = "uci\nisready\n" if args.embedded else f"setoption name EvalFile value {os.path.abspath(args.net)}\n"
script += "".join(f"position fen {f}\neval\n" for f in fens) + "quit\n"
if args.embedded:
    if Path(args.engine).read_bytes().count(Path(args.net).read_bytes()) != 1:
        sys.exit("Expected one verbatim copy of the supplied network in the executable.")
    with tempfile.TemporaryDirectory() as tmp:
        exe = shutil.copy2(args.engine, tmp)
        out = subprocess.run([exe], cwd=tmp, input=script, capture_output=True, text=True, check=True).stdout
    if "option name EvalFile type string default embedded" not in out or "readyok" not in out:
        sys.exit("Standalone engine did not initialize with EvalFile=embedded.")
    print("Verified embedded network with no external files.")
else:
    out = subprocess.run([args.engine], input=script, capture_output=True, text=True, check=True).stdout
    info = [l for l in out.splitlines() if l.startswith("info string")]
    print(info[-1] if info else "no 'info string' line: the engine did not load the network")
    if not info or not info[-1].startswith("info string loaded "):
        sys.exit("Requested network failed to load. Refusing to check a fallback network.")
got = [int(l.split(":")[1].split()[0]) for l in out.splitlines() if l.startswith("NNUE eval")]
if len(got) != len(refs):
    sys.exit(f"engine answered {len(got)} of {len(refs)} positions - network load failed?")
diff = [abs(a - b) for a, b in zip(got, refs)]
print(f"{len(refs)} positions: max difference {max(diff)} cp, exact matches {sum(d == 0 for d in diff)}/{len(diff)}")
sys.exit(0 if max(diff) == 0 else 1)
