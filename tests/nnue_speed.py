"""Short fixed-search A/B for the 1024-unit NNUE kernels. No games or training.

python -B tests/nnue_speed.py Aegis-Run4.exe Aegis-Phase1.exe --runs 6
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nnue"))
from nnue_format import QuantNet, read_net, write_net


def expand(seed, path, pairwise):
    """Replicate the integer epoch-zero model without installing PyTorch."""
    head = seed.out_w
    if not pairwise:
        a = head.reshape(8, 2, 512)
        left = np.trunc(a / 2).astype(np.int16)
        head = np.concatenate((left, a - left), axis=2).reshape(8, 2048)
    write_net(path, QuantNet(np.tile(seed.ft_w, (8, 2)), np.tile(seed.ft_b, 2),
                             head, seed.out_b, 2, 8, False, pairwise))


def request(proc, commands, end="readyok"):
    proc.stdin.write(commands + "\n")
    proc.stdin.flush()
    lines = []
    for line in proc.stdout:
        lines.append(line.strip())
        if line.startswith(end):
            return lines
    raise RuntimeError(f"Engine exited during {commands}: {lines[-3:]}")


def compare(engines, net, runs, fens):
    for proc in engines:
        lines = request(proc, f"setoption name EvalFile value {net}\nisready")
        if not any(s.startswith("info string loaded ") for s in lines):
            raise RuntimeError(f"Could not verify network load: {lines}")
        request(proc, "position startpos\ngo depth 10", "bestmove")
    times = [[], []]
    reference = {}
    for r in range(runs):
        ms = [0, 0]
        nodes = [0, 0]
        for j, fen in enumerate(fens):
            # Rotate which executable goes first. Only one engine searches at a time.
            for i in ((r+j) % 2, (r+j+1) % 2):
                proc = engines[i]
                request(proc, "ucinewgame\nisready")
                lines = request(proc, f"position fen {fen}\ngo depth 12", "bestmove")
                info = next(s for s in reversed(lines) if s.startswith("info depth 12 "))
                parts = info.split()
                signature = (lines[-1], info.split(" nps ")[0], info.split(" pv ")[-1])
                if reference.setdefault(j, signature) != signature:
                    raise RuntimeError(f"Different search at {fen}: {reference[j]} vs {signature}")
                ms[i] += int(parts[parts.index("time")+1])
                nodes[i] += int(parts[parts.index("nodes")+1])
        for i in range(2):
            times[i].append(ms[i])
    if runs >= 10:
        # Resample entire paired passes, retaining the same positions and order.
        before, after = np.asarray(times, dtype=np.float64)
        pairs = np.random.default_rng(49).integers(runs, size=(30000, runs))
        gains = before[pairs].sum(axis=1) / after[pairs].sum(axis=1) - 1
        lo, hi = np.percentile(gains, [2.5, 97.5])
        print(f"{net.name} | aggregate throughput {before.sum()/after.sum()-1:+.2%} "
              f"(paired bootstrap 95% CI {lo:+.2%} to {hi:+.2%}) | "
              f"faster in {np.count_nonzero(after < before)}/{runs} passes")
    a, b = map(median, times)
    print(f"{net.name} | {nodes[0]} nodes | ms {times[0]} vs {times[1]} | "
          f"median {nodes[0]/a/1000:.3f} -> {nodes[0]/b/1000:.3f} Mnps ({(a/b-1)*100:+.1f}%)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--all-openings", action="store_true", help="use Kiwipete and all 50 opening positions")
    parser.add_argument("--net", type=Path, action="append", help="use a specific network instead of the default set")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("need at least one run")
    fens = ["r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"]
    openings = (ROOT / "tests/opening-suite.epd").read_text().splitlines()
    fens += openings if args.all_openings else openings[::10]
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        nets = args.net
        if not nets:
            nets = [ROOT / "nn_run4.bin", Path(tmp) / "screlu.bin", Path(tmp) / "pairwise.bin"]
            seed = read_net(nets[0])
            expand(seed, nets[1], False)
            expand(seed, nets[2], True)
        engines = []
        for path in (args.before, args.after):
            p = stack.enter_context(subprocess.Popen([str(path.resolve())], cwd=tmp, text=True,
                                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE))
            engines.append(p)
            request(p, "uci\nsetoption name Threads value 1\nsetoption name Hash value 16\nisready")
        for net in nets:
            compare(engines, net.resolve(), args.runs, fens)
        for p in engines:
            p.stdin.write("quit\n")
            p.stdin.flush()


if __name__ == "__main__":
    main()
