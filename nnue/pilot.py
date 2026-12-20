"""Reproduce the small local score-only pilot with the stopped Gen2 file.

Run from the repository root with python -B nnue/pilot.py --out path/to/new-run.
Use --controls to also reproduce the capacity, learning rate and objective checks.
Run 4 on Colab uses full Gen1 and both public files instead of these samples.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from nnue_format import read_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    sources = [
        ("gen2.bin", 657867, 120000, 105512),
        ("lc0_t80_47m.bin", 47147700, 94000, 150000),
        ("lc0_t80_23m.bin", 22852300, 46000, 150000),
    ]
    for name, records, _, _ in sources:
        if Path(name).stat().st_size != 32 * records:
            parser.error(f"Expected {records:,} records in {name}")
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(2718)
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    with tempfile.TemporaryDirectory() as folder:
        inputs = []
        for name, _, size, reserved in sources:
            rows = read_records(name)
            # Sample training rows without replacement. Use a disjoint contiguous
            # tail for validation and leave room for separate diagnostic samples.
            val = round(size * .05)
            indices = rng.choice(len(rows) - reserved, size - val, replace=False)
            part = Path(folder) / name
            np.concatenate((rows[indices], rows[-val:])).tofile(part)
            inputs.append(str(part))

        def run(name, version, hidden, buckets, lr, warm=False, lam=.75):
            command = [
                sys.executable, "-B", "-u", str(Path(__file__).with_name("train.py")),
                "--data", *inputs, "--out", str(args.out / name),
                "--fit-scale-per-file", "--anchor-first", "--validate-quantized",
                "--val-size", "13000", "--seed", "2718", "--batch", "1024",
                "--warmup-steps", "10", "--epochs", "4" if warm else "1",
                "--format", version, "--hidden", str(hidden), "--king-buckets", str(buckets),
                "--lr", str(lr), "--lam", str(lam),
            ]
            if warm:
                command += ["--init-net", "nn.bin", "--patience", "2"]
            subprocess.run(command, env=env, check=True)

        run("warm_score", "v1", 512, 1, .0001, warm=True, lam=1)
        if args.controls:
            run("warm", "v1", 512, 1, .0001, warm=True)
            run("warm_high", "v1", 512, 1, .001, warm=True)
            run("control", "v1", 512, 1, .001)
            run("mirror", "v2", 512, 1, .001)
            run("buckets", "v2", 512, 8, .001)
            run("wide", "v2", 1024, 8, .001)


if __name__ == "__main__":
    main()
