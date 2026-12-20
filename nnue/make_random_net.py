#!/usr/bin/env python3
"""Writes a network with random weights (NOT a trained net!). Only used by the test suite
(tests/nnue_test.cpp, nnue/check_net.py) to check file format and arithmetic.

Legacy usage:
    python nnue/make_random_net.py out.bin [hidden=512]
AEGISNN2 usage:
    python nnue/make_random_net.py out.bin --v2 --hidden 1024 --arch screlu|pairwise [--no-mirror]
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnue_format import BASE_INPUTS, KING_BUCKETS_V2, OUTPUT_BUCKETS, head_shapes, quantize, write_net

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("legacy_hidden", nargs="?", type=int, default=None)
formats = ap.add_mutually_exclusive_group()
formats.add_argument("--v2", action="store_true")
formats.add_argument("--v3", action="store_true", help="combined threat and deep head")
ap.add_argument("--hidden", type=int, default=512)
ap.add_argument("--arch", choices=("screlu", "pairwise"), default="screlu")
ap.add_argument("--king-buckets", type=int, default=KING_BUCKETS_V2)
ap.add_argument("--no-mirror", action="store_true")
ap.add_argument("--seed", type=int, default=5)
args = ap.parse_args()

H = args.legacy_hidden if args.legacy_hidden is not None else args.hidden
rng = np.random.default_rng(args.seed)

if args.v2 or args.v3:
    kb = args.king_buckets
    mirror = not args.no_mirror
    pairwise = args.arch == "pairwise"
    inputs = BASE_INPUTS * kb
    out_in = H if pairwise else 2 * H
    net = quantize(
        rng.normal(0, 0.12, (inputs, H)),
        rng.normal(0.1, 0.2, H),
        rng.normal(0, 0.35, (OUTPUT_BUCKETS, out_in)),
        rng.normal(0, 0.1, OUTPUT_BUCKETS),
        version=3 if args.v3 else 2,
        head={k: rng.uniform(-0.2, 0.2, shape) for k, shape in head_shapes(args.v3, args.v3).items()},
        king_buckets=kb,
        mirror=mirror,
        pairwise=pairwise,
    )
else:
    net = quantize(
        rng.normal(0, 0.12, (BASE_INPUTS, H)),
        rng.normal(0.1, 0.2, H),
        rng.normal(0, 0.35, (OUTPUT_BUCKETS, 2 * H)),
        rng.normal(0, 0.1, OUTPUT_BUCKETS),
        version=1,
    )

write_net(args.out, net)
print(f"wrote {args.out} (v{net.version}, hidden={H}, kb={net.king_buckets}, mirror={net.mirror}, pairwise={net.pairwise})")
