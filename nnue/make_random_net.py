#!/usr/bin/env python3
"""Writes a network with random weights (NOT a trained net!). Only used by the test suite
(tests/nnue_test.cpp, nnue/check_net.py) to check file format and arithmetic.
usage: python3 make_random_net.py out.bin [hidden=512]"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnue_format import INPUTS, OUTPUT_BUCKETS, quantize, write_net
H = int(sys.argv[2]) if len(sys.argv) > 2 else 512
rng = np.random.default_rng(5)
net = quantize(rng.normal(0, 0.12, (INPUTS, H)), rng.normal(0.1, 0.2, H),
               rng.normal(0, 0.35, (OUTPUT_BUCKETS, 2 * H)), rng.normal(0, 0.1, OUTPUT_BUCKETS))
write_net(sys.argv[1], net)
print("wrote", sys.argv[1])
