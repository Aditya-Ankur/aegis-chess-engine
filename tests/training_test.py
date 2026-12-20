"""Regression tests for Aegis NNUE calibration, export and mixed-data decoding.

Run from the project root with python -B tests/training_test.py (PyTorch, NumPy).
"""
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nnue"))
import nnue_format as fmt
import train


def example(stm, score, result):
    # White king e1, pawn g3, black king h8 (signed occupancy high bit).
    return struct.pack("<Q16shBB4x", (1 << 4) | (1 << 22) | (1 << 63),
                       bytes([5, 13]), score, result, stm)


class TrainingTest(unittest.TestCase):
    def test_contacts(self):
        # Two white pawns attack d5. The rook on a1 cannot see past a4.
        pieces = [(0, 0, 3), (4, 0, 5), (24, 0, 0), (26, 0, 0), (28, 0, 0),
                  (35, 1, 4), (56, 1, 1), (63, 1, 5)]
        white = fmt.threat_counts(pieces, 0)
        self.assertEqual(white[4], 2)
        self.assertEqual(white[3*6+1], 0)
        self.assertEqual(fmt.threat_counts(pieces[:2] + pieces[3:], 0)[3*6+1], 1)
        np.testing.assert_array_equal(fmt.threat_counts(pieces, 1), np.roll(white, 36))
        # Bit 63 is occupied and padding nibbles need not be zero.
        occ = sum(1 << s for s, _, _ in pieces)
        codes = [pt + 8*c for _, c, pt in pieces]
        packed = bytes(a + (b << 4) for a, b in zip(codes[::2], codes[1::2])) + b'\xff'*12
        raw = b''.join(struct.pack("<Q16shBB4x", occ, packed, 0, 1, stm) for stm in (0, 1))
        rows = torch.tensor(np.frombuffer(raw, np.uint8).reshape(-1, 32))
        decoder = train.SparseDecoder(torch.device("cpu"), 3, 8, True, 1., 400, True)
        np.testing.assert_array_equal(decoder(rows)[-2].numpy(), [white, np.roll(white, 36)])

    def test_v3_heads(self):
        torch.manual_seed(19)
        cpu = torch.device("cpu")
        # White pawn g7 attacks the black king h8.
        raw = b''.join(struct.pack("<Q16shBB4x", (1<<4)|(1<<54)|(1<<63),
                                   bytes([5, 13]), 100, 2, stm) for stm in (0, 1))
        rows = torch.tensor(np.frombuffer(raw, np.uint8).reshape(-1, 32))
        def reference(net):
            return [fmt.evaluate_quantized(net, r['pieces'], r['stm'])
                    for r in map(fmt.decode_record, rows.numpy())]
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp) / 'v1.bin'
            dest = Path(tmp) / 'v3.bin'
            v1 = train.quantized_model(train.SparseNet(768, 32), 1, 1, False, False)
            fmt.write_net(seed, v1)
            for threats, deep, pw in [(True, False, False), (False, True, False),
                                      (True, True, False), (True, True, True)]:
                cfg = dict(version=3, hidden=64, king_buckets=8, mirror=False, pairwise=pw,
                           threats=threats, deep=deep)
                model = train.SparseNet(6144, 64, pw, True, True, threats, deep)
                initial = train.expand_v1(model, seed, cfg)
                self.assertEqual(reference(initial), reference(v1))
                x = train.SparseDecoder(cpu, 3, 8, False, 1., 400, threats)(rows)[:-1]
                with torch.no_grad():
                    for p in model.head.values():
                        p.uniform_(0.01, 0.09)
                    if deep:
                        model.head['readout'].neg_()
                model(*x).sum().backward()
                self.assertTrue(all(p.grad is not None for p in model.head.values()))
                n = train.quantized_model(model, 3, 8, False, pw)
                fmt.write_net(dest, n)
                loaded = train.initialize_from_net(model, dest, cfg)
                self.assertNotEqual(reference(n), reference(initial))
                self.assertEqual(train.quantized_predictor(loaded, cpu)(*x).tolist(), reference(n))
                dest.write_bytes(dest.read_bytes()[:-2])
                with self.assertRaises(ValueError):
                    fmt.read_net(dest)

    def test_factorized_transfer_and_export(self):
        torch.manual_seed(18)
        cpu = torch.device("cpu")
        rows = torch.tensor(np.frombuffer(example(0, 100, 2) + example(1, -100, 0),
                                          np.uint8).reshape(-1, 32))
        src = train.SparseNet(768, 32)
        old = train.quantized_model(src, 1, 1, False, False)
        args = train.SparseDecoder(cpu, 1, 1, False, 1., 400)(rows)
        expected = train.quantized_predictor(old, cpu)(*args[:-1])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed.bin"
            fmt.write_net(path, old)
            for pw in (False, True):
                for mirror in (False, True):
                    cfg = dict(version=2, hidden=64, king_buckets=8, mirror=mirror, pairwise=pw)
                    m = train.SparseNet(6144, 64, pw, factorized=True, qat=True)
                    seed = train.expand_v1(m, path, cfg)
                    x = train.SparseDecoder(cpu, 2, 8, mirror, 1., 400)(rows)
                    if not mirror:
                        torch.testing.assert_close(train.quantized_predictor(seed, cpu)(*x[:-1]), expected)
                    # QAT forward should use precisely the folded export weights.
                    dense = train.SparseNet(6144, 64, pw)
                    dest = Path(tmp) / "v2.bin"
                    fmt.write_net(dest, seed)
                    train.initialize_from_net(dense, dest, cfg)
                    out = m(*x[:-1])
                    torch.testing.assert_close(out, dense(*x[:-1]))
                    out.sum().backward()
                    residual = m.ft.weight.grad.view(8, 768, 64)
                    torch.testing.assert_close(m.shared.grad, residual.sum(0))
                    self.assertGreater(m.shared.grad.abs().sum().item(), 0)
                    opt = torch.optim.AdamW(m.parameters(), lr=0.005)
                    opt.step()
                    m.clip_weights()
                    exported = train.quantized_model(m, 2, 8, mirror, pw)
                    self.assertFalse(np.array_equal(exported.ft_w, seed.ft_w))
                    fmt.write_net(dest, exported)
                    train.initialize_from_net(m, dest, cfg)
                    folded = train.quantized_model(m, 2, 8, mirror, pw)
                    np.testing.assert_array_equal(folded.ft_w, exported.ft_w)

    def test_fold_before_round_and_clip(self):
        m = train.SparseNet(6144, 64, factorized=True, qat=True)
        with torch.no_grad():
            m.shared.fill_(0.4 / fmt.QA)
            m.ft.weight.fill_(0.4 / fmt.QA)
            m.ft.weight[0, 0] = 5
            m.ft.weight[0, 1] = -5
        m.clip_weights()
        net = train.quantized_model(m, 2, 8, False, False)
        self.assertEqual(net.ft_w[0, :3].tolist(), [round(fmt.FT_CLIP * fmt.QA),
                                                   -round(fmt.FT_CLIP * fmt.QA), 1])

    def test_scale_ratio(self):
        self.assertEqual(train.anchored_scales([200, 300, 300]), [400, 600, 600])
        self.assertEqual(train.anchored_scales([160]), [400])
        for k in (0, float("inf"), float("nan"), -10):
            with self.assertRaises(ValueError):
                train.anchored_scales([k, 200])

    def test_source_and_side(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.bin" for i in range(2)]
            paths[0].write_bytes(example(0, 200, 2))
            paths[1].write_bytes(example(1, -300, 0))
            rows, manifest = train.load_data(paths, torch.device("cpu"), None, True)
            self.assertEqual([p.read_bytes()[28] for p in paths], [0, 0])
            self.assertEqual(len(manifest), 2)
            decoder = train.SparseDecoder(torch.device("cpu"), 2, 8, True, .75, [400, 600])
            w, b, _, _, _, targets = decoder(rows[[1, 0]])
            self.assertTrue(torch.allclose(targets, .75 * torch.sigmoid(torch.tensor(.5)) + .25))
            for persp, flat, king in [(0, w, 4), (1, b, 63)]:
                expected = [fmt.feature_index_v2(persp, color, pt, sq, king)
                            for sq, color, pt in fmt.decode_record(rows[0].numpy())["pieces"]]
                self.assertEqual(flat.tolist(), expected * 2)

    def test_warm_start_exact(self):
        torch.manual_seed(9)
        for version, pairwise in [(1, False), (2, False), (2, True)]:
            kb = 1 if version == 1 else 8
            config = dict(version=version, hidden=64, king_buckets=kb,
                          mirror=version == 2, pairwise=pairwise)
            m = train.SparseNet(kb * 768, 64, pairwise)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "seed.bin"
                fmt.write_net(path, train.quantized_model(m, version, kb, version == 2, pairwise))
                blank = train.SparseNet(kb * 768, 64, pairwise)
                train.initialize_from_net(blank, path, config)
                restored = train.quantized_model(blank, version, kb, version == 2, pairwise)
                other = Path(tmp) / "roundtrip.bin"
                fmt.write_net(other, restored)
                self.assertEqual(path.read_bytes(), other.read_bytes())
                with self.assertRaises(ValueError):
                    train.initialize_from_net(blank, path, dict(config, mirror=version == 1))

    def test_v1_sparse_matches_dense(self):
        # Independent legacy implementation. Check both scores and gradients.
        torch.manual_seed(101)
        model = train.SparseNet(768, 64)
        rows = torch.tensor(np.frombuffer(example(0, 100, 2) + example(1, -100, 0),
                                          np.uint8).reshape(-1, 32))
        decoded = train.SparseDecoder(torch.device("cpu"), 1, 1, False, .75, 400)(rows)
        sparse = model(*decoded[:-1])
        x = torch.zeros(2, 768)
        x[0, [5*64+4, 22, 384+5*64+63]] = 1
        x[1, [384+5*64+(4 ^ 56), 384+(22 ^ 56), 5*64+(63 ^ 56)]] = 1
        hidden = (x @ model.ft.weight + model.ft_bias).clamp(0, 1).square()
        dense = model.out(torch.cat([hidden, hidden.flip(0)], dim=1))[:, 0]
        torch.testing.assert_close(sparse, dense)
        for a, b in zip(torch.autograd.grad(sparse.sum(), tuple(model.parameters())),
                        torch.autograd.grad(dense.sum(), tuple(model.parameters()))):
            torch.testing.assert_close(a, b)

    def test_train_only_calibration(self):
        rows = torch.tensor(np.frombuffer(example(0, 100, 2) * 400, np.uint8).reshape(-1, 32))
        manifest = [("a", 200, ""), ("b", 200, "")]
        cpu = torch.device("cpu")
        tr, val, scales = train.source_split(rows, manifest, 20, 9, cpu)
        self.assertEqual(tr.numel(), 360)
        self.assertEqual(val.numel(), 20)
        self.assertFalse(set(tr.tolist()) & set(val.tolist()))
        rows[val, 26] = 0
        self.assertEqual(train.source_split(rows, manifest, 20, 9, cpu)[2], scales)


if __name__ == "__main__":
    unittest.main()
