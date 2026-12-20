#!/usr/bin/env python3
"""
train.py - sparse GPU trainer for Aegis NNUE (AEGISNN1 through AEGISNN3).

Examples:
    # Transfer Run 4 to eight king buckets while preserving its initial integer evaluation
    python train.py --data gen1.bin lc0_t80_47m.bin lc0_t80_23m.bin --out phase1 \
        --init-net nn_run4.bin --format v2 --hidden 1024 --expand-v1 --no-mirror \
        --factorized --qat --fit-scale-per-file --anchor-first --lam 1 --validate-quantized \
        --lr 0.00005 --epochs 4 --batch 8192 --save-every 1 --shuffle-offset 4 --seed 2718 --val-size 300000

    # Preserve Aegis score units while fine-tuning on self-play and Lc0
    python train.py --data gen1.bin lc0_t80_47m.bin lc0_t80_23m.bin --out run4 \
        --format v1 --hidden 512 --init-net nn.bin --fit-scale-per-file --anchor-first \
        --lr 0.0001 --lam 1 --epochs 4 --patience 2 --validate-quantized

    # AEGISNN2 (8 horizontally mirrored king buckets, hidden 1024, SCReLU)
    python train.py --data "/content/drive/MyDrive/nnue/gen*.bin" --out /content/drive/MyDrive/nnue/v2_h1024 \
        --format v2 --hidden 1024 --arch screlu --epochs 40 --lam 0.75

    # AEGISNN2 with PairwiseMul SCReLU
    python train.py --data gen1.bin --out run_pw --format v2 --hidden 1024 --arch pairwise

    # Legacy AEGISNN1 (768 -> 512x2 -> 8)
    python train.py --data gen1.bin --out run_v1 --format v1 --hidden 512
"""
import argparse
import glob
import hashlib
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnue_format import (
    ATTACK_GEOMETRY, CONTACTS, QH, head_shapes,
    BASE_INPUTS,
    CLIP,
    FT_CLIP,
    KING_BUCKET_LAYOUT_V2,
    KING_BUCKETS_V2,
    OUTPUT_BUCKETS,
    QA,
    QB,
    RECORD_BYTES,
    SCALE,
    decode_record,
    evaluate_quantized,
    quantize,
    read_net,
    write_net,
)


# ------------------------------------------------------------------------------------------ data
def load_data(paths, data_device, max_positions, tag_sources=False):
    sizes = []
    for p in paths:
        n, rem = divmod(os.path.getsize(p), RECORD_BYTES)
        if rem or not n:
            raise ValueError(f"{p}: expected nonempty 32-byte records")
        sizes.append(n)
    total = sum(sizes)
    if max_positions:
        total = min(total, max_positions)
    data = torch.empty((total, RECORD_BYTES), dtype=torch.uint8, device=data_device)
    pos = 0
    chunk = 1 << 20
    manifest = []
    for source, (p, n) in enumerate(zip(paths, sizes)):
        if pos >= total:
            break
        n = min(n, total - pos)
        digest = hashlib.sha256()
        mm = np.memmap(p, dtype=np.uint8, mode="r", shape=(n, RECORD_BYTES))
        for start in range(0, n, chunk):
            if pos >= total:
                break
            part = np.array(mm[start:start + chunk][: total - pos])
            digest.update(part)
            if tag_sources:
                # Byte 28 is padding. Tag only the in-memory copy before shuffling.
                part[:, 28] = source
            data[pos:pos + len(part)] = torch.from_numpy(part).to(data_device)
            pos += len(part)
        print(f"  loaded {p}: {n:,} positions", flush=True)
        manifest.append((os.path.basename(p), n, digest.hexdigest()))
    return data, manifest


def make_split_indices(n_total, n_val, seed):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    perm = torch.randperm(n_total, generator=g)
    val_idx = perm[:n_val].clone()
    train_idx = perm[n_val:].clone()
    return train_idx, val_idx


def source_split(data, manifest, n_val, seed, device):
    """Hold out a contiguous tail per file. Leave a gap to limit same-game leakage."""
    train, val, scales = [], [], []
    g = torch.Generator().manual_seed(seed)
    start = 0
    dtype = torch.int32 if len(data) < 2**31 else torch.int64
    for name, n, _ in manifest:
        if n < 20:
            raise ValueError(f"{name}: too few records for separate calibration")
        end = start + n
        split = end - max(1, round(n_val * n / len(data)))
        stop = split - min(512, n // 20)
        train.append(torch.arange(start, stop, dtype=dtype))
        val.append(torch.arange(split, end, dtype=dtype))
        sample = torch.randint(start, stop, (min(200_000, stop-start),), generator=g)
        scale = fit_target_scale(data, sample, device)
        scales.append(scale)
        print(f"  {name}: {stop-start:,} train, {end-split:,} val, K={scale:.2f}", flush=True)
        start = end
    return torch.cat(train), torch.cat(val), scales


def anchored_scales(fitted, reference=SCALE):
    """Preserve the first source's cp convention. Only transfer relative WDL scales.

    If score_i / K_i == score_0 / K_0, both scores get the target originally
    used for Aegis self-play, sigmoid(score_0 / reference).
    """
    if any(not math.isfinite(k) or k <= 0 for k in [reference, *fitted]):
        raise ValueError("Invalid calibration scale")
    return [reference * (k / fitted[0]) for k in fitted]


class SparseDecoder:
    """Decodes 32-byte records on GPU into sparse EmbeddingBag inputs for both perspectives."""

    def __init__(self, device, version, king_buckets, mirror, lam, target_scale, threats=False):
        self.dev = device
        self.version = version
        self.king_buckets = king_buckets
        self.mirror = mirror
        self.lam = lam
        self.target_scale = (torch.tensor(target_scale, device=device, dtype=torch.float32)
                             if isinstance(target_scale, list) else float(target_scale))
        self.sq = torch.arange(64, device=device, dtype=torch.long)
        self.kb_map = torch.tensor(KING_BUCKET_LAYOUT_V2, device=device, dtype=torch.long)
        self.geometry = torch.as_tensor(ATTACK_GEOMETRY, device=device) if threats else None

    def contacts(self, occ, bits, nib, stm):
        # The occupied squares in increasing order correspond to the 32 packed nibbles.
        squares = self.sq.expand_as(bits).masked_fill(~bits, 64).sort(1).values[:, :32]
        valid = squares < 64
        squares = squares.clamp_max(63)
        colour, pt = nib >> 3, nib & 7
        between = self.geometry[nib[:, :, None], squares[:, :, None], squares[:, None, :]]
        hits = (between & occ[:, None, None]) == 0
        hits &= valid[:, :, None] & valid[:, None, :]
        hits &= colour[:, :, None] != colour[:, None, :]
        index = ((colour ^ stm[:, None]) * 36 + pt * 6)[:, :, None] + pt[:, None, :]
        # Padding nibbles may be arbitrary. Keep all scatter indices in range.
        index.masked_fill_(~hits, 0)
        out = torch.zeros((occ.shape[0], CONTACTS), dtype=torch.float32, device=self.dev)
        return out.scatter_add_(1, index.flatten(1), hits.flatten(1).float())

    def __call__(self, rows):
        if rows.device != self.dev:
            rows = rows.to(self.dev, non_blocking=True)
        B = rows.shape[0]
        sq = self.sq

        occ = rows[:, :8].contiguous().view(torch.int64).squeeze(1)
        pcs = rows[:, 8:24]
        score = rows[:, 24:26].contiguous().view(torch.int16).squeeze(1).float()
        result = rows[:, 26].float() / 2.0
        stm = rows[:, 27].long()

        bits = ((occ.unsqueeze(1) >> sq) & 1).bool()                             # [B, 64]
        counts = bits.sum(1)                                                     # [B]
        order = (torch.cumsum(bits.long(), dim=1) - 1).clamp_(min=0)
        nib = torch.stack([pcs & 15, pcs >> 4], dim=2).reshape(B, 32).long()
        code = nib.gather(1, order)
        colour = code >> 3
        ptype = code & 7

        sq_row = sq.unsqueeze(0)
        if self.version >= 2 and (self.king_buckets > 1 or self.mirror):
            w_king_mask = bits & (colour == 0) & (ptype == 5)
            b_king_mask = bits & (colour == 1) & (ptype == 5)
            ksq_w = w_king_mask.long().argmax(dim=1)
            ksq_b = b_king_mask.long().argmax(dim=1)
            rel_kw = ksq_w
            rel_kb = ksq_b ^ 56
            if self.mirror:
                flip_w = ((rel_kw & 7) >= 4).long().unsqueeze(1) * 7
                flip_b = ((rel_kb & 7) >= 4).long().unsqueeze(1) * 7
            else:
                flip_w = 0
                flip_b = 0
            if self.king_buckets > 1:
                kb_off_w = self.kb_map[rel_kw].unsqueeze(1) * BASE_INPUTS
                kb_off_b = self.kb_map[rel_kb].unsqueeze(1) * BASE_INPUTS
            else:
                kb_off_w = 0
                kb_off_b = 0
            idx_w = kb_off_w + (colour != 0).long() * 384 + ptype * 64 + (sq_row ^ flip_w)
            idx_b = kb_off_b + (colour != 1).long() * 384 + ptype * 64 + ((sq_row ^ 56) ^ flip_b)
        else:
            idx_w = (colour != 0).long() * 384 + ptype * 64 + sq_row
            idx_b = (colour != 1).long() * 384 + ptype * 64 + (sq_row ^ 56)

        flat_w = idx_w[bits]
        flat_b = idx_b[bits]
        offsets = torch.empty(B, dtype=torch.long, device=self.dev)
        offsets[0] = 0
        offsets[1:] = counts[:-1].cumsum(0)

        bucket = ((counts - 2) // 4).clamp_(0, OUTPUT_BUCKETS - 1)
        score_stm = torch.where(stm == 1, -score, score)
        result_stm = torch.where(stm == 1, 1.0 - result, result)
        scale = self.target_scale
        if torch.is_tensor(scale):
            scale = scale[rows[:, 28].long()]
        target = self.lam * torch.sigmoid(score_stm / scale) + (1.0 - self.lam) * result_stm
        if self.geometry is not None:
            return flat_w, flat_b, offsets, stm, bucket, self.contacts(occ, bits, nib, stm), target
        return flat_w, flat_b, offsets, stm, bucket, target


def fit_target_scale(data, indices, device, max_samples=200_000):
    """Fit a sigmoid to the source scores and game outcomes."""
    sample_idx = indices[:max_samples]
    rows = data[sample_idx.to(data.device)].to(device)
    score = rows[:, 24:26].contiguous().view(torch.int16).squeeze(1).float()
    result = rows[:, 26].float() / 2.0
    lo, hi = 100.0, 800.0
    for _ in range(28):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        l1 = ((torch.sigmoid(score / m1) - result) ** 2).mean().item()
        l2 = ((torch.sigmoid(score / m2) - result) ** 2).mean().item()
        if l1 < l2:
            hi = m2
        else:
            lo = m1
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------------------------------ model
def fake_quant(x, scale):
    """Use the export grid in the forward pass and identity gradients on master weights."""
    return x + ((x.detach() * scale).round() / scale - x.detach())


class SparseNet(nn.Module):
    def __init__(self, inputs, hidden, pairwise=False, factorized=False, qat=False,
                 threats=False, deep=False):
        super().__init__()
        self.inputs = inputs
        self.hidden = hidden
        self.pairwise = pairwise
        self.qat = qat
        self.ft = nn.EmbeddingBag(inputs, hidden, mode="sum")
        self.shared = None
        if factorized:
            if inputs <= BASE_INPUTS or inputs % BASE_INPUTS:
                raise ValueError("factorization requires multiple king buckets")
            self.shared = nn.Parameter(torch.empty(BASE_INPUTS, hidden))
        self.ft_bias = nn.Parameter(torch.zeros(hidden))
        out_in = hidden if pairwise else 2 * hidden
        self.out = nn.Linear(out_in, OUTPUT_BUCKETS)

        # Avoid EmbeddingBag's default N(0, 1) init, which saturates SCReLU immediately.
        if self.shared is None:
            nn.init.uniform_(self.ft.weight, -0.04, 0.04)
        else:
            nn.init.uniform_(self.shared, -0.04, 0.04)
            nn.init.zeros_(self.ft.weight)
        nn.init.zeros_(self.ft_bias)
        nn.init.normal_(self.out.weight, 0.0, 1.0 / math.sqrt(out_in))
        nn.init.zeros_(self.out.bias)
        self.head = nn.ParameterDict()
        for key, shape in head_shapes(threats, deep).items():
            param = nn.Parameter(torch.zeros(shape))
            if key in ("w1", "w2") or (key == "contacts" and deep):
                nn.init.uniform_(param, -0.125, 0.125)
            elif key in ("b1", "b2"):
                nn.init.constant_(param, 0.25)
            # Zero-initialize the final projection to preserve the original score.
            self.head[key] = param

    def folded_weights(self):
        if self.shared is None:
            return self.ft.weight
        residual = self.ft.weight.view(-1, BASE_INPUTS, self.hidden)
        return (residual + self.shared).flatten(0, 1)

    def residual(self, us, them, contacts):
        qat = self.training and self.qat
        h = {k: fake_quant(v, QH) if qat else v for k, v in self.head.items()}
        extra = contacts @ h["contacts"] if "contacts" in h else 0
        if "w1" not in h:
            return extra

        def clipped(x):
            x = x.clamp(0, 1)
            if qat:
                # C++ truncates positive activations onto the QA grid.
                x = x + ((x.detach() * QA).floor() / QA - x.detach())
            return x

        x = torch.cat((us[:, :16], them[:, :16]), 1).clamp(0, 1)
        x = clipped(x @ h["w1"] + h["b1"] + extra)
        x = clipped(x @ h["w2"] + h["b2"])
        return x @ h["readout"]

    def forward(self, flat_w, flat_b, offsets, stm, bucket, contacts=None):
        # Fold once for both perspectives. Quantize AFTER summing shared and bucket weights.
        ft, bias = self.folded_weights(), self.ft_bias
        ow, ob = self.out.weight, self.out.bias
        if self.qat and self.training:
            ft, bias = fake_quant(ft, QA), fake_quant(bias, QA)
            ow, ob = fake_quant(ow, QB), fake_quant(ob, QA * QB)
        emb_w = nn.functional.embedding_bag(flat_w, ft, offsets, mode="sum") + bias
        emb_b = nn.functional.embedding_bag(flat_b, ft, offsets, mode="sum") + bias
        black = (stm == 1).unsqueeze(1)
        a_us = torch.where(black, emb_b, emb_w)
        a_them = torch.where(black, emb_w, emb_b)

        if self.pairwise:
            h = self.hidden // 2
            u = a_us[:, :h].clamp(0.0, 1.0) * a_us[:, h:].clamp(0.0, 1.0)
            t = a_them[:, :h].clamp(0.0, 1.0) * a_them[:, h:].clamp(0.0, 1.0)
            a = torch.cat([u, t], dim=1)
        else:
            a = torch.cat([a_us, a_them], dim=1).clamp(0.0, 1.0)
            a = a * a
        o = nn.functional.linear(a, ow, ob)
        if self.head:
            with torch.autocast(device_type=o.device.type, enabled=False):
                o = o.float() + self.residual(a_us.float(), a_them.float(), contacts)
        return o.gather(1, bucket.unsqueeze(1)).squeeze(1)

    @torch.no_grad()
    def clip_weights(self):
        if self.shared is None:
            self.ft.weight.clamp_(-FT_CLIP, FT_CLIP)
        else:
            # Bound the effective row, not each summand independently.
            self.ft.weight.view(-1, BASE_INPUTS, self.hidden).clamp_(
                min=-FT_CLIP - self.shared, max=FT_CLIP - self.shared)
        self.ft_bias.clamp_(-FT_CLIP, FT_CLIP)
        self.out.weight.clamp_(-CLIP, CLIP)
        for param in self.head.values():
            param.clamp_(-2, 2)


def quantized_model(model, version, king_buckets, mirror, pairwise):
    ft_w = model.folded_weights().detach().float().cpu().numpy().copy()
    ft_b = model.ft_bias.detach().float().cpu().numpy().copy()                   # (H,)
    out_w = model.out.weight.detach().float().cpu().numpy().copy()               # (8, H or 2H)
    out_b = model.out.bias.detach().float().cpu().numpy().copy()                 # (8,)
    head = {k: v.detach().float().cpu().numpy() for k, v in model.head.items()}
    return quantize(ft_w, ft_b, out_w, out_b, version=version, head=head,
                    king_buckets=king_buckets, mirror=mirror, pairwise=pairwise)


@torch.no_grad()
def initialize_from_net(model, path, config):
    """Start from an engine export with exactly the same feature map and head."""
    net = read_net(path)
    for key, expected in config.items():
        if getattr(net, key) != expected:
            raise ValueError(f"{path}: incompatible {key} (expected {expected})")
    if set(net.head) != set(model.head):
        raise ValueError("residual head mismatch")
    for key, param in model.head.items():
        param.copy_(torch.from_numpy(net.head[key]).float() / QH)
    for param, weights, scale in (
        (model.ft.weight, net.ft_w, QA), (model.ft_bias, net.ft_b, QA),
        (model.out.weight, net.out_w, QB), (model.out.bias, net.out_b, QA * QB)
    ):
        param.copy_(torch.from_numpy(weights).float() / scale)
    if model.shared is not None:
        rows = model.ft.weight.view(-1, BASE_INPUTS, model.hidden)
        model.shared.copy_(rows.mean(dim=0))
        rows.sub_(model.shared)
    return net


@torch.no_grad()
def expand_v1(model, path, config):
    """Lift V1 into V2/V3 at the original SCReLU width or twice that width."""
    net = read_net(path)
    same_width = model.hidden == net.hidden and not model.pairwise
    if (net.version != 1 or config["version"] not in (2, 3) or not (same_width or model.hidden == 2 * net.hidden)
            or model.inputs != BASE_INPUTS * config["king_buckets"]):
        raise ValueError("V1 expansion needs same-width SCReLU or a double-width V2/V3 model")
    # Mirroring maps kings on e-h to a-d. Preserve those positions' orientation in the seed.
    flip = 7 if config["mirror"] else 0
    base = torch.from_numpy(net.ft_w[np.arange(BASE_INPUTS) ^ flip]).to(model.ft.weight) / QA
    # Sub-half-step perturbations break symmetry while preserving all initial integer rows.
    expanded = base
    if not same_width:
        noise = torch.empty_like(base).uniform_(-0.4 / QA, 0.4 / QA)
        expanded = torch.cat((base + noise, base - noise), dim=1)
    if model.shared is not None:
        model.shared.copy_(expanded)
        model.ft.weight.zero_()
    else:
        model.ft.weight.view(-1, BASE_INPUTS, model.hidden).copy_(expanded)
    model.ft_bias.copy_(torch.from_numpy(net.ft_b).float().repeat(model.hidden // net.hidden) / QA)
    head = torch.from_numpy(net.out_w).float()
    if not same_width and not model.pairwise:
        # Split each integer coefficient within its own perspective, preserving odd values.
        head = head.reshape(OUTPUT_BUCKETS, 2, net.hidden)
        left = (head / 2).trunc()
        head = torch.cat((left, head - left), dim=2).flatten(1)
    # PairwiseMul starts at x*x using the two copies, so its head is already the right size.
    model.out.weight.copy_(head / QB)
    model.out.bias.copy_(torch.from_numpy(net.out_b).float() / (QA * QB))
    model.clip_weights()
    return quantized_model(model, config["version"], config["king_buckets"], config["mirror"], model.pairwise)


def save_atomic(path, writer):
    tmp = path + ".tmp"
    writer(tmp)
    os.replace(tmp, path)


def quantized_predictor(net, device):
    """Batched equivalent of evaluate_quantized, including both truncations."""
    # FP32 sums of at most 33 bounded integer weights are exact.
    ft = torch.as_tensor(net.ft_w, device=device, dtype=torch.float32)
    bias = torch.as_tensor(net.ft_b, device=device, dtype=torch.float32)
    weights = torch.as_tensor(net.out_w, device=device, dtype=torch.int32)
    out_bias = torch.as_tensor(net.out_b, device=device, dtype=torch.int32)

    head = {k: torch.as_tensor(v, device=device, dtype=torch.int32) for k, v in net.head.items()}

    def predict(flat_w, flat_b, offsets, stm, bucket, contacts=None):
        def features(flat):
            x = nn.functional.embedding_bag(flat, ft, offsets, mode="sum")
            x = (x + bias).clamp_(0, QA).int()
            if net.pairwise:
                left, right = x.chunk(2, dim=1)
                return left * right, x[:, :16]
            return x * x, x[:, :16]

        (w, wc), (b, bc) = features(flat_w), features(flat_b)
        black = stm.bool().unsqueeze(1)
        us, them = weights[bucket].chunk(2, dim=1)
        dot = (torch.where(black, b, w) * us + torch.where(black, w, b) * them).sum(1)
        s = torch.div(dot, QA, rounding_mode="trunc") + out_bias[bucket]
        if head:
            # Exact integer matmul on both CPU and CUDA, including both hidden truncations.
            def mm(x, weight):
                return (x.int().unsqueeze(2) * weight).sum(1)

            extra = mm(contacts, head["contacts"]) if net.threats else 0
            if net.deep:
                x = torch.cat((torch.where(black, bc, wc), torch.where(black, wc, bc)), 1)
                x = ((mm(x, head["w1"]) + QA * (head["b1"] + extra)) // QH).clamp(0, QA)
                x = ((mm(x, head["w2"]) + QA * head["b2"]) // QH).clamp(0, QA)
                delta = mm(x, head["readout"])
            else:
                delta = QA * extra
            s += torch.div(delta.gather(1, bucket[:, None]).flatten(), QH // QB, rounding_mode="trunc")
        return torch.div(s * SCALE, QA * QB, rounding_mode="trunc")
    return predict


@torch.no_grad()
def check_export(model, net, data, val_idx, decoder, n=64):
    """Compare float model vs quantized integer reference on held-out positions."""
    # val_idx is grouped by file in mixed runs. Include all sources in this check.
    idx = val_idx[torch.linspace(0, len(val_idx)-1, min(n, len(val_idx))).long()].to(data.device)
    rows = data[idx]
    *features, _ = decoder(rows)
    model.eval()
    cp_float = model(*features).float().cpu().numpy() * SCALE
    model.train()
    rows_cpu = rows.cpu().numpy()
    diffs = []
    for i in range(rows_cpu.shape[0]):
        rec = decode_record(rows_cpu[i].tobytes())
        cp_int = evaluate_quantized(net, rec["pieces"], rec["stm"])
        diffs.append(abs(cp_int - cp_float[i]))
    return float(np.mean(diffs)), float(np.max(diffs))


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="datagen.bin file(s) or globs")
    ap.add_argument("--out", default="nnue_out", help="output folder (nn.bin + checkpoint.pt are written here)")
    ap.add_argument("--format", choices=("v1", "v2", "v3"), default="v2")
    ap.add_argument("--threats", action="store_true", help="V3 piece attack counts")
    ap.add_argument("--deep", action="store_true", help="V3 residual 32 -> 16 -> 16 -> 8 head")
    ap.add_argument("--hidden", type=int, default=1024, help="hidden accumulator size (e.g. 512, 768, 1024, 1536)")
    ap.add_argument("--arch", choices=("screlu", "pairwise"), default="screlu")
    ap.add_argument("--king-buckets", type=int, default=KING_BUCKETS_V2, help="1 or 8 (for V2/V3)")
    ap.add_argument("--no-mirror", action="store_true", help="disable horizontal king mirroring for V2/V3")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--shuffle-offset", type=int, default=0,
                    help="skip this many epoch permutations without changing calibration or validation")
    ap.add_argument("--save-every", type=int, default=10,
                    help="export an additional numbered network every N epochs")
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-final-ratio", type=float, default=0.02)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=1e-5, help="AdamW weight decay on output weights only")
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--lam", type=float, default=0.75, help="weight of search score vs game result (1 = score only)")
    ap.add_argument("--target-scale", type=float, default=float(SCALE), help="sigmoid scale K for search score target")
    calibration = ap.add_mutually_exclusive_group()
    calibration.add_argument("--fit-scale", action="store_true", help="fit one sigmoid scale on training data")
    calibration.add_argument("--fit-scale-per-file", action="store_true",
                             help="fit K separately on each file and hold out each file's tail")
    ap.add_argument("--anchor-first", action="store_true",
                    help="with --fit-scale-per-file, keep the first file on --target-scale (Aegis first)")
    ap.add_argument("--init-net", help="fine-tune a matching exported NNUE instead of random initialization")
    ap.add_argument("--expand-v1", action="store_true", help="lift --init-net into same-width or double-width V2/V3")
    ap.add_argument("--factorized", action="store_true", help="learn shared piece-square features plus king-bucket residuals")
    ap.add_argument("--qat", action="store_true", help="simulate exported weight rounding during training")
    ap.add_argument("--patience", type=int, default=0, help="stop after N epochs without improvement, 0 disables")
    ap.add_argument("--validate-quantized", action="store_true",
                    help="select nn_best.bin by validation loss after integer quantization")
    ap.add_argument("--wdl-loss-power", type=float, default=2.0, help="exponent for |sigmoid(out) - target|^p (2.0=MSE, 2.5=SF-style)")
    ap.add_argument("--val-size", type=int, default=200_000)
    ap.add_argument("--max-positions", type=int, default=0, help="use only the first N positions (0 = all)")
    ap.add_argument("--cpu-data", action="store_true", help="keep raw dataset in CPU RAM and stream batches to GPU")
    ap.add_argument("--no-amp", action="store_true", help="disable fp16 mixed precision")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/checkpoint.pt")
    ap.add_argument("--checkpoint-minutes", type=float, default=0,
                    help="also save mid-epoch progress at this interval (0 disables)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.anchor_first and not args.fit_scale_per_file:
        ap.error("--anchor-first requires --fit-scale-per-file")
    if args.patience < 0 or args.epochs < 1 or args.batch < 1:
        ap.error("invalid patience, epoch count or batch size")
    if args.shuffle_offset < 0 or args.save_every < 1:
        ap.error("expected a nonnegative shuffle offset and a positive export interval")
    if (args.init_net and os.path.isdir(args.out)
            and os.path.samefile(os.path.dirname(os.path.abspath(args.init_net)), args.out)):
        ap.error("keep --init-net outside the run output directory")

    version = int(args.format[1])
    if (version == 3) != (args.threats or args.deep):
        ap.error("use --format v3 with --threats, --deep, or both")
    king_buckets = 1 if version == 1 else args.king_buckets
    mirror = False if version == 1 else (not args.no_mirror)
    pairwise = False if version == 1 else (args.arch == "pairwise")

    if version == 1 and args.arch == "pairwise":
        sys.exit("--arch pairwise requires --format v2/v3")
    if args.expand_v1 and (version == 1 or not args.init_net):
        ap.error("--expand-v1 requires --format v2/v3 and --init-net")
    if args.factorized and king_buckets <= 1:
        ap.error("--factorized requires multiple king buckets")
    if king_buckets not in (1, KING_BUCKETS_V2):
        sys.exit(f"--king-buckets must be 1 or {KING_BUCKETS_V2}")
    if not 16 <= args.hidden <= 4096 or args.hidden % (32 if pairwise else 16) != 0:
        sys.exit(f"--hidden must be within 16..4096 and divisible by {32 if pairwise else 16}")

    inputs = BASE_INPUTS * king_buckets
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_device = torch.device("cpu") if (args.cpu_data or device.type == "cpu") else device
    use_amp = device.type == "cuda" and not args.no_amp

    print(f"device: {device}  data_device: {data_device}  amp: {use_amp}")
    print(f"format: AEGISNN{version}  inputs: {inputs} (kb={king_buckets}, mirror={mirror})  "
          f"hidden: {args.hidden}  arch: {'pairwise' if pairwise else 'screlu'}")
    os.makedirs(args.out, exist_ok=True)

    paths = []
    for pattern in args.data:
        paths += sorted(glob.glob(pattern)) or [pattern]
    if len(set(map(os.path.realpath, paths))) != len(paths):
        ap.error("duplicate input file")
    if args.fit_scale_per_file and (len(paths) > 256 or args.max_positions):
        ap.error("--fit-scale-per-file requires full input files (up to 256)")
    print("loading data ...", flush=True)
    data, manifest = load_data(paths, data_device, args.max_positions or None, args.fit_scale_per_file)
    n_total = data.shape[0]
    if n_total < 2:
        ap.error("need at least two positions")
    n_val = max(1, min(args.val_size, n_total // 20))
    recipe = {k: v for k, v in vars(args).items()
              if k not in ("data", "out", "resume", "cpu_data", "checkpoint_minutes",
                           "init_net", "anchor_first", "patience", "save_every", "shuffle_offset")}
    if args.shuffle_offset:
        recipe["shuffle_offset"] = args.shuffle_offset
    for flag in ("factorized", "qat", "expand_v1", "threats", "deep"):
        if not recipe[flag]:
            del recipe[flag]  # unchanged V1/V2 runs can still resume
    # Preserve resume compatibility with Run 3 when the new options are off.
    if args.anchor_first:
        recipe["anchor_first"] = True
    if args.init_net:
        with open(args.init_net, "rb") as f:
            recipe["init_sha256"] = hashlib.sha256(f.read()).hexdigest()
    recipe["sources"] = manifest

    ckpt_path = os.path.join(args.out, "checkpoint.pt")
    ck = None
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ck.get("recipe", recipe) != recipe or ("recipe" not in ck and args.fit_scale_per_file):
            sys.exit("Checkpoint data or settings changed. Use a separate --out directory.")
        cfg = ck.get("config", {})
        if cfg and (cfg.get("version") != version or cfg.get("hidden") != args.hidden or
                    cfg.get("king_buckets") != king_buckets or cfg.get("mirror") != mirror or
                    cfg.get("pairwise") != pairwise):
            sys.exit(f"checkpoint config {cfg} does not match CLI flags")

    target_scale = args.target_scale
    if args.fit_scale_per_file:
        train_idx, val_idx, target_scale = source_split(data, manifest, n_val, args.seed, device)
        if args.anchor_first:
            target_scale = anchored_scales(target_scale, args.target_scale)
    elif ck is not None and "val_idx" in ck and "train_idx" in ck:
        train_idx = ck["train_idx"].to("cpu")
        val_idx = ck["val_idx"].to("cpu")
        if len(train_idx) + len(val_idx) != n_total:
            sys.exit("Legacy checkpoint length differs from input data")
    else:
        train_idx, val_idx = make_split_indices(n_total, n_val, args.seed)
    print(f"{n_total:,} positions: {train_idx.numel():,} train, {val_idx.numel():,} holdout val", flush=True)

    if ck is not None and "target_scale" in ck:
        target_scale = ck["target_scale"]
    elif args.fit_scale:
        target_scale = fit_target_scale(data, train_idx, device)

    decoder = SparseDecoder(device, version, king_buckets, mirror, args.lam, target_scale, args.threats)
    model = SparseNet(inputs, args.hidden, pairwise, args.factorized, args.qat, args.threats, args.deep).to(device)
    config = dict(version=version, hidden=args.hidden, king_buckets=king_buckets,
                  mirror=mirror, pairwise=pairwise)
    if version == 3:
        config.update(threats=args.threats, deep=args.deep)
        print(f"V3 threats={args.threats}, deep={args.deep}", flush=True)
    initial = None
    if args.init_net and ck is None:
        initializer = expand_v1 if args.expand_v1 else initialize_from_net
        initial = initializer(model, args.init_net, config)
        if args.expand_v1 and mirror:
            print("Mirroring changes V1 scores. Epoch zero measures the converted model.", flush=True)
    no_decay = [model.ft.weight, model.ft_bias, model.out.bias]
    if model.shared is not None:
        no_decay.append(model.shared)
    no_decay.extend(model.head.parameters())
    opt = torch.optim.AdamW([
        {"params": no_decay, "weight_decay": 0.0},
        {"params": [model.out.weight], "weight_decay": args.weight_decay},
    ], lr=args.lr)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    steps_per_epoch = math.ceil(train_idx.numel() / args.batch)
    total_steps = steps_per_epoch * args.epochs
    start_epoch = 0
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if ck.get("scaler") and use_amp:
            scaler.load_state_dict(ck["scaler"])
        start_epoch = ck["epoch"]
        print(f"resumed from epoch {start_epoch}", flush=True)

    loss_pow = args.wdl_loss_power
    def loss_fn(pred_out, target):
        diff = (torch.sigmoid(pred_out.float()) - target).abs()
        return (diff ** loss_pow).mean()

    def lr_at(step):
        if args.warmup_steps > 0 and step < args.warmup_steps:
            return args.lr * float(step + 1) / float(args.warmup_steps)
        denom = max(1, total_steps - args.warmup_steps)
        t = min(1.0, max(0.0, (step - args.warmup_steps) / denom))
        return args.lr * (args.lr_final_ratio + (1.0 - args.lr_final_ratio) * 0.5 * (1.0 + math.cos(math.pi * t)))

    def validate(net):
        model.eval()
        predict = quantized_predictor(net, device) if args.validate_quantized else None
        losses, float_losses, cp_errors, scores = [], [], [], []
        with torch.no_grad():
            for i in range(0, val_idx.numel(), args.batch):
                idx = val_idx[i:i + args.batch].to(data.device)
                *features, target = decoder(data[idx])
                out = model(*features)
                if predict:
                    float_losses.append((torch.sigmoid(out.float()) - target).abs() ** loss_pow)
                    cp = predict(*features).float()
                    cp_errors.append((cp - out.float() * SCALE).abs())
                    out = cp / SCALE
                diff = (torch.sigmoid(out.float()) - target).abs()
                losses.append(diff ** loss_pow)
                if args.anchor_first:
                    scores.append(out * SCALE)
        values = torch.cat(losses)
        if predict:
            print(f"  float val {torch.cat(float_losses).mean().item():.7f}, "
                  f"integer val {values.mean().item():.7f}, "
                  f"export MAE {torch.cat(cp_errors).mean().item():.2f} cp", flush=True)
        if args.fit_scale_per_file:
            heldout = data[val_idx.to(data.device)].to(device)
            tags = heldout[:, 28]
            if args.anchor_first:
                white = torch.cat(scores) * (1 - 2 * heldout[:, 27].float())
                label = heldout[:, 24:26].contiguous().view(torch.int16).flatten().float()
                label *= args.target_scale / decoder.target_scale[tags.long()]
            for j, (name, _, _) in enumerate(manifest):
                mask = tags == j
                line = f"  {name} val loss {values[mask].mean().item():.7f}"
                if args.anchor_first:
                    w, y = white[mask], label[mask]
                    line += (f" | score MAE {(w-y).abs().mean().item():.1f} cp"
                             f" | prediction/label RMS {w.square().mean().sqrt().item():.1f}"
                             f"/{y.square().mean().sqrt().item():.1f} cp")
                print(line, flush=True)
        model.train()
        return values.mean().item()

    print(f"{steps_per_epoch:,} steps/epoch, {total_steps:,} total  lam={args.lam}  "
          f"target_scale={target_scale}  loss_pow={loss_pow}  quantized_val={args.validate_quantized}", flush=True)
    t_start = time.time()
    best_val = float(ck.get("best_val", float("inf"))) if ck is not None else float("inf")
    best_epoch = ck.get("best_epoch", start_epoch) if ck else 0

    def checkpoint(epoch, next_step):
        state = dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                     epoch=epoch, next_step=next_step, best_val=best_val, best_epoch=best_epoch, config=config,
                     target_scale=target_scale, recipe=recipe)
        save_atomic(ckpt_path, lambda path: torch.save(state, path))

    def save_net(name, net):
        save_atomic(os.path.join(args.out, name), lambda path: write_net(path, net))

    if initial is not None:
        best_val = validate(initial)
        if not math.isfinite(best_val):
            raise FloatingPointError("Nonfinite initial validation loss")
        if args.expand_v1:
            save_net("nn_epoch0.bin", initial)
        save_net("nn_best.bin", initial)
        checkpoint(0, 0)
        print(f"Starting network (epoch 0) val loss {best_val:.7f}", flush=True)

    for epoch in range(start_epoch, args.epochs):
        if args.patience and epoch - best_epoch >= args.patience:
            print(f"Early stop after {epoch} epochs. Best epoch {best_epoch}.", flush=True)
            break
        # Rebuild this epoch's order on CPU even if Colab assigns a different GPU.
        rng = torch.Generator().manual_seed(args.seed + args.shuffle_offset + epoch + 1)
        perm = torch.randperm(len(train_idx), generator=rng, dtype=train_idx.dtype)
        epoch_idx = train_idx[perm].to(data_device)
        del perm
        t_epoch = time.time()
        last_save = t_epoch
        first = ck.get("next_step", 0) if ck and epoch == start_epoch else 0
        for s in range(first, steps_per_epoch):
            step = epoch * steps_per_epoch + s
            cur_lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            idx = epoch_idx[s * args.batch:(s + 1) * args.batch]
            *features, target = decoder(data[idx])
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                out = model(*features)
            loss = loss_fn(out, target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            model.clip_weights()
            timed_save = (args.checkpoint_minutes > 0 and s+1 < steps_per_epoch
                          and time.time() - last_save >= args.checkpoint_minutes * 60)
            if s % 200 == 0 or s == steps_per_epoch - 1 or timed_save:
                current = loss.item()
                if not math.isfinite(current):
                    raise FloatingPointError("Nonfinite training loss")
                seen = min((s + 1) * args.batch, len(epoch_idx))
                speed = (seen - first * args.batch) / max(time.time() - t_epoch, 1e-6)
                print(f"  epoch {epoch + 1} step {s+1}/{steps_per_epoch} loss {current:.6f} "
                      f"lr {cur_lr:.2e} {speed:,.0f} pos/s, epoch ETA {(len(epoch_idx)-seen)/speed/60:.1f} min", flush=True)
            if timed_save:
                checkpoint(epoch, s + 1)
                last_save = time.time()
                print(f"  saved checkpoint after step {s+1}", flush=True)

        del epoch_idx
        net = quantized_model(model, version, king_buckets, mirror, pairwise)
        val_loss = validate(net)
        if not math.isfinite(val_loss):
            raise FloatingPointError("Nonfinite validation loss")
        save_net("nn.bin", net)
        if (epoch + 1) % args.save_every == 0:
            save_net(f"nn_epoch{epoch + 1}.bin", net)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch + 1
            save_net("nn_best.bin", net)
        checkpoint(epoch + 1, 0)
        mean_d, max_d = check_export(model, net, data, val_idx, decoder)
        el = time.time() - t_start
        done = epoch + 1 - start_epoch
        eta = el / done * (args.epochs - epoch - 1)
        print(f"== epoch {epoch + 1}/{args.epochs}  val loss {val_loss:.7f} (best {best_val:.7f} at epoch {best_epoch})  "
              f"({time.time() - t_epoch:.0f}s)  quant diff mean {mean_d:.2f} cp (max {max_d:.1f})  "
              f"ETA {eta / 60:.0f} min", flush=True)

    print(f"finished. Network: {os.path.join(args.out, 'nn.bin')} (best: nn_best.bin)")


if __name__ == "__main__":
    main()
