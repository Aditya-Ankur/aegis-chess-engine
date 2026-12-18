#!/usr/bin/env python3
"""
train.py - trains the Aegis NNUE from the files written by `./chess datagen`.

    python3 train.py --data /content/drive/MyDrive/datagen.bin --out /content/drive/MyDrive/nnue_run1

What it does
  1. loads the 32-byte records straight into GPU memory (30M positions = ~1 GB)
  2. every step: picks a random batch, decodes it ON THE GPU into the network inputs, and trains
  3. after every epoch writes  <out>/nn.bin  (the file the engine loads) and <out>/checkpoint.pt

The network (must match nnue.h / nnue.cpp):
    768 inputs per perspective -> HIDDEN (shared weights for both perspectives)
    concat(side to move, other side) -> SCReLU = clamp(x,0,1)^2 -> 1 output (one of 8 sets, chosen by piece count)
    output 1.0  ==  400 centipawns

The training target mixes the search score and the game result:
    target = lam * sigmoid(score / 400) + (1 - lam) * result          (all from the side to move's view)
"""
import argparse
import glob
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnue_format import (INPUTS, OUTPUT_BUCKETS, QA, QB, SCALE, RECORD_BYTES, CLIP, FT_CLIP,
                         quantize, write_net, decode_record, evaluate_quantized)

K = float(SCALE)   # sigmoid(cp / 400): the same scale the engine uses for its output


# ------------------------------------------------------------------------------------------ data
def load_data(paths, device, max_positions):
    sizes = [os.path.getsize(p) // RECORD_BYTES for p in paths]
    total = sum(sizes)
    if max_positions:
        total = min(total, max_positions)
    data = torch.empty((total, RECORD_BYTES), dtype=torch.uint8, device=device)
    pos = 0
    chunk = 1 << 20
    for p, n in zip(paths, sizes):
        mm = np.memmap(p, dtype=np.uint8, mode="r", shape=(n, RECORD_BYTES))
        for start in range(0, n, chunk):
            if pos >= total:
                break
            part = np.array(mm[start:start + chunk][: total - pos])          # a writable copy
            data[pos:pos + len(part)] = torch.from_numpy(part).to(device)
            pos += len(part)
        print(f"  loaded {p}: {n:,} positions", flush=True)
    return data


class Decoder:
    """Turns a batch of raw records into (inputs for both perspectives, bucket, target)."""

    def __init__(self, device, lam):
        self.dev = device
        self.lam = lam
        self.sq = torch.arange(64, device=device)

    def __call__(self, rows):
        B = rows.shape[0]
        sq = self.sq
        occ = rows[:, :8].contiguous().view(torch.int64).squeeze(1)              # bitboard of occupied squares
        pcs = rows[:, 8:24]
        score = rows[:, 24:26].contiguous().view(torch.int16).squeeze(1).float() # white's point of view
        result = rows[:, 26].float() / 2.0                                       # 0 / 0.5 / 1, white's point of view
        stm = rows[:, 27].long()                                                 # 0 white, 1 black

        bits = ((occ.unsqueeze(1) >> sq) & 1).bool()                             # [B,64] is the square occupied?
        order = (torch.cumsum(bits.long(), dim=1) - 1).clamp_(min=0)             # index of that piece in the list
        nib = torch.stack([pcs & 15, pcs >> 4], dim=2).reshape(B, 32).long()     # 4-bit codes, low nibble first
        code = nib.gather(1, order)                                              # piece code on every square
        colour = code >> 3
        ptype = code & 7

        pad = INPUTS
        idx_w = (colour != 0).long() * 384 + ptype * 64 + sq                     # as seen by White
        idx_b = (colour != 1).long() * 384 + ptype * 64 + (sq ^ 56)              # as seen by Black (board flipped)
        idx_w = torch.where(bits, idx_w, torch.full_like(idx_w, pad))
        idx_b = torch.where(bits, idx_b, torch.full_like(idx_b, pad))
        xw = torch.zeros(B, INPUTS + 1, device=self.dev).scatter_(1, idx_w, 1.0)[:, :INPUTS]
        xb = torch.zeros(B, INPUTS + 1, device=self.dev).scatter_(1, idx_b, 1.0)[:, :INPUTS]
        black = (stm == 1).unsqueeze(1)
        x_us = torch.where(black, xb, xw)                                        # side to move first
        x_them = torch.where(black, xw, xb)

        bucket = ((bits.sum(1) - 2) // 4).clamp_(0, OUTPUT_BUCKETS - 1)
        score_stm = torch.where(stm == 1, -score, score)
        result_stm = torch.where(stm == 1, 1.0 - result, result)
        target = self.lam * torch.sigmoid(score_stm / K) + (1.0 - self.lam) * result_stm
        return x_us, x_them, bucket, target


# ------------------------------------------------------------------------------------------ model
class Net(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.ft = nn.Linear(INPUTS, hidden)
        self.out = nn.Linear(2 * hidden, OUTPUT_BUCKETS)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_us, x_them, bucket):
        a = torch.cat([self.ft(x_us), self.ft(x_them)], dim=1).clamp(0.0, 1.0)
        a = a * a                                                                # SCReLU
        o = self.out(a)                                                          # one value per output bucket
        return o.gather(1, bucket.unsqueeze(1)).squeeze(1)

    @torch.no_grad()
    def clip_weights(self):
        # Keep the weights inside the range the integer engine can represent (see nnue_format.py).
        self.ft.weight.clamp_(-FT_CLIP, FT_CLIP)
        self.ft.bias.clamp_(-FT_CLIP, FT_CLIP)
        self.out.weight.clamp_(-CLIP, CLIP)


def export(model, path):
    ft_w = model.ft.weight.detach().float().cpu().numpy().T.copy()               # (768, H)
    ft_b = model.ft.bias.detach().float().cpu().numpy().copy()
    out_w = model.out.weight.detach().float().cpu().numpy().copy()               # (8, 2H)
    out_b = model.out.bias.detach().float().cpu().numpy().copy()
    net = quantize(ft_w, ft_b, out_w, out_b)
    write_net(path, net)
    return net


@torch.no_grad()
def check_export(model, net, data, decoder, device, n=64):
    """Compare the float model with the integer network on real positions (they should agree to a few cp)."""
    rows = data[-n:]
    x_us, x_them, bucket, _ = decoder(rows)
    model.eval()
    cp_float = model(x_us, x_them, bucket).float().cpu().numpy() * SCALE
    model.train()
    diffs = []
    for i in range(rows.shape[0]):
        rec = decode_record(rows[i].cpu().numpy().tobytes())
        cp_int = evaluate_quantized(net, rec["pieces"], rec["stm"])
        diffs.append(abs(cp_int - cp_float[i]))
    return float(np.mean(diffs)), float(np.max(diffs))


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="datagen.bin file(s) or globs")
    ap.add_argument("--out", default="nnue_out", help="output folder (nn.bin + checkpoint.pt are written here)")
    ap.add_argument("--hidden", type=int, default=512, help="must equal HIDDEN the engine was built with")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-final-ratio", type=float, default=0.02, help="final lr = lr * this (cosine decay)")
    ap.add_argument("--lam", type=float, default=0.75, help="weight of the search score vs the game result (1 = score only)")
    ap.add_argument("--val-size", type=int, default=200_000, help="positions held out to measure the loss")
    ap.add_argument("--max-positions", type=int, default=0, help="use only the first N positions (0 = all)")
    ap.add_argument("--no-amp", action="store_true", help="disable fp16 mixed precision")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/checkpoint.pt")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"device: {device}  amp: {use_amp}  hidden: {args.hidden}")
    os.makedirs(args.out, exist_ok=True)

    paths = []
    for pattern in args.data:
        paths += sorted(glob.glob(pattern)) or [pattern]
    print("loading data ...", flush=True)
    data = load_data(paths, device, args.max_positions or None)
    n_total = data.shape[0]
    n_val = min(args.val_size, n_total // 20)
    n_train = n_total - n_val
    print(f"{n_total:,} positions: {n_train:,} for training, {n_val:,} for validation", flush=True)
    train, val = data[:n_train], data[n_train:]

    decoder = Decoder(device, args.lam)
    model = Net(args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)          # newer PyTorch
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)             # older PyTorch

    steps_per_epoch = max(1, n_train // args.batch)
    total_steps = steps_per_epoch * args.epochs
    start_epoch = 0
    ckpt_path = os.path.join(args.out, "checkpoint.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch = ck["epoch"]
        print(f"resumed from epoch {start_epoch}")

    def lr_at(step):
        t = min(1.0, step / total_steps)
        return args.lr * (args.lr_final_ratio + (1 - args.lr_final_ratio) * 0.5 * (1 + math.cos(math.pi * t)))

    def validate():
        model.eval()
        total, cnt = 0.0, 0
        with torch.no_grad():
            for i in range(0, n_val, 65536):
                x_us, x_them, bucket, target = decoder(val[i:i + 65536])
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    out = model(x_us, x_them, bucket)
                total += ((torch.sigmoid(out.float()) - target) ** 2).sum().item()
                cnt += target.numel()
        model.train()
        return total / max(cnt, 1)

    print(f"{steps_per_epoch:,} steps per epoch, {total_steps:,} in total", flush=True)
    t_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        perm = torch.randperm(n_train, device=device)
        running, t_epoch = 0.0, time.time()
        for s in range(steps_per_epoch):
            step = epoch * steps_per_epoch + s
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            rows = train[perm[s * args.batch:(s + 1) * args.batch]]
            x_us, x_them, bucket, target = decoder(rows)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x_us, x_them, bucket)
            loss = ((torch.sigmoid(out.float()) - target) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            model.clip_weights()
            running += loss.item() if (s % 50 == 0) else 0.0
            if s % 200 == 0:
                print(f"  epoch {epoch + 1} step {s}/{steps_per_epoch} loss {loss.item():.6f} lr {lr_at(step):.2e}", flush=True)

        val_loss = validate()
        net = export(model, os.path.join(args.out, "nn.bin"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1}, ckpt_path)
        mean_d, max_d = check_export(model, net, data, decoder, device)
        el = time.time() - t_start
        done = epoch + 1 - start_epoch
        eta = el / done * (args.epochs - epoch - 1)
        print(f"== epoch {epoch + 1}/{args.epochs}  val loss {val_loss:.6f}  "
              f"({time.time() - t_epoch:.0f}s)  quantisation error mean {mean_d:.2f} cp (max {max_d:.1f})  "
              f"ETA {eta / 60:.0f} min", flush=True)
        if (epoch + 1) % 10 == 0:
            export(model, os.path.join(args.out, f"nn_epoch{epoch + 1}.bin"))
    print(f"finished. Network: {os.path.join(args.out, 'nn.bin')}")


if __name__ == "__main__":
    main()
