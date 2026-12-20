#!/usr/bin/env python3
"""
datagen_monitor.py - Live read-only terminal dashboard for Aegis datagen.

Reads the atomic JSON status file written by `chess datagen --status ...`
(and optionally tails `--log ...`). Pressing Ctrl-C only closes the monitor;
it never stops the running datagen process.

Usage:
    python datagen_monitor.py
    python datagen_monitor.py --status gen2_status.json --log gen2_progress.log
    python datagen_monitor.py --once
"""
import argparse
import ctypes
import datetime as dt
import json
import os
import re
import sys
import time
from collections import deque

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

SPARK_UNICODE = "▁▂▃▄▅▆▇█"
SPARK_ASCII = "._-:=+*#"


def pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            if k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == STILL_ACTIVE
            return True
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def fmt_duration(seconds: float) -> str:
    if seconds is None or seconds < 0 or seconds != seconds or seconds > 1e8:
        return "--:--:--"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def fmt_bytes(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.3f} GB"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f} MB"
    if n >= 1_000:
        return f"{n / 1_000:.1f} KB"
    return f"{n} B"


def sparkline(values, width: int, ascii_only: bool) -> str:
    if not values:
        return ""
    chars = SPARK_ASCII if ascii_only else SPARK_UNICODE
    data = list(values)[-width:]
    lo = min(data)
    hi = max(data)
    if hi <= lo:
        return chars[len(chars) // 2] * len(data)
    span = hi - lo
    return "".join(chars[min(len(chars) - 1, int((v - lo) / span * (len(chars) - 1)))] for v in data)


def make_bar(pct: float, width: int, ascii_only: bool) -> Text:
    pct = max(0.0, min(100.0, pct))
    filled = int(round(pct / 100.0 * width))
    full_ch = "#" if ascii_only else "█"
    empty_ch = "-" if ascii_only else "░"
    t = Text()
    t.append(full_ch * filled, style="bold bright_green")
    t.append(empty_ch * (width - filled), style="grey37")
    return t


def make_wdl_bar(w_pct: float, d_pct: float, b_pct: float, width: int, ascii_only: bool) -> Text:
    ch = "#" if ascii_only else "█"
    w_n = int(round(w_pct / 100.0 * width))
    d_n = int(round(d_pct / 100.0 * width))
    b_n = max(0, width - w_n - d_n)
    t = Text()
    t.append(ch * w_n, style="bold white")
    t.append(ch * d_n, style="yellow")
    t.append(ch * b_n, style="bright_blue")
    return t


def read_status(path: str):
    for _ in range(3):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (PermissionError, json.JSONDecodeError, OSError):
            time.sleep(0.05)
    return None


def tail_lines(path: str, n: int):
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            chunk = min(size, 65536)
            f.seek(-chunk, os.SEEK_END)
            data = f.read().decode("utf-8", errors="replace")
        lines = [ln for ln in data.splitlines() if ln.strip()]
        return lines[-n:]
    except OSError:
        return []


_LOG_SPEED_RE = re.compile(r"\|\s*(\d+)\s+pos/s\s*\(")


def seed_samples_from_log(path: str, maxlen: int = 120):
    samples = deque(maxlen=maxlen)
    for ln in tail_lines(path, maxlen + 10):
        m = _LOG_SPEED_RE.search(ln)
        if m:
            v = float(m.group(1))
            if v > 0:
                samples.append((0.0, v))
    return samples


def build_view(status, samples, log_tail, ascii_only: bool, status_path: str):
    if status is None:
        return Panel(
            Text(f"Waiting for status file: {status_path}", style="yellow"),
            title="Aegis Datagen Monitor",
            border_style="yellow",
        )

    state = str(status.get("state", "unknown")).lower()
    pid = int(status.get("pid", 0) or 0)
    updated_epoch = float(status.get("updated_epoch", 0) or 0)
    age = max(0.0, time.time() - updated_epoch) if updated_epoch > 0 else 9999.0
    alive = pid_alive(pid) if pid else False

    if state == "running" and (not alive or age > 30.0):
        badge = Text(" STALE / DEAD ", style="bold white on red")
    elif state == "running":
        badge = Text(" RUNNING ", style="bold black on bright_green")
    elif state == "done":
        badge = Text(" DONE ", style="bold black on bright_cyan")
    elif state == "stopped":
        badge = Text(" STOPPED ", style="bold black on yellow")
    else:
        badge = Text(f" {state.upper()} ", style="bold white on red")

    pos = int(status.get("positions", 0))
    target = max(1, int(status.get("target", 1)))
    existing = int(status.get("existing_positions", 0))
    total_pos = int(status.get("total_positions", existing + pos))
    pct = 100.0 * pos / target
    remaining = max(0, target - pos)

    pps_recent = float(status.get("pos_per_s_recent", 0.0))
    pps_avg = float(status.get("pos_per_s_avg", 0.0))
    pps_ema = float(status.get("pos_per_s_ema", pps_avg))
    gps_avg = float(status.get("games_per_s_avg", 0.0))
    elapsed_s = float(status.get("elapsed_s", 0.0))
    eta_s = float(status.get("eta_s", -1.0))

    games = int(status.get("games", 0))
    discarded = int(status.get("discarded_games", 0))
    disc_pct = 100.0 * discarded / (games + discarded) if (games + discarded) > 0 else 0.0
    w = int(status.get("white_wins", 0))
    d = int(status.get("draws", 0))
    b = int(status.get("black_wins", 0))
    w_pct = 100.0 * w / games if games else 0.0
    d_pct = 100.0 * d / games if games else 0.0
    b_pct = 100.0 * b / games if games else 0.0
    ppg = float(status.get("pos_per_game", 0.0))

    file_bytes = int(status.get("file_bytes", 0))
    est_total_bytes = (existing + target) * 32

    eta_str = fmt_duration(eta_s) if eta_s >= 0 and state == "running" else ("00:00:00" if state == "done" else "--:--:--")
    if eta_s >= 0 and state == "running":
        finish_dt = dt.datetime.now() + dt.timedelta(seconds=eta_s)
        finish_str = finish_dt.strftime("%m-%d %H:%M")
    else:
        finish_str = status.get("updated_at", "-")

    # Header summary line
    hdr = Table.grid(expand=True)
    hdr.add_column(justify="left")
    hdr.add_column(justify="right")
    left_hdr = Text()
    left_hdr.append_text(badge)
    left_hdr.append(f"  PID {pid} ({'alive' if alive else 'exited'})  |  ", style="bold")
    left_hdr.append(f"{os.path.basename(str(status.get('out', '?')))}  |  eval: {status.get('eval_file') or 'classical'}", style="cyan")
    right_hdr = Text(
        f"thr {status.get('threads')}  nodes {status.get('nodes_per_move')}  "
        f"hash {status.get('hash_mb')}MB  seed {status.get('seed')}",
        style="dim",
    )
    hdr.add_row(left_hdr, right_hdr)

    # Progress section
    prog = Table.grid(expand=True, padding=(0, 1))
    prog.add_column(justify="left")
    prog.add_row(
        Text.assemble(
            (f"{pos:,}", "bold bright_green"),
            (f" / {target:,} pos  ", "bold"),
            (f"({pct:6.3f}%)", "bold bright_cyan"),
            (f"  rem: {remaining:,}", "dim"),
            (f"  disk: {fmt_bytes(file_bytes)} / {fmt_bytes(est_total_bytes)}", "magenta"),
        )
    )
    prog.add_row(make_bar(pct, 72, ascii_only))
    if existing > 0:
        prog.add_row(Text(f"Existing before run: {existing:,}  |  Total in file: {total_pos:,}", style="dim"))

    # Stats columns
    stats = Table.grid(expand=True, padding=(0, 1))
    stats.add_column(ratio=1)
    stats.add_column(ratio=1)

    spd_tbl = Table.grid(padding=(0, 1))
    spd_tbl.add_column(style="dim", width=12)
    spd_tbl.add_column(style="bold")
    spd_tbl.add_row("Recent", f"{pps_recent:,.0f} pos/s")
    spd_tbl.add_row("EMA", f"{pps_ema:,.0f} pos/s")
    spd_tbl.add_row("Average", f"{pps_avg:,.0f} pos/s ({gps_avg:.1f} g/s)")
    spd_tbl.add_row("Elapsed", fmt_duration(elapsed_s))
    spd_tbl.add_row("ETA", f"{eta_str} (~{finish_str})")
    if samples:
        vals = [v for _, v in samples]
        spd_tbl.add_row(
            "History",
            Text.assemble(
                (sparkline(vals, 18, ascii_only), "bright_green"),
                (f" {min(vals):,.0f}-{max(vals):,.0f}", "dim"),
            ),
        )

    game_tbl = Table.grid(padding=(0, 1))
    game_tbl.add_column(style="dim", width=12)
    game_tbl.add_column(style="bold")
    game_tbl.add_row("Games", f"{games:,} ({ppg:.1f} p/g)")
    game_tbl.add_row("Discarded", f"{discarded:,} ({disc_pct:.1f}%)")
    game_tbl.add_row("White", f"{w:,} ({w_pct:.1f}%)")
    game_tbl.add_row("Draw", f"{d:,} ({d_pct:.1f}%)")
    game_tbl.add_row("Black", f"{b:,} ({b_pct:.1f}%)")
    game_tbl.add_row("W / D / B", make_wdl_bar(w_pct, d_pct, b_pct, 22, ascii_only))

    stats.add_row(Panel(spd_tbl, title="Throughput & ETA", border_style="green"), Panel(game_tbl, title="Games & Outcomes", border_style="blue"))

    body = [hdr, Text(""), prog, Text(""), stats]

    if log_tail:
        log_text = Text("\n".join(log_tail), style="dim")
        body.append(Panel(log_text, title="Recent Log", border_style="grey50"))

    footer = Text(
        f"Updated: {status.get('updated_at', '-')} ({age:.1f}s ago)  |  "
        f"Started: {status.get('started_at', '-')}  |  "
        f"Ctrl-C closes monitor only (datagen keeps running)",
        style="dim",
    )
    body.append(footer)

    return Panel(Group(*body), title="Aegis Self-Play Datagen Monitor", border_style="bright_cyan")


def main():
    ap = argparse.ArgumentParser(description="Live read-only monitor for Aegis datagen.")
    ap.add_argument("--status", default="gen2_status.json", help="Path to status JSON file")
    ap.add_argument("--log", default="gen2_progress.log", help="Path to progress log file")
    ap.add_argument("--refresh", type=float, default=1.0, help="Refresh interval in seconds")
    ap.add_argument("--tail", type=int, default=6, help="Number of log lines to show")
    ap.add_argument("--once", action="store_true", help="Print one snapshot and exit")
    ap.add_argument("--ascii", action="store_true", help="Use ASCII bars instead of Unicode")
    args = ap.parse_args()

    enc = (sys.stdout.encoding or "").lower()
    ascii_only = args.ascii or ("utf" not in enc)
    console = Console(force_terminal=None if not args.once else False, legacy_windows=False)

    samples = seed_samples_from_log(args.log, maxlen=120)
    last_epoch = -1.0

    def step():
        nonlocal last_epoch
        st = read_status(args.status)
        if st:
            ep = float(st.get("updated_epoch", 0) or 0)
            if ep > last_epoch:
                last_epoch = ep
                pps = float(st.get("pos_per_s_recent", 0.0))
                if pps > 0:
                    samples.append((ep, pps))
        lt = tail_lines(args.log, args.tail)
        return st, build_view(st, samples, lt, ascii_only, args.status)

    if args.once:
        _, view = step()
        console.print(view)
        return

    try:
        with Live(step()[1], console=console, refresh_per_second=2, screen=False) as live:
            while True:
                time.sleep(max(0.25, args.refresh))
                st, view = step()
                live.update(view)
                if st and str(st.get("state", "")).lower() in ("done", "stopped", "error"):
                    break
    except KeyboardInterrupt:
        console.print("\n[dim]Monitor closed. Datagen continues running in the background.[/dim]")


if __name__ == "__main__":
    main()
