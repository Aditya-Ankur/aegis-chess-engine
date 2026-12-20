"""Shared helpers for running chess engine matches, SPRT, duels, and SPSA via fastchess."""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import chess  # Optional: only needed to synthesize a temp EPD when --book is omitted.
except ImportError:  # pragma: no cover
    chess = None

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

NOISY_PREFIXES = (
    "Warning; Bestmove does not match beginning of last PV",
    "Info;",
    "Position;",
    "Moves;",
)

_RE_RESULTS = re.compile(r"^Results of .+?:$")
_RE_ELO = re.compile(
    r"^Elo:\s*([+-]?(?:\d+(?:\.\d+)?|inf|nan))\s*\+/-\s*([+-]?(?:\d+(?:\.\d+)?|inf|nan))"
    r"(?:,\s*nElo:\s*([+-]?(?:\d+(?:\.\d+)?|inf|nan))\s*\+/-\s*([+-]?(?:\d+(?:\.\d+)?|inf|nan)))?",
    re.IGNORECASE,
)
_RE_LOS = re.compile(
    r"^LOS:\s*([+-]?(?:\d+(?:\.\d+)?|inf|nan))\s*%.*?"
    r"DrawRatio:\s*([+-]?(?:\d+(?:\.\d+)?|inf|nan))\s*%",
    re.IGNORECASE,
)
_RE_GAMES = re.compile(
    r"^Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+),\s*"
    r"Points:\s*([+-]?\d+(?:\.\d+)?)\s*\(\s*([+-]?(?:\d+(?:\.\d+)?|inf|nan))\s*%\s*\)",
    re.IGNORECASE,
)
_RE_PENTA = re.compile(r"^Ptnml\(0-2\):\s*\[\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\s*\]")
_RE_LLR = re.compile(
    r"^LLR:\s*([+-]?(?:\d+(?:\.\d+)?|inf|nan))\s*\([^)]*\)\s*"
    r"\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)",
    re.IGNORECASE,
)


def _to_float(s: str) -> float:
    return float(s.replace("-nan", "nan").replace("+nan", "nan"))


def fmt_num(x: float) -> str:
    """Format a float cleanly for fastchess without scientific notation."""
    return f"{x:.6f}".rstrip("0").rstrip(".") or "0"


def find_fastchess(override: Optional[str] = None) -> str:
    """Locate fastchess binary (explicit path, FASTCHESS env, tests/bin, PATH, or %TEMP%)."""
    candidates: List[str] = []
    if override:
        candidates.append(override)
    env_fc = os.environ.get("FASTCHESS")
    if env_fc:
        candidates.append(env_fc)
    candidates.append(os.path.join(TESTS_DIR, "bin", "fastchess.exe" if os.name == "nt" else "fastchess"))
    which_fc = shutil.which("fastchess") or shutil.which("fastchess.exe")
    if which_fc:
        candidates.append(which_fc)
    tmp = os.environ.get("TEMP") or tempfile.gettempdir()
    candidates.append(os.path.join(tmp, "fastchess_bin", "fastchess-windows-x86-64", "fastchess.exe"))
    candidates.append(os.path.join(tmp, "fastchess_bin", "fastchess"))

    for c in candidates:
        if c and os.path.isfile(c):
            return os.path.abspath(c)

    raise FileNotFoundError(
        "fastchess executable not found. Install it with 'winget install Disservin.FastChess', "
        "put fastchess in PATH or tests/bin/fastchess.exe, or set FASTCHESS=/path/to/fastchess."
    )


def resolve_engine_cmd(cmd: str) -> str:
    """Resolve an engine command to an absolute path when it points to a local file."""
    if os.path.isfile(cmd):
        return os.path.abspath(cmd)
    found = shutil.which(cmd)
    if found:
        return os.path.abspath(found)
    return cmd


def load_book(path: Optional[str]) -> Optional[List[str]]:
    """One FEN (or EPD) per line; returns a list of FEN strings (or None)."""
    if not path:
        return None
    fens: List[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                fens.append(" ".join(line.split()[:4]) + " 0 1")
    return fens


def make_opening(rng: random.Random, book: Optional[Sequence[str]], random_plies: int):
    if chess is None:
        raise RuntimeError("python-chess is required to generate random openings when --book is omitted.")
    if book:
        return chess.Board(rng.choice(book))
    b = chess.Board()
    for _ in range(random_plies):
        moves = list(b.legal_moves)
        if not moves:
            break
        b.push(rng.choice(moves))
    return b


def parse_options(items: Optional[Sequence[str]], extra: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """['EvalFile=nn.bin', 'Hash=64'] -> {'EvalFile': 'nn.bin', 'Hash': 64}"""
    d: Dict[str, object] = dict(extra or {})
    for item in items or []:
        k, v = item.split("=", 1)
        d[k] = int(v) if v.lstrip("-").isdigit() else v
    return d


def parse_tc(tc_str: str) -> Tuple[float, float]:
    """'10+0.1' -> (10.0, 0.1) in seconds; '10' -> (10.0, 0.0)."""
    if "+" in tc_str:
        base, inc = tc_str.split("+", 1)
        return float(base), float(inc)
    return float(tc_str), 0.0


def format_limit_args(
    tc: Optional[str] = None,
    seconds: Optional[float] = None,
    nodes: int = 0,
    depth: int = 0,
) -> List[str]:
    """Build fastchess search-limit tokens ('tc=...', 'st=...', 'nodes=...', 'depth=...')."""
    if tc:
        return [f"tc={tc}"]
    if nodes and nodes > 0:
        return [f"nodes={int(nodes)}"]
    if depth and depth > 0:
        return [f"depth={int(depth)}"]
    if seconds is not None and seconds > 0:
        return [f"st={fmt_num(float(seconds))}"]
    return ["st=0.1"]


def build_engine_args(
    cmd: str,
    name: str,
    options: Optional[Dict[str, object]] = None,
    limit_tokens: Optional[Sequence[str]] = None,
    work_dir: Optional[str] = None,
) -> List[str]:
    """Build a single '-engine ...' argument group for fastchess."""
    resolved = resolve_engine_cmd(cmd)
    cwd = os.path.abspath(work_dir or os.getcwd())
    args = ["-engine", f"cmd={resolved}", f"name={name}", f"dir={cwd}", "proto=uci"]
    for tok in limit_tokens or []:
        args.append(tok)
    for k, v in (options or {}).items():
        if isinstance(v, bool):
            val = "true" if v else "false"
        else:
            val = str(v)
        args.append(f"option.{k}={val}")
    return args


def detect_book_format(path: str, explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit.lower()
    ext = os.path.splitext(path)[1].lower()
    return "pgn" if ext == ".pgn" else "epd"


def prepare_openings(
    book_path: Optional[str],
    random_plies: int = 4,
    seed: int = 1,
    n_random_positions: int = 2000,
    explicit_format: Optional[str] = None,
    plies: Optional[int] = None,
    order: str = "random",
    start: int = 1,
) -> Tuple[List[str], Optional[str]]:
    """Return (fastchess -openings args, temp_file_to_delete_or_None)."""
    if book_path:
        abs_book = os.path.abspath(book_path)
        if not os.path.isfile(abs_book):
            raise FileNotFoundError(f"Opening book not found: {book_path}")
        fmt = detect_book_format(abs_book, explicit_format)
        args = ["-openings", f"file={abs_book}", f"format={fmt}", f"order={order}"]
        if plies is not None:
            args.append(f"plies={int(plies)}")
        if start > 1:
            args.append(f"start={int(start)}")
        return args, None

    if chess is None:
        print(
            "Warning: no --book specified and python-chess is unavailable; using the starting position.",
            flush=True,
        )
        return [], None

    rng = random.Random(seed)
    fd, tmp_path = tempfile.mkstemp(prefix="aegis_openings_", suffix=".epd")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for _ in range(n_random_positions):
            b = chess.Board()
            for _ in range(random_plies):
                moves = list(b.legal_moves)
                if not moves:
                    break
                b.push(rng.choice(moves))
            f.write(b.fen() + "\n")
    return ["-openings", f"file={tmp_path}", "format=epd", f"order={order}"], tmp_path


def parse_adjudication(
    max_plies: int = 300,
    draw_spec: Optional[str] = "40,8,15",
    resign_spec: Optional[str] = "4,1000",
) -> List[str]:
    """Translate compact draw/resign/max_plies specs into fastchess adjudication flags.

    draw_spec:   'movenumber,movecount,score' (e.g. '40,8,15'), or None/empty to disable.
    resign_spec: 'movecount,score' or 'movecount,score,twosided' (e.g. '4,1000'), or None/empty.
    """
    args: List[str] = []
    if max_plies and max_plies > 0:
        args.extend(["-maxmoves", str(max(1, max_plies // 2))])
    if draw_spec:
        parts = [p.strip() for p in draw_spec.split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError(f"Invalid --draw '{draw_spec}'; expected movenumber,movecount,score")
        args.extend(["-draw", f"movenumber={parts[0]}", f"movecount={parts[1]}", f"score={parts[2]}"])
    if resign_spec:
        parts = [p.strip() for p in resign_spec.split(",") if p.strip()]
        if len(parts) not in (2, 3):
            raise ValueError(f"Invalid --resign '{resign_spec}'; expected movecount,score[,true|false]")
        args.extend(["-resign", f"movecount={parts[0]}", f"score={parts[1]}"])
        if len(parts) == 3:
            args.append(f"twosided={parts[2].lower()}")
    return args


@dataclass
class MatchSummary:
    games: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    points: float = 0.0
    score_pct: float = 50.0
    elo: float = 0.0
    elo_err: float = 0.0
    nelo: float = 0.0
    nelo_err: float = 0.0
    los: float = 0.0
    draw_ratio: float = 0.0
    penta: List[int] = field(default_factory=lambda: [0, 0, 0, 0, 0])
    llr: Optional[float] = None
    llr_lo: Optional[float] = None
    llr_hi: Optional[float] = None
    verdict: Optional[str] = None  # "H1", "H0", or None
    total_time: Optional[str] = None


def _update_summary(summary: MatchSummary, line: str) -> None:
    if _RE_RESULTS.match(line):
        return
    m = _RE_ELO.match(line)
    if m:
        summary.elo = _to_float(m.group(1))
        summary.elo_err = _to_float(m.group(2))
        if m.group(3) is not None:
            summary.nelo = _to_float(m.group(3))
            summary.nelo_err = _to_float(m.group(4))
        return
    m = _RE_LOS.match(line)
    if m:
        summary.los = _to_float(m.group(1))
        summary.draw_ratio = _to_float(m.group(2))
        return
    m = _RE_GAMES.match(line)
    if m:
        summary.games = int(m.group(1))
        summary.wins = int(m.group(2))
        summary.losses = int(m.group(3))
        summary.draws = int(m.group(4))
        summary.points = float(m.group(5))
        summary.score_pct = _to_float(m.group(6))
        return
    m = _RE_PENTA.match(line)
    if m:
        summary.penta = [int(m.group(i)) for i in range(1, 6)]
        return
    m = _RE_LLR.match(line)
    if m:
        summary.llr = _to_float(m.group(1))
        summary.llr_lo = _to_float(m.group(2))
        summary.llr_hi = _to_float(m.group(3))
        return
    if "H1 was accepted" in line:
        summary.verdict = "H1"
    elif "H0 was accepted" in line:
        summary.verdict = "H0"
    elif line.startswith("Total Time:"):
        summary.total_time = line.split(":", 1)[1].strip()


def run_fastchess(
    cmd: Sequence[str],
    verbose: bool = False,
    echo: bool = True,
    capture_events: bool = False,
) -> Tuple[int, MatchSummary, List[dict]]:
    """Run fastchess, stream clean progress lines, and parse summary statistics + optional NDJSON events."""
    summary = MatchSummary()
    events: List[dict] = []
    skip_noisy_block = False

    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            if capture_events and line.startswith('{"event":'):
                try:
                    ev = json.loads(line)
                    events.append(ev)
                except json.JSONDecodeError:
                    pass
                continue

            if not verbose:
                if line.startswith(NOISY_PREFIXES):
                    skip_noisy_block = True
                    continue
                if skip_noisy_block:
                    if line.startswith(("Info;", "Position;", "Moves;", "Warning;")):
                        continue
                    skip_noisy_block = False
                if line.startswith(("Started game ", "Finished game ", "Indexing opening suite")):
                    continue

            _update_summary(summary, line)
            if echo and (verbose or line.strip()):
                print(line, flush=True)
        rc = proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise

    if summary.verdict is None and summary.llr is not None:
        if summary.llr_hi is not None and summary.llr >= summary.llr_hi:
            summary.verdict = "H1"
        elif summary.llr_lo is not None and summary.llr <= summary.llr_lo:
            summary.verdict = "H0"
    return rc, summary, events


def play_pair_fastchess(
    cmd_a: str,
    opts_a: Dict[str, object],
    cmd_b: str,
    opts_b: Dict[str, object],
    limit_tokens: Sequence[str],
    openings_args: Sequence[str],
    seed: int = 1,
    adj_args: Sequence[str] = (),
    fastchess_bin: Optional[str] = None,
    work_dir: Optional[str] = None,
) -> Tuple[float, float]:
    """Play one color-swapped pair via fastchess NDJSON events; returns (score_game1, score_game2) for A."""
    fc = find_fastchess(fastchess_bin)
    cmd = [fc]
    cmd.extend(build_engine_args(cmd_a, "A", opts_a, work_dir=work_dir))
    cmd.extend(build_engine_args(cmd_b, "B", opts_b, work_dir=work_dir))
    cmd.extend(["-each", *limit_tokens])
    cmd.extend(openings_args)
    cmd.extend([
        "-rounds", "1", "-repeat",
        "-concurrency", "1",
        "-srand", str(int(seed)),
        "-ratinginterval", "0",
        "-autosaveinterval", "0",
        "-events", "file=-",
    ])
    cmd.extend(adj_args)

    rc, _, events = run_fastchess(cmd, verbose=False, echo=False, capture_events=True)
    if rc != 0:
        raise RuntimeError(f"fastchess exited with code {rc}")

    starts: Dict[int, str] = {}
    scores: List[Tuple[int, float]] = []
    for ev in events:
        kind = ev.get("event")
        gid = ev.get("game")
        if kind == "game_started" and isinstance(gid, int):
            starts[gid] = str(ev.get("white", ""))
        elif kind == "game_finished" and isinstance(gid, int):
            res = ev.get("result")
            w_score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(res)
            if w_score is None:
                continue
            a_white = starts.get(gid) == "A"
            scores.append((gid, w_score if a_white else 1.0 - w_score))

    if len(scores) != 2:
        raise RuntimeError(f"Expected 2 finished games from fastchess pair, got {len(scores)}")
    scores.sort(key=lambda t: t[0])
    return scores[0][1], scores[1][1]
