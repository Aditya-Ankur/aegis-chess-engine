"""Syzygy regression and balanced conversion book. Requires python-chess."""
import argparse
from collections import Counter
from pathlib import Path
import random
import subprocess
import tempfile

import chess
import chess.syzygy
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
# V3 fastchess game and Run4 Cute Chess game, both proven draws.
CASES = [
    "8/8/8/8/8/6kp/1b6/6K1 b - - 65 97",
    "3K2k1/6p1/8/7P/8/3B4/8/8 w - - 31 101",
    "3k4/8/4R3/5K2/6B1/6b1/8/8 w - - 79 120",
    "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",
    "8/k1P5/2K5/8/8/8/8/8 w - - 0 1",  # queen promotion stalemates
    "8/8/8/3pP3/8/2k5/8/4K3 w - d6 0 1",
    "7k/8/5KQ1/8/8/8/8/8 w - - 99 50",
    "7k/8/8/8/8/8/8/KR6 w - - 99 50",
    "7k/8/8/8/8/8/8/KR6 w - - 0 1",
    "7k/8/8/8/8/8/8/KR6 b - - 0 1",
]


def result(tb, b):
    if b.is_checkmate():
        return -1
    if b.halfmove_clock >= 100 or b.is_stalemate():
        return 0
    d = tb.probe_dtz(b)
    if not d or abs(d) + b.halfmove_clock > 100:
        return 0
    return 1 if d > 0 else -1


def sample(tb):
    # No engine scores or moves enter selection. For each material balance
    # include both wins and draws in which a legal move can spoil the result.
    rng = random.Random(4167)
    for material in ("KRPrk", "KPPpk", "KBPbk", "KNPnk", "KBPrk", "KRPbk",
                     "KRPnk", "KRBkr", "KQRkq", "KQPkq"):
        for outcome in (0, 1):
            remaining = 10
            for _ in range(20000):
                b = chess.Board(None)
                for piece, sq in zip(material, rng.sample(range(64), 5)):
                    b.set_piece_at(sq, chess.Piece.from_symbol(piece))
                b.turn = rng.choice([True, False])
                if not b.is_valid() or b.is_check() or b.is_game_over():
                    continue
                d = tb.probe_dtz(b)
                if (outcome and not 4 <= d <= 100) or (not outcome and d != 0):
                    continue
                for m in b.legal_moves:
                    b.push(m)
                    bad = -result(tb, b) < outcome
                    b.pop()
                    if bad:
                        yield (b if remaining % 2 else b.mirror()).fen()
                        remaining -= 1
                        break
                if not remaining:
                    break
            assert not remaining, (material, outcome, remaining)


def ask(p, commands, end="readyok"):
    p.stdin.write(commands + "\n")
    p.stdin.flush()
    lines = []
    for line in p.stdout:
        lines.append(line.strip())
        if line.startswith(end):
            return lines
    raise RuntimeError(lines[-5:])


def check(engine, tb, fens, baseline=False):
    stats = Counter()
    # Exercise the default path with a GUI working directory outside the project.
    with tempfile.TemporaryDirectory() as cwd, subprocess.Popen(
            [str(engine.resolve())], cwd=cwd, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True) as p:
        ask(p, "uci\nsetoption name Hash value 8\nisready")
        for fen in fens:
            b = chess.Board(fen)
            assert b.is_valid(), fen
            outcome = result(tb, b)
            lines = ask(p, f"position fen {fen}\ngo nodes 8192", "bestmove")
            m = b.parse_uci(lines[-1].split()[1])
            info = next(line for line in reversed(lines) if " score " in line)
            kind, val = info.split(" score ")[1].split()[:2]
            sign = (int(val) > 0) - (int(val) < 0)
            stats["positions"] += 1
            stats["wins" if outcome == 1 else "draws" if not outcome else "losses"] += 1
            if not outcome and (kind != "cp" or abs(int(val)) >= 100):
                stats["draws_off_by_100cp"] += 1
            b.push(m)
            after = -result(tb, b)
            if after < outcome:
                stats["dropped_wins" if outcome > 0 else "dropped_draws"] += 1
            if not baseline:
                assert "tbhits 1" in info and sign == outcome and after == outcome, (fen, lines, outcome, after)
        print(engine.name, dict(stats))
        if not baseline:
            # Six men requires ordinary search, with table hits after captures.
            for fen in ("7k/8/7p/8/7P/8/R7/K6r w - - 0 1",
                        "4k3/8/8/8/8/8/8/4K2R w K - 0 1"):
                lines = ask(p, f"position fen {fen}\ngo depth 2", "bestmove")
                final = next(s for s in lines if s.startswith("info depth 2 "))
                if fen.startswith("7k/"):
                    assert int(final.split(" tbhits ")[1].split()[0]) > 0, final
            ask(p, "setoption name SyzygyPath value <empty>\nisready")
            lines = ask(p, f"position fen {CASES[0]}\ngo depth 2", "bestmove")
            assert any(s.startswith("info depth 2 ") for s in lines), lines
            ask(p, f"setoption name SyzygyPath value {ROOT / 'syzygy'}\nisready")
            lines = ask(p, f"position fen {CASES[0]}\ngo infinite", "info depth")
            assert "score cp 0" in lines[-1] and "tbhits 1" in lines[-1], lines
            ask(p, "stop", "bestmove")
        p.stdin.write("quit\n")
        p.stdin.flush()


def audit(tb, pgn):
    # An in-flight game can finish after SPRT stops. Count complete pairs only.
    by_round = {}
    with pgn.open(encoding="utf-8") as games:
        while (g := chess.pgn.read_game(games)) is not None:
            assert not g.errors
            by_round.setdefault(g.headers["Round"], []).append(g)
    stats = Counter()
    for pair in by_round.values():
        if len(pair) != 2:
            continue
        a, b = (g.headers for g in pair)
        assert a["FEN"] == b["FEN"] and a["White"] == b["Black"] and a["Black"] == b["White"]
        stats["pairs"] += 1
        for g in pair:
            board = g.board()
            winning = result(tb, board)
            player = g.headers["White" if board.turn else "Black"]
            actual = {"1-0": 1, "1/2-1/2": 0, "0-1": -1}[g.headers["Result"]]
            actual *= 1 if board.turn else -1
            stats[player, winning, actual] += 1
            for m in g.mainline_moves():
                name = g.headers["White" if board.turn else "Black"]
                before = result(tb, board)
                board.push(m)
                stats[name, "moves"] += 1
                if -result(tb, board) < before:
                    stats[name, "mistakes"] += 1
    print("Paired outcomes (side to move, theoretical, actual)", stats)
    assert stats["pairs"] and not stats["New", "mistakes"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", type=Path)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--book", type=Path)
    ap.add_argument("--pgn", type=Path, help="audit fastchess New vs Old paired game results")
    args = ap.parse_args()
    with chess.syzygy.open_tablebase(str(ROOT / "syzygy")) as tb:
        if args.pgn:
            audit(tb, args.pgn)
        book = list(sample(tb))
        if args.book:
            args.book.write_text("\n".join(book) + "\n", encoding="ascii")
        check(args.engine, tb, CASES + book)
        if args.baseline:
            check(args.baseline, tb, CASES + book, True)

