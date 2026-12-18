"""Shared helpers for sprt.py and spsa.py: play games between two UCI engine configurations."""
import random
import chess
import chess.engine


def load_book(path):
    """One FEN (or EPD) per line; returns a list of FEN strings (or None)."""
    if not path:
        return None
    fens = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                fens.append(" ".join(line.split()[:4]) + " 0 1")
    return fens


def make_opening(rng, book, random_plies):
    if book:
        return chess.Board(rng.choice(book))
    b = chess.Board()
    for _ in range(random_plies):
        moves = list(b.legal_moves)
        if not moves:
            break
        b.push(rng.choice(moves))
    return b


def parse_options(items, extra=None):
    """['EvalFile=nn.bin', 'Hash=64'] -> {'EvalFile': 'nn.bin', 'Hash': 64}"""
    d = dict(extra or {})
    for item in items or []:
        k, v = item.split("=", 1)
        d[k] = int(v) if v.lstrip("-").isdigit() else v
    return d


def play_game(cmd_a, opts_a, cmd_b, opts_b, start, a_white, limit, max_plies=300):
    """Plays one game and returns A's score (1 / 0.5 / 0).
    Adjudication: if the side to move sees a score of +10 pawns for 4 moves in a row it is called a win."""
    a = chess.engine.SimpleEngine.popen_uci(cmd_a)
    b = chess.engine.SimpleEngine.popen_uci(cmd_b)
    try:
        a.configure(opts_a)
        b.configure(opts_b)
        board = start.copy()
        streak = {chess.WHITE: 0, chess.BLACK: 0}
        winner = None
        while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
            eng = a if (board.turn == chess.WHITE) == a_white else b
            r = eng.play(board, limit, info=chess.engine.INFO_SCORE)
            side = board.turn
            sc = r.info.get("score")
            if sc is not None and sc.relative.score(mate_score=100000) >= 1000:
                streak[side] += 1
            else:
                streak[side] = 0
            board.push(r.move)
            if streak[side] >= 4:
                winner = side
                break
        if winner is not None:
            res = "1-0" if winner == chess.WHITE else "0-1"
        elif board.is_game_over(claim_draw=True):
            res = board.result(claim_draw=True)
        else:
            res = "1/2-1/2"
    finally:
        a.quit()
        b.quit()
    s = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[res]
    return s if a_white else 1.0 - s


def play_pair(cmd_a, opts_a, cmd_b, opts_b, start, limit):
    """Same opening twice with colours swapped. Returns (score of A in game 1, score of A in game 2)."""
    return (play_game(cmd_a, opts_a, cmd_b, opts_b, start, True, limit),
            play_game(cmd_a, opts_a, cmd_b, opts_b, start, False, limit))


def make_limit(args):
    if getattr(args, "nodes", 0):
        return chess.engine.Limit(nodes=args.nodes)
    return chess.engine.Limit(time=args.seconds)
