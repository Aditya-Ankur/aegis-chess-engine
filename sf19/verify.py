"""Verify an Aegis SF19 build against Stockfish 19's eval command.
Usage: python sf19/verify.py Aegis-SF19-NNUE.exe path/to/stockfish.exe
"""
from pathlib import Path
import random
import re
import subprocess
import sys
import chess

def positions():
    rng = random.Random(9431)
    board = chess.Board()
    for _ in range(200):
        if board.is_game_over():
            board.reset()
        while board.is_check() or board.is_game_over():
            if board.is_game_over():
                board.reset()
            else:
                board.push(rng.choice(list(board.legal_moves)))
        yield board.fen()
        for _ in range(rng.randrange(1, 7)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))

def scores(path, fens, regex):
    commands = "".join(f"position fen {fen}\neval\n" for fen in fens) + "quit\n"
    out = subprocess.run([str(Path(path).resolve())], input=commands, text=True,
                         stdout=subprocess.PIPE, check=True, timeout=45).stdout
    values = list(map(int, re.findall(regex, out)))
    if len(values) != len(fens):
        raise RuntimeError(f"{path} returned {len(values)} raw scores for {len(fens)} positions")
    return values

if __name__ == "__main__":
    fens = list(positions())
    actual = scores(sys.argv[1], fens, r"Stockfish 19 NNUE raw: (-?\d+)")
    reference = scores(sys.argv[2], fens, r"NNUE evaluation\s+([+-]?\d+) \(side to move, internal units\)")
    for fen, a, b in zip(fens, actual, reference):
        if a != b:
            raise SystemExit(f"{fen} Aegis raw {a} Stockfish raw {b}")
    print(f"{len(fens)}/{len(fens)} raw scores identical to Stockfish 19")
