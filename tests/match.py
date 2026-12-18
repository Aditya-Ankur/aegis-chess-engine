# Strength check vs. Stockfish with UCI_LimitStrength.
# usage: SF=/path/to/stockfish OURS=./chess python3 tests/match.py <seconds_per_move> <opening_pairs> <sf_elo> [<sf_elo> ...]
# needs: pip install python-chess
import chess, chess.engine, random, math, sys, time
import os
SF = os.environ.get("SF", "stockfish")        # path to a Stockfish binary
OURS = os.environ.get("OURS", "./chess")       # path to our engine
MOVETIME = float(sys.argv[1]); PAIRS = int(sys.argv[2]); ELOS = [int(x) for x in sys.argv[3:]]
random.seed(2024)

def opening(rng):
    b = chess.Board()
    for _ in range(4):                                   # 4 random plies for variety
        b.push(rng.choice(list(b.legal_moves)))
    return b

def play(start, ours_white, sf_elo):
    ours = chess.engine.SimpleEngine.popen_uci(OURS)
    sf = chess.engine.SimpleEngine.popen_uci(SF)
    if sf_elo > 0:                                       # 0 = full-strength Stockfish (see SF_TIME_FACTOR)
        sf.configure({"UCI_LimitStrength": True, "UCI_Elo": sf_elo})
    ours.configure({"Hash": 64})
    if os.environ.get("EVALFILE"):                       # e.g. EVALFILE=nn.bin  (or "none" for the classical eval)
        ours.configure({"EvalFile": os.environ["EVALFILE"]})
    b = start.copy()
    lim = chess.engine.Limit(time=MOVETIME)
    lim_sf = chess.engine.Limit(time=MOVETIME * float(os.environ.get("SF_TIME_FACTOR", "1")))   # <1 = time odds for Stockfish
    try:
        while not b.is_game_over(claim_draw=True) and len(b.move_stack) < 300:
            eng = ours if (b.turn == chess.WHITE) == ours_white else sf
            r = eng.play(b, lim if eng is ours else lim_sf)
            b.push(r.move)
        res = b.result(claim_draw=True) if b.is_game_over(claim_draw=True) else "1/2-1/2"
    finally:
        ours.quit(); sf.quit()
    s = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[res]
    return s if ours_white else 1.0 - s

if any(e > 3190 for e in ELOS):
    sys.exit("Stockfish's UCI_Elo only goes up to 3190. For a stronger yardstick use 0 (= full-strength Stockfish) together with\n"
             "SF_TIME_FACTOR=0.1 (gives Stockfish only 10% of your time per move) - then compare the score from run to run.")
for elo in ELOS:
    rng = random.Random(elo)
    pts = 0.0; n = 0; w = d = l = 0
    for _ in range(PAIRS):
        start = opening(rng)
        for ours_white in (True, False):                 # same opening, colours swapped
            sc = play(start, ours_white, elo); pts += sc; n += 1
            w += sc == 1; d += sc == 0.5; l += sc == 0
    p = min(max(pts / n, 0.02), 0.98)
    diff = -400 * math.log10(1 / p - 1)
    print(f"vs SF {'full strength (time factor ' + os.environ.get('SF_TIME_FACTOR', '1') + ')' if elo == 0 else 'UCI_Elo=' + str(elo)}: +{w} ={d} -{l}  score {pts}/{n} ({100*pts/n:.0f}%)  => {'Elo difference vs this opponent ' + format(diff, '+.0f') if elo == 0 else 'engine ~ ' + format(elo + diff, '.0f') + ' (rough, SF-Elo scale)'}", flush=True)
