"""Two independent fixed-node comparisons. Run only on finished pilots."""
from pathlib import Path
import argparse
import subprocess
import sys
import chess.pgn
from evaluate import evaluate
from prepare import ROOT, WORK


def book():
    target = WORK / 'paired500.epd'
    positions = dict.fromkeys((ROOT/'tests/Aegis_Competitive_100.epd').read_text().splitlines())
    with (ROOT/'tests/8moves_v3.pgn').open(encoding='utf-8-sig') as f:
        while len(positions) < 500:
            game = chess.pgn.read_game(f)
            if game is None:
                raise RuntimeError('need more distinct starting positions')
            board = game.end().board()
            if not game.errors and board.ply() == 16 and not board.is_game_over():
                positions[board.epd()] = None
    target.write_text('\n'.join(positions)+'\n',encoding='ascii')
    return target


def compare(which, concurrency):
    engine = ROOT/'Aegis-V3-Spatial.exe'
    baseline = WORK/('fit' if which=='loss' else 'loss')/'nn_best.bin'
    candidate = WORK/which/'nn_best.bin'
    if not (candidate.parent/'nn.bin').exists():
        raise ValueError('incomplete training')
    evaluate(candidate, baseline, engine, WORK/'portable/label.exe')
    results = WORK/which/'gate'
    results.mkdir(exist_ok=False)
    cmd = [sys.executable,'-u','-B',ROOT/'tests/sprt.py',engine,engine,
           '--new-option',f'EvalFile={candidate}','--old-option',f'EvalFile={baseline}',
           '--nodes','8192','--concurrency',str(concurrency),'--threads','1','--hash','16',
           '--book',book(),'--order','sequential','--seed','2718','--no-draw','--no-resign',
           '--max-pairs','500','--elo0','0','--elo1','60','--model','logistic',
           '--interval','5','--pgnout',results/'games.pgn']
    with (results/'sprt.log').open('x',encoding='utf8') as log:
        result = subprocess.run(cmd, cwd=results, stdout=log)
    lines = (results/'sprt.log').read_text().splitlines()
    print('\n'.join(lines[-10:]))
    if not lines or not lines[-1].startswith(('RESULT: ACCEPTED','RESULT: REJECTED')):
        raise RuntimeError(f'Unresolved test, return code {result.returncode}')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('which',choices=('loss','spatial'))
    parser.add_argument('--concurrency',type=int,default=4)
    args=parser.parse_args()
    compare(args.which, args.concurrency)
