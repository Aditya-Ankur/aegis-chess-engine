"""Short paired games after export parity. This does not install a candidate."""
import subprocess
import sys
from statistics import median
from prepare import ROOT, WORK
from evaluate import evaluate
sys.path.insert(0, str(ROOT / 'tests'))
from nnue_speed import request

ENGINE = ROOT / 'Aegis-V3-E4-Endgame.exe'
HYBRID = ROOT / 'Aegis-SF19-NNUE.exe'
STUDENT = WORK / 'fit/nn_best.bin'
SEED = ROOT / 'nn_best_v3.bin'


def speed():
    fens = ['r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1']
    fens += (ROOT/'tests/opening-suite.epd').read_text().splitlines()[::10]
    rates = {'V3': [], 'student': []}
    with subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        request(p, "uci\nsetoption name Threads value 1\nsetoption name Hash value 16\nisready")
        for i in range(4):
            for name, net in [('V3', SEED), ('student', STUDENT)][::1 if i%2==0 else -1]:
                result = request(p, f"setoption name EvalFile value {net}\nisready")
                if not any(x.startswith('info string loaded ') for x in result):
                    raise RuntimeError(result)
                request(p, 'ucinewgame\nposition startpos\ngo depth 10', 'bestmove')
                ms = nodes = 0
                for fen in fens:
                    request(p, 'ucinewgame\nisready')
                    result = request(p, f"position fen {fen}\ngo depth 12", "bestmove")
                    info = next(line.split() for line in result if line.startswith('info depth 12 '))
                    ms += int(info[info.index('time')+1])
                    nodes += int(info[info.index('nodes')+1])
                rates[name].append(nodes * 1000 / ms)
                print(name, nodes, 'nodes', ms, 'ms', flush=True)
        p.stdin.write('quit\n')
        p.stdin.flush()
    for name, values in rates.items():
        print(name, round(median(values)), 'median nodes/s', flush=True)


def match(gate):
    name = 'v3' if gate else 'hybrid'
    log = WORK / (name + '.log')
    games = WORK / (name + '.pgn')
    if games.exists() or log.exists():
        raise FileExistsError(name+' results already exist')
    runner = ROOT / 'tests' / ('sprt.py' if gate else 'duel.py')
    cmd = [sys.executable, '-B', '-u', runner, ENGINE, ENGINE if gate else HYBRID,
           '--new-option', f'EvalFile={STUDENT}', '--tc', '1+0.02',
           '--book', ROOT/'tests/Aegis_Competitive_100.epd', '--concurrency', '6',
           '--threads', '1', '--hash', '16', '--seed', '24562', '--interval','5',
           '--no-draw', '--no-resign', '--pgnout', games]
    if gate:
        cmd += ['--elo0','0','--elo1','60','--model','logistic','--max-pairs','500']
    else:
        cmd += ['--pairs','20']
    print('Running', name, flush=True)
    with log.open('x',encoding='utf8') as transcript:
        result = subprocess.run(cmd, cwd=WORK, stdout=transcript)
    lines = log.read_text(encoding='utf8').splitlines()
    print('\n'.join(lines[-10:]), flush=True)
    if result.returncode and not (gate and lines and lines[-1].startswith('RESULT: REJECTED')):
        raise RuntimeError('Match incomplete, check '+str(log))


if __name__ == '__main__':
    if not (WORK/'fit/nn.bin').exists():
        raise RuntimeError('Training incomplete')
    evaluate(STUDENT)
    speed()
    match(True)
    match(False)
