"""Measure teacher error on untouched positions and check the exact Aegis export."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from prepare import ROOT, WORK, SOURCES, read_records


def scores(path):
    return read_records(path)[:, 24:26].copy().view('<i2').ravel().astype(float)


def evaluate(candidate, baseline=ROOT/"nn_best_v3.bin", engine=ROOT/"Aegis-V3-E4-Endgame.exe",
             labeler=WORK/"label.exe"):
    test = WORK / "test.bin"
    if candidate.read_bytes() == baseline.read_bytes():
        raise RuntimeError("No new student selected. Do not match the seed against itself.")
    print("Student SHA256", hashlib.sha256(candidate.read_bytes()).hexdigest(), flush=True)
    subprocess.run([sys.executable, '-B', ROOT/'nnue/check_net.py', '--engine', engine,
                    '--net', candidate, '--data', test, '--count', '200'], check=True)
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        predicted = []
        for i, net in enumerate((baseline, candidate)):
            dst = Path(temp) / f'prediction_{i}.bin'
            subprocess.run([labeler, 'student', net, test, dst, '4'], check=True)
            predicted.append(scores(dst))
    target = scores(test)
    assert len(target) == sum(source[3] for source in SOURCES)
    sigmoid = lambda z: 1 / (1 + np.exp(-z / 400))
    subsets = {'all': np.ones(len(target), bool)}
    index = np.arange(len(target))
    offset = 0
    for source, _, _, size in SOURCES:
        subsets[source] = (index >= offset) & (index < offset + size)
        offset += size
    material = np.unpackbits(read_records(test)[:, :8], axis=1).sum(1)
    subsets['6-10 pieces'] = (material >= 6) & (material <= 10)
    subsets['teacher within 100 cp'] = np.abs(target) <= 100
    subsets['teacher over 300 cp'] = np.abs(target) > 300
    print("Subset | count | seed/student MAE cp | seed/student sigmoid MSE")
    for name, mask in subsets.items():
        mae = [np.abs(y[mask]-target[mask]).mean() for y in predicted]
        loss = [np.square(sigmoid(y[mask])-sigmoid(target[mask])).mean() for y in predicted]
        print(f"{name} | {mask.sum()} | {mae[0]:.2f} / {mae[1]:.2f} | {loss[0]:.7f} / {loss[1]:.7f}")


if __name__ == '__main__':
    evaluate(WORK/'fit/nn_best.bin')
