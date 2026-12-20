"""Create disjoint samples, relabel with the SF19 adapter, verify against the UCI build."""
from pathlib import Path
import subprocess
import sys
import hashlib
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "nnue"))
from nnue_format import read_records, record_to_fen, decode_record

SOURCES = (("gen2.bin", 657867, 500000, 20000),
           ("lc0_t80_47m.bin", 47147700, 3000000, 50000),
           ("lc0_t80_23m.bin", 22852300, 1500000, 30000))
NET = ROOT / "nn-1a298aa575a0.nnue"
WORK = ROOT / ".local/distill"


def sample():
    rng = np.random.default_rng(2718)
    blocks = []
    for name, n, train, test in SOURCES:
        rows = read_records(ROOT / name)
        assert len(rows) == n
        # Hold out a contiguous region per source, with a gap before the train pool.
        tail = 100000 if n < 1000000 else 500000
        size = min(n-tail-2048, int(train*1.17))
        indices = rng.choice(n-tail-2048, size, replace=False)
        blocks += [np.array(rows[-tail:-tail+test*2]), rows[np.sort(indices)]]
        rng.shuffle(blocks[-1])
    # Only the placement and side to move affect either model. Exclude duplicates
    # even when scores, outcome or record padding differ.
    data = np.concatenate(blocks)
    key = np.ascontiguousarray(data[:, :25])
    # Check that unused packed piece slots have one canonical encoding.
    for start in range(0, len(data), 100000):
        part = data[start:start+100000]
        count = np.unpackbits(part[:, :8], axis=1).sum(axis=1)[:, None]
        pcs = part[:, 8:24]
        slot = 2 * np.arange(16)
        if np.any(np.where(slot >= count, pcs, np.where(slot+1 == count, pcs >> 4, 0))):
            raise ValueError('noncanonical padding in packed pieces')
    key[:, 24] = data[:, 27]
    del data
    _, ids = np.unique(key.view("V25").ravel(), return_index=True)
    keep = np.zeros(len(key), dtype=bool)
    keep[ids] = True
    pos = 0
    for i, block in enumerate(blocks):
        n = SOURCES[i//2][3 if i % 2 == 0 else 2]
        rows = block[keep[pos:pos+len(block)]][:n]
        pos += len(block)
        if len(rows) != n:
            raise ValueError((i, len(rows), n))
        blocks[i] = rows
    for label, parts in [('test', blocks[::2]), ('pilot', blocks[1::2])]:
        combined = np.concatenate(parts)
        with (WORK / (label+'.raw')).open('xb') as f:
            combined.tofile(f)
        print(label, len(combined), 'distinct boards with side to move', flush=True)


def relabel(label):
    src = WORK / (label+'.raw')
    dst = WORK / (label+'.bin')
    subprocess.run([WORK/'label.exe','teacher', NET, src, dst, '5'],check=True)
    old, new = read_records(src), read_records(dst)
    assert len(new)==len(old) and np.array_equal(old[:,:24],new[:,:24]) and np.array_equal(old[:,26:],new[:,26:])
    # Independent Python decoder and the tested hybrid UCI executable.
    sample = [decode_record(r) for r in new[np.linspace(0,len(new)-1,200,dtype=int)]]
    lines = ''.join('position fen '+record_to_fen(r)+'\neval\n' for r in sample)
    out = subprocess.run([ROOT/'Aegis-SF19-NNUE.exe'],input=lines+'quit\n',
                         capture_output=True,text=True,check=True,timeout=60).stdout
    got = list(map(int,re.findall(r'NNUE eval \(side to move\): (-?\d+) cp',out)))
    expected = [r['score_white'] * (-1 if r['stm'] else 1) for r in sample]
    if got != expected or len(got)!=200:
        raise ValueError('label mismatch')
    print(label, '200/200 static labels match hybrid UCI, SHA256', hashlib.sha256(dst.read_bytes()).hexdigest(),flush=True)


if __name__ == "__main__":
    assert hashlib.sha256(NET.read_bytes()).hexdigest() == '1a298aa575a085434d29027978dc36867fe9c5bcea9376654b7a8eba1e52dfc2'
    sample()
    relabel('test')
    relabel('pilot')
