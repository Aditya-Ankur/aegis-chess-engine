"""Colab helpers for the 130M Aegis teacher run. Also usable for local smoke tests."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NET = ROOT / 'nn-1a298aa575a0.nnue'
SEED = ROOT / 'nn_best_v3.bin'
TEACHER_SHA = '1a298aa575a085434d29027978dc36867fe9c5bcea9376654b7a8eba1e52dfc2'
SEED_SHA = '3aedd9207f8e796b1aea01702865ff5eedd0acaf75ae3ea2dbf3511372268810'
FILES = {
    'gen1.bin': (60001569, None),
    'lc0_t80_47m.bin': (47147700, 'e81f717b3863aafeb5118cbc5fabe476dfd3b3b5b523d9855473e0f71f62e1b9'),
    'lc0_t80_23m.bin': (22852300, 'c997dd51b4a10b0091da36920651cbadf7d06916e97acc29466147c96c3dcbdb')
}
SOURCES = ('bitboard.cpp position.cpp movegen.cpp nnue.cpp nnue/distill/label.cpp '
           'sf19/bridge.cpp sf19/vendor/attacks.cpp sf19/vendor/bitboard.cpp '
           'sf19/vendor/nnue/network.cpp sf19/vendor/nnue/nnue_accumulator.cpp '
           'sf19/vendor/nnue/features/full_threats.cpp sf19/vendor/nnue/features/half_ka_v2_hm.cpp '
           'sf19/vendor/nnue/features/pp_3wide.cpp').split()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build(work):
    work = work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    if digest(NET) != TEACHER_SHA or digest(SEED) != SEED_SHA:
        raise ValueError('Unexpected teacher or seed checksum')
    exe = work / ('label.exe' if os.name == 'nt' else 'label')
    # Stockfish and Aegis both have bitboard.cpp. Compile directly to unique temp objects.
    flags = ['-std=c++17', '-O3', '-pthread', '-DNDEBUG', '-I.', '-mavx2', '-mbmi2',
             '-mpopcnt', '-mbmi', '-DAEGIS_SF19', '-DIS_64BIT', '-DUSE_POPCNT',
             '-DUSE_PEXT', '-DUSE_SSE2', '-DUSE_SSSE3', '-DUSE_SSE41', '-DUSE_AVX2']
    if sys.platform.startswith('linux'):
        flags_cpu = set(Path('/proc/cpuinfo').read_text().split())
        if not {'avx2', 'bmi1', 'bmi2', 'popcnt'} <= flags_cpu:
            raise RuntimeError('Labeling requires an x86 runtime with AVX2, BMI1, BMI2 and POPCNT.')
    subprocess.run(['g++', *flags, *SOURCES, '-o', str(exe)], cwd=ROOT, check=True)
    return exe


def run_label(exe, raw, dest, threads):
    subprocess.run([exe, 'teacher', NET, raw, dest, str(threads)], check=True)


def check_teacher(exe, fixture):
    # Recompute known UCI labels. Zero the scores first to detect a no-op.
    expected = np.fromfile(fixture, dtype=np.uint8).reshape(-1, 32)
    with tempfile.TemporaryDirectory() as d:
        raw, dest = Path(d)/'in', Path(d)/'out'
        rows = expected.copy()
        rows[:, 24:26] = 0
        rows.tofile(raw)
        run_label(exe, raw, dest, 1)
        if dest.read_bytes() != expected.tobytes():
            raise ValueError('Incorrect teacher output. Stopping before data preparation.')
    print(f'Teacher parity {len(rows)}/{len(rows)}')


def find(drive, name):
    for folder in (drive/'nnue', drive):
        path = folder/name
        if path.is_file():
            return path
    return None


def stage(drive, work, files=FILES):
    """Extract only named data members. Never execute the trainers in the data ZIPs."""
    work.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (count, sha) in files.items():
        target = work/name
        source = find(drive, name)
        archive = None
        if source is None and name != 'gen1.bin':
            archive = find(drive, Path(name).stem+'.zip') or find(drive, 'aegis_colab_70m.zip')
        if source is None and archive is None:
            raise FileNotFoundError(f'Need {name} or its original ZIP in MyDrive/nnue')
        tmp = target.with_suffix('.partial')
        print('Staging',name,flush=True)
        if source:
            if target.resolve() == source.resolve():
                raise ValueError('Use a separate staging directory')
            shutil.copyfile(source, tmp)
        else:
            with zipfile.ZipFile(archive) as z:
                matches = [m for m in z.infolist() if Path(m.filename).name == name]
                if len(matches)!=1 or matches[0].file_size != count * 32:
                    raise ValueError(f'Unexpected contents in {archive}')
                with z.open(matches[0]) as inp, tmp.open('wb') as out:
                    shutil.copyfileobj(inp, out, 4 << 20)
        fingerprint = digest(tmp)
        if tmp.stat().st_size != count * 32 or (sha and fingerprint != sha):
            raise ValueError(f'Wrong size or SHA-256 for {name}')
        tmp.replace(target)
        paths.append(target)
        print(f'{name}  {count:,} positions  {fingerprint}', flush=True)
    return paths


def relabel(paths, exe, cache, threads=2, block=5_000_000):
    """Cache only White-perspective int16 scores. Source chunks identify the exact labels."""
    cache.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    total = sum(p.stat().st_size // 32 for p in paths)
    done = 0
    labeled = []
    for path in paths:
        dest = path.with_name('teacher_'+path.name)
        partial = dest.with_suffix('.partial')
        with path.open('rb') as inp, partial.open('wb') as out, tempfile.TemporaryDirectory(dir=path.parent) as d:
            raw, scored = Path(d)/'in', Path(d)/'out'
            while chunk := inp.read(block*32):
                n = len(chunk)//32
                key = hashlib.sha256(chunk).hexdigest()
                entry = cache / (key+'.scores')
                rows = np.frombuffer(chunk, np.uint8).reshape(n,32).copy()
                blob = entry.read_bytes() if entry.exists() else b''
                cached = len(blob)==32+n*2 and blob[:32]==hashlib.sha256(blob[32:]).digest()
                if cached:
                    scores = blob[32:]
                else:
                    raw.write_bytes(chunk)
                    run_label(exe, raw, scored, threads)
                    new = np.fromfile(scored, np.uint8).reshape(n,32)
                    scored.unlink()
                    if not (np.array_equal(new[:,:24],rows[:,:24]) and np.array_equal(new[:,26:],rows[:,26:])):
                        raise ValueError('Teacher changed board or result bytes')
                    scores = new[:,24:26].tobytes()
                    tmp = entry.with_suffix('.partial')
                    tmp.write_bytes(hashlib.sha256(scores).digest() + scores)
                    tmp.replace(entry)
                rows[:,24:26] = np.frombuffer(scores,np.uint8).reshape(n,2)
                rows.tofile(out)
                done += n
                rate = done / max(.001, time.monotonic()-start)
                print(f'{path.name} {"cached" if cached else "labeled"} {done:,}/{total:,} '
                      f'{100*done/total:.1f}%  {rate:,.0f} pos/s  ETA {(total-done)/rate/60:.1f} min',flush=True)
        partial.replace(dest)
        labeled.append(dest)
    return labeled
