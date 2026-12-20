"""Assemble the private Colab transfer ZIP and pin its hash in the notebook."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile
from colab import ROOT, NET, SEED, SOURCES

ZIP = ROOT / "nnue/aegis_distill.zip"
NOTEBOOK = ROOT / "nnue/train_distill.ipynb"
PATCH = ROOT / "nnue/distill/spatial-experiment.patch"


def experimental_sources():
    """Apply the isolated experiment to a temporary copy, never to the release tree."""
    paths = [line[6:] for line in PATCH.read_text(encoding='utf-8').splitlines()
             if line.startswith('--- a/')]
    with tempfile.TemporaryDirectory() as tmp:
        for name in paths:
            if Path(name).is_absolute() or '..' in Path(name).parts:
                raise ValueError(name)
            dest = Path(tmp)/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT/name).read_bytes().replace(b'\r\n', b'\n'))
        subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '--no-index', str(PATCH)],
                       cwd=tmp, check=True)
        return {name: (Path(tmp)/name).read_bytes() for name in paths}


def pack():
    files = set(ROOT.glob("*.h"))
    files.update(ROOT / f for f in SOURCES)
    files.update(p for p in (ROOT/'sf19/vendor').rglob('*') if p.is_file())
    files.update([ROOT/'sf19/bridge.h', ROOT/'sf19/README.md', SEED, NET,
                  ROOT/'nnue/train.py', ROOT/'nnue/nnue_format.py', Path(__file__).with_name('colab.py').resolve()])
    with (ROOT/'.local/distill/test.bin').open('rb') as f:
        probe = f.read(200*32)
    assert len(probe) == 6400
    changes = experimental_sources()
    with zipfile.ZipFile(ZIP.with_suffix('.partial'), 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for path in sorted(files):
            name = path.relative_to(ROOT).as_posix()
            if name in changes:
                z.writestr(name, changes[name])
            else:
                z.write(path, name)
        z.writestr('teacher_probe.bin',probe)
    ZIP.with_suffix('.partial').replace(ZIP)
    fingerprint = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    for cell in nb['cells']:
        cell['source'] = [f"BUNDLE_SHA = '{fingerprint}'\n" if line.startswith('BUNDLE_SHA =') else line
                          for line in cell['source']]
    NOTEBOOK.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n', encoding='utf-8')
    print(ZIP, ZIP.stat().st_size, fingerprint)


if __name__ == '__main__':
    pack()
