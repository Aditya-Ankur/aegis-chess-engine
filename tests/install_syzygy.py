"""Install or verify all standard 3-5 piece Syzygy tables against the Lichess manifest."""
from pathlib import Path
import hashlib
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MIRROR = "https://github.com/andygun111/syzygy-3-4-5-piece-tablebases.git"
REVISION = "77385b3d79b6244d3364eae961cd9b9704f75826"


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")


def main():
    dest = ROOT / "syzygy"
    dest.mkdir(exist_ok=True)
    missing = {}
    manifest = Path(__file__).with_name("syzygy.sha256")
    for line in manifest.read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        if (dest / name).exists():
            verify(dest / name, digest)
        else:
            missing[name] = digest
    if missing:
        print("Fetching the 3-5 piece set. Allow about 3 GB for temporary files and tables.", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "clone", "--no-checkout", "--depth", "1", MIRROR, tmp], check=True)
            if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp, text=True).strip() != REVISION:
                subprocess.run(["git", "fetch", "--depth", "1", "origin", REVISION], cwd=tmp, check=True)
            subprocess.run(["git", "restore", "--source=" + REVISION, "--worktree", "--", "files"],
                           cwd=tmp, check=True)
            for name, digest in missing.items():
                src = Path(tmp) / "files" / name
                verify(src, digest)
                shutil.copyfile(src, dest / name)
                verify(dest / name, digest)
    print("Verified", len(manifest.read_text().splitlines()), "Syzygy files in", dest)


if __name__ == "__main__":
    main()
