"""Package the committed code as a zip to upload as a private Kaggle dataset.

    python scripts/make_kaggle_code.py            # -> kaggle_upload/her2vs_code.zip

Why: the notebook then needs neither a GitHub token nor a push. Only files
tracked by git at HEAD go in (git archive), so data, weights and anything
git-ignored can never end up in the zip. Uncommitted changes are NOT included:
the script refuses to run with a dirty src/, configs/ or notebooks/ unless
--allow-dirty is given.

Layout inside the zip: her2vs_code/<repo files> + her2vs_code/KAGGLE_CODE.txt
(commit hash, branch, date). The notebook finds the code by that marker.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="kaggle_upload/her2vs_code.zip")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    dirty = git("status", "--porcelain", "--", "src", "configs", "notebooks", "data/splits", "pyproject.toml")
    if dirty and not args.allow_dirty:
        sys.exit(f"Uncommitted changes would be left out of the zip; commit them first:\n{dirty}")
    commit, branch = git("rev-parse", "--short", "HEAD"), git("rev-parse", "--abbrev-ref", "HEAD")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    git("archive", "--format=zip", "--prefix=her2vs_code/", "-o", str(out), "HEAD")
    with zipfile.ZipFile(out, "a") as z:
        z.writestr("her2vs_code/KAGGLE_CODE.txt",
                   f"commit {commit}\nbranch {branch}\ncreated {time.strftime('%Y-%m-%d %H:%M')}\n")
        names = z.namelist()
    bad = [n for n in names if n.endswith((".pt", ".pth", ".ckpt", ".safetensors")) or "/data/raw/" in n]
    if bad:
        out.unlink()
        sys.exit(f"Refusing: weights or raw data in the archive: {bad[:5]}")
    print(f"{out}  ({out.stat().st_size / 1e6:.1f} MB, {len(names)} entries, commit {commit} on {branch})")


if __name__ == "__main__":
    main()
