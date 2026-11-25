"""Tissue fraction of every test H&E image, for the demo's automatic case selection.

    python scripts/make_demo_index.py        # -> results/demo/test_tissue.csv (CPU only, ~2 min)

The demo's "typical case per HER2 level" only considers images that are mostly
tissue, so a near-empty field is never shown as typical.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from her2vs.data.dataset import load_rgb  # noqa: E402
from her2vs.data.stain import tissue_mask  # noqa: E402
from her2vs.utils import load_config, resolve  # noqa: E402


def fraction(path: str) -> float:
    return float(tissue_mask(load_rgb(Path(path))).mean())


def main() -> None:
    d = load_config("configs/data.yaml")
    idx = pd.read_csv(resolve(d["paths"]["index_csv"]), dtype={"her2": str})
    test = idx[idx.split == "test"]
    root = resolve(d["paths"]["raw_root"])
    with ProcessPoolExecutor(4) as ex:
        fr = list(ex.map(fraction, [str(root / p) for p in test.he_path], chunksize=16))
    out = ROOT / "results" / "demo" / "test_tissue.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"name": test.name.values, "tissue_fraction": [round(f, 3) for f in fr]}).to_csv(out, index=False)
    print(out, pd.Series(fr).describe().round(3).to_dict())


if __name__ == "__main__":
    main()
