"""Visualise pairs, raw or as the training loader sees them.

Usage:
    python data/visualize_pairs.py --split test --n 6                 # raw pairs
    python data/visualize_pairs.py --split train --n 6 --augmented    # crops + augmentation
    python data/visualize_pairs.py --names 00012_test_2+.png
Each row: H&E | IHC | blend of both haematoxylin channels (red = H&E,
green = IHC; yellow where nuclei overlap, red/green fringes show misalignment).
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from her2vs.data.dataset import PairedBCIDataset, load_rgb, to_image
from her2vs.data.stain import haematoxylin
from her2vs.utils import load_config, resolve, seed_everything


def h_overlay(he: np.ndarray, ihc: np.ndarray) -> np.ndarray:
    def norm(x):
        lo, hi = np.percentile(x, [1, 99])
        return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)

    a, b = norm(haematoxylin(he)), norm(haematoxylin(ihc))
    return np.stack([a, b, np.zeros_like(a)], -1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--augmented", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    root = resolve(cfg["paths"]["raw_root"])
    df = pd.read_csv(resolve(cfg["paths"]["index_csv"]), dtype={"her2": str})

    if args.names:
        df = df[df["name"].isin(args.names)]
        split = df["split"].iloc[0]
    else:
        split = args.split
    sub = df[df["split"] == split].sample(min(args.n, (df["split"] == split).sum()), random_state=cfg["seed"])

    pairs = []
    if args.augmented:
        ds = PairedBCIDataset(df, root, split, cfg, train=True, seed=cfg["seed"])
        pos = {n: i for i, n in enumerate(ds.df["name"])}
        for name in sub["name"]:
            item = ds[pos[name]]
            pairs.append((name, to_image(item["he"]), to_image(item["ihc"])))
    else:
        for _, row in sub.iterrows():
            pairs.append((row["name"], load_rgb(root / row["he_path"]), load_rgb(root / row["ihc_path"])))

    fig, axes = plt.subplots(len(pairs), 3, figsize=(10.5, 3.5 * len(pairs)), squeeze=False)
    for r, (name, he, ihc) in enumerate(pairs):
        for c, (img, title) in enumerate([(he, f"H&E {name}"), (ihc, "IHC"), (h_overlay(he, ihc), "H overlay (R=H&E, G=IHC)")]):
            axes[r, c].imshow(img)
            axes[r, c].set_title(title, fontsize=8)
            axes[r, c].axis("off")
    plt.tight_layout()
    out = resolve(args.out or f"{cfg['paths']['figures']}/pairs_{split}{'_aug' if args.augmented else ''}.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=100)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
