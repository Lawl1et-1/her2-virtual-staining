"""Build the pair index with train/val/test splits.

Usage: python data/prepare_index.py --config configs/data.yaml
Writes data/processed/bci_index.csv (one row per pair).
"""
from __future__ import annotations

import argparse

from her2vs.data.bci import add_val_split, build_index, check_no_leakage
from her2vs.utils import load_config, resolve, seed_everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])

    df = build_index(resolve(cfg["paths"]["raw_root"]))
    df = add_val_split(df, cfg["split"]["val_fraction"], cfg["split"]["val_block_size"], cfg["seed"])
    check_no_leakage(df)

    out = resolve(cfg["paths"]["index_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby(["split", "her2"]).size().unstack(fill_value=0))
    print(f"Wrote {len(df)} pairs to {out}")


if __name__ == "__main__":
    main()
