"""Dataset exploration: counts, examples, DAB per HER2 level, misalignment.

Usage: python data/explore.py --config configs/data.yaml --n-align 300
Outputs in results/phase1/ (figures + explore_summary.json).
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from her2vs.data.alignment import multiscale_ncc, pair_alignment
from her2vs.data.bci import HER2_LEVELS
from her2vs.data.dataset import load_rgb
from her2vs.data.stain import dab, tissue_mask
from her2vs.utils import load_config, resolve, seed_everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--n-align", type=int, default=300, help="pairs sampled for alignment/DAB stats")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    root = resolve(cfg["paths"]["raw_root"])
    fig_dir = resolve(cfg["paths"]["figures"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(resolve(cfg["paths"]["index_csv"]), dtype={"her2": str})
    summary: dict = {}

    # 1. Counts per split and HER2 level
    counts = df.groupby(["split", "her2"]).size().unstack(fill_value=0).reindex(columns=HER2_LEVELS, fill_value=0)
    counts["total"] = counts.sum(axis=1)
    summary["counts"] = counts.to_dict(orient="index")
    print(counts)
    ax = counts[HER2_LEVELS].T.plot.bar(figsize=(6, 3.5), rot=0)
    ax.set_xlabel("HER2 level")
    ax.set_ylabel("pairs")
    ax.set_title("BCI pairs per HER2 level and split")
    plt.tight_layout()
    plt.savefig(fig_dir / "counts.png", dpi=150)
    plt.close()

    # Image size check on a few files
    sizes = {load_rgb(root / p).shape for p in df["he_path"].sample(10, random_state=0)}
    summary["image_shapes_sample"] = [list(s) for s in sizes]

    # 2. Examples: 2 pairs per HER2 level, test split
    rng = np.random.default_rng(cfg["seed"])
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for r, lvl in enumerate(HER2_LEVELS):
        pool = df[(df["split"] == "test") & (df["her2"] == lvl)]
        picks = pool.iloc[rng.choice(len(pool), size=min(2, len(pool)), replace=False)] if len(pool) else pool
        for c, (_, row) in enumerate(picks.iterrows()):
            axes[r, 2 * c].imshow(load_rgb(root / row["he_path"]))
            axes[r, 2 * c].set_title(f"H&E {row['name']}", fontsize=8)
            axes[r, 2 * c + 1].imshow(load_rgb(root / row["ihc_path"]))
            axes[r, 2 * c + 1].set_title(f"IHC HER2 {lvl}", fontsize=8)
    for a in axes.ravel():
        a.axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "examples_per_level.jpg", dpi=110)
    plt.close()

    # 3. DAB intensity per level + 4. misalignment, on a seeded sample
    per_split = max(1, args.n_align // df["split"].nunique())
    sample = pd.concat(
        [g.sample(min(len(g), per_split), random_state=cfg["seed"]) for _, g in df.groupby("split")]
    )
    dab_rows, align_rows = [], []
    for _, row in tqdm(sample.iterrows(), total=len(sample), desc="alignment", mininterval=10):
        he = load_rgb(root / row["he_path"])
        ihc = load_rgb(root / row["ihc_path"])
        m = tissue_mask(he)  # H&E mask; IHC counterstain is too pale for it
        d = dab(ihc)
        dab_rows.append({"her2": row["her2"], "split": row["split"], "dab_mean": float(d[m].mean()) if m.any() else np.nan,
                         "tissue_frac": float(m.mean())})
        for t in pair_alignment(he, ihc):
            t.update(name=row["name"], split=row["split"], her2=row["her2"])
            align_rows.append(t)
    dab_df = pd.DataFrame(dab_rows)

    # 5. Multi-scale correspondence: matched pairs vs a mismatched control
    # (H&E of one pair against the IHC of another random pair).
    ms_rows = []
    names = sample.reset_index(drop=True)
    perm = np.random.default_rng(cfg["seed"] + 1).permutation(len(names))
    for i, row in tqdm(names.iterrows(), total=len(names), desc="multiscale", mininterval=10):
        he = load_rgb(root / row["he_path"])
        ihc = load_rgb(root / row["ihc_path"])
        other = load_rgb(root / names.iloc[perm[i] if perm[i] != i else (i + 1) % len(names)]["ihc_path"])
        ms_rows.append({"kind": "matched", **multiscale_ncc(he, ihc)})
        ms_rows.append({"kind": "mismatched", **multiscale_ncc(he, other)})
    ms = pd.DataFrame(ms_rows)
    ms.to_csv(fig_dir / "multiscale_ncc.csv", index=False)
    summary["multiscale_ncc_median"] = ms.groupby("kind").median().round(3).to_dict(orient="index")
    cols = [c for c in ms.columns if c.startswith("ncc_s")]
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3.2), sharey=True)
    for ax, c in zip(axes, cols):
        for kind in ("mismatched", "matched"):
            ax.hist(ms.loc[ms.kind == kind, c], bins=40, alpha=0.6, label=kind)
        ax.set_title(f"blur sigma {c[5:]} px")
        ax.set_xlabel("NCC haematoxylin H&E vs IHC")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "multiscale_correspondence.png", dpi=150)
    plt.close()
    print("multiscale NCC medians:", summary["multiscale_ncc_median"])
    al = pd.DataFrame(align_rows)
    al.to_csv(fig_dir / "alignment_tiles.csv", index=False)

    summary["dab_mean_by_level"] = dab_df.groupby("her2")["dab_mean"].describe().round(4).to_dict(orient="index")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.boxplot([dab_df.loc[dab_df.her2 == l, "dab_mean"].dropna() for l in HER2_LEVELS], tick_labels=HER2_LEVELS)
    ax.set_xlabel("HER2 level (label)")
    ax.set_ylabel("mean DAB OD in tissue (real IHC)")
    ax.set_title("DAB signal vs HER2 label")
    plt.tight_layout()
    plt.savefig(fig_dir / "dab_by_level.png", dpi=150)
    plt.close()

    q = lambda s: {k: round(float(v), 3) for k, v in s.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).items()}
    summary["alignment"] = {
        "n_pairs": int(sample.shape[0]),
        "n_tiles_256": int(len(al)),
        "shift_px_quantiles": q(al["shift_px"]),
        "frac_tiles_shift_gt_8px": round(float((al["shift_px"] > 8).mean()), 3),
        "frac_tiles_shift_gt_32px": round(float((al["shift_px"] > 32).mean()), 3),
        "ncc_raw_quantiles": q(al["ncc_raw"]),
        "ncc_shifted_quantiles": q(al["ncc_shifted"]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].hist(al["shift_px"].clip(upper=128), bins=64)
    axes[0].set_xlabel("best translation per 256 px tile (px, clipped at 128)")
    axes[0].set_ylabel("tiles")
    axes[0].set_title("H&E vs IHC shift (haematoxylin channel)")
    axes[1].hist(al["ncc_raw"], bins=50, alpha=0.6, label="as given")
    axes[1].hist(al["ncc_shifted"], bins=50, alpha=0.6, label="after best shift")
    axes[1].set_xlabel("NCC of haematoxylin channels")
    axes[1].legend()
    axes[1].set_title("Structural agreement per tile")
    plt.tight_layout()
    plt.savefig(fig_dir / "misalignment.png", dpi=150)
    plt.close()

    with open(fig_dir / "explore_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary["alignment"], indent=2))


if __name__ == "__main__":
    main()
