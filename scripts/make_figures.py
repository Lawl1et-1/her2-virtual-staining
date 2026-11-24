"""Slide-ready figures from whatever results exist (Phase 6).

    python scripts/make_figures.py --names pyramidp2p asp

Writes results/figures/:
  examples_<name>.png    one test image per HER2 level (median DAB error of that level, not cherry-picked):
                         H&E | generated | uncertainty overlay | real IHC
  metrics_summary.png    block DAB error and KID per model next to the same-level real-IHC control
  uncertainty_<name>.png sparsification curve (copied layout from the Phase 3 analysis)
Missing inputs are skipped with a message, never faked.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]
from demo_utils import overlay  # noqa: E402
from her2vs.data.bci import HER2_LEVELS  # noqa: E402
from her2vs.data.dataset import load_rgb  # noqa: E402
from her2vs.data.stain import tissue_mask  # noqa: E402
from her2vs.utils import load_config, resolve  # noqa: E402

OUT = ROOT / "results" / "figures"


def examples(name: str, raw_root: Path) -> None:
    per = ROOT / "results" / name / "per_image_test.csv"
    if not per.exists():
        print(f"[{name}] no per_image_test.csv, skipping examples"); return
    df = pd.read_csv(per, dtype={"her2": str}).dropna(subset=["dab_block_mae"])
    unc_dir = ROOT / "results" / "precomputed" / name / "test_uncertainty"
    rows = []
    for lvl in HER2_LEVELS:
        g = df[df.her2 == lvl].sort_values("dab_block_mae")
        if len(g):
            rows.append(g.iloc[len(g) // 2])  # median error: a typical case
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 4, figsize=(12, 3.1 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, row in zip(axes, rows):
        he, real = load_rgb(raw_root / row.he_path), load_rgb(raw_root / row.ihc_path)
        fake = load_rgb(ROOT / "results" / "precomputed" / name / "test" / row["name"])
        npz = unc_dir / (row["name"].rsplit(".", 1)[0] + ".npz")
        if npz.exists():
            u = np.load(npz)["unc_dab_256"].astype(np.float32)
            ov = overlay(fake, u, 0.6, float(np.percentile(u, 99)) or 1e-3, tissue_mask(he))
        else:
            ov = np.full_like(fake, 255)
        for ax, im, t in zip(r, (he, fake, ov, real),
                             ("H&E input", "generated IHC", "uncertainty (DAB std)" if npz.exists() else "no uncertainty map",
                              "real IHC (adjacent section)")):
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=10)
        r[0].set_ylabel(f"HER2 {row.her2}\nDAB err {row.dab_block_mae:.3f}", fontsize=10)
    fig.suptitle(f"{name}: typical test case per HER2 level (median error, not selected)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"examples_{name}.png", dpi=130)
    plt.close(fig)
    print("wrote", OUT / f"examples_{name}.png")


def metrics_summary(names: list[str]) -> None:
    rows = []
    for n in names:
        p = ROOT / "results" / n / "summary_test.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        rows.append({"model": n, "dab": s["model"].get("dab_block_mae"), "ctrl": s["control_same_level_real_ihc"].get("dab_block_mae"),
                     "dab_wc": (s.get("model_well_corresponding") or {}).get("dab_block_mae"),
                     "kid": (s.get("distribution") or {}).get("kid")})
    if not rows:
        print("no summary_test.json found, skipping metrics summary"); return
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(df))
    axes[0].bar(x - 0.2, df.dab, 0.4, label="model (all pairs)")
    axes[0].bar(x + 0.2, df.dab_wc.fillna(0), 0.4, label="model (well-corresponding pairs)")
    axes[0].axhline(df.ctrl.mean(), color="k", ls="--", label="control: real IHC, same level, other tissue")
    axes[0].set_xticks(x, df.model); axes[0].set_ylabel("block DAB error (lower = better)")
    axes[0].legend(fontsize=8)
    if df.kid.notna().any():
        axes[1].bar(x, df.kid.fillna(0)); axes[1].set_xticks(x, df.model); axes[1].set_ylabel("KID (lower = more realistic)")
    else:
        axes[1].axis("off")
    fig.tight_layout(); fig.savefig(OUT / "metrics_summary.png", dpi=150); plt.close(fig)
    print("wrote", OUT / "metrics_summary.png")


def uncertainty_fig(name: str) -> None:
    d = ROOT / "results" / name / "uncertainty_test"
    if not (d / "sparsification_all.csv").exists():
        print(f"[{name}] no Phase 3 results, skipping"); return
    s = json.loads((d / "summary.json").read_text())
    subsets = [k for k in ("all", "well_corresponding") if (d / f"sparsification_{k}.csv").exists()]
    fig, axes = plt.subplots(1, len(subsets), figsize=(5.5 * len(subsets), 4), squeeze=False)
    for ax, k in zip(axes[0], subsets):
        c = pd.read_csv(d / f"sparsification_{k}.csv")
        for col, lab, sty in (("oracle", "oracle", "k--"), ("random", "random (control)", ":"),
                              ("uncertainty", "uncertainty map", "-"), ("dab_magnitude", "predicted DAB (trivial)", "-.")):
            ax.plot(c.fracs * 100, c[col], sty, lw=2, label=lab, color={"random": "grey"}.get(col))
        sc = s["subsets"][k]
        ax.set_title(f"{k.replace('_', ' ')}: AURG {sc['sparsification']['uncertainty']['AURG']:.2f} "
                     f"(trivial {sc['sparsification']['dab_magnitude']['AURG']:.2f})", fontsize=10)
        ax.set_xlabel("% most uncertain blocks removed"); ax.set_ylabel("mean DAB error of the rest"); ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(s["verdict"], fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / f"uncertainty_{name}.png", dpi=150); plt.close(fig)
    print("wrote", OUT / f"uncertainty_{name}.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["pyramidp2p", "asp"])
    ap.add_argument("--raw-root", default=None, help="dataset folder used for these results (default from configs/data.yaml)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    raw = Path(args.raw_root) if args.raw_root else resolve(load_config("configs/data.yaml")["paths"]["raw_root"])
    for n in args.names:
        examples(n, raw)
        uncertainty_fig(n)
    metrics_summary(args.names)


if __name__ == "__main__":
    main()
