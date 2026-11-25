"""Evaluate a generator on the test (or val) split.

Usage:
    python -m her2vs.evaluate_translation --ckpt checkpoints/pyramidp2p_seed42/G_final.pt --name pyramidp2p
Outputs:
    results/precomputed/<name>/<split>/*.png   generated IHC (git-ignored, used by the demo)
    results/<name>/per_image_<split>.csv        per-image metrics
    results/<name>/summary_<split>.json         aggregate metrics, all pairs and well-corresponding subset
    results/<name>/grid_best_<split>.jpg, grid_worst_<split>.jpg

Control: every metric is also computed for a REAL IHC taken from another test
pair with the same HER2 level ("same-level real IHC"). A real IHC is perfectly
realistic but not aligned to this H&E, so its scores show how much of each
pixel metric is driven by misalignment rather than by translation quality.
"""
from __future__ import annotations

import argparse
import os
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from her2vs.data.alignment import multiscale_ncc
from her2vs.data.dataset import PairedBCIDataset, load_rgb, to_image
from her2vs.eval.metrics import DistributionMetrics, block_dab_error, psnr, ssim
from her2vs.inference import predict_tiled
from her2vs.train_pix2pix import build_generator, use_amp
from her2vs.utils import PROJECT_ROOT, deep_update, load_config, resolve, seed_everything


def per_pair_metrics(fake: np.ndarray, real: np.ndarray, he: np.ndarray) -> dict:
    d = block_dab_error(fake, real, he)
    return {"psnr": psnr(fake, real), "ssim": ssim(fake, real), "dab_block_mae": d["dab_block_mae"],
            "dab_mean_fake": d["dab_mean_fake"], "dab_mean_real": d["dab_mean_real"]}


def grid(rows: pd.DataFrame, out_dir: Path, root: Path, path: Path, title: str) -> None:
    fig, axes = plt.subplots(len(rows), 3, figsize=(9, 3 * len(rows)), squeeze=False)
    for r, (_, row) in enumerate(rows.iterrows()):
        imgs = [load_rgb(root / row["he_path"]), load_rgb(out_dir / row["name"]), load_rgb(root / row["ihc_path"])]
        for c, (img, t) in enumerate(zip(imgs, ["H&E", "generated IHC", f"real IHC ({row['her2']})"])):
            axes[r, c].imshow(img)
            axes[r, c].set_title(f"{t}" + (f"  {row['name']}  DAB-MAE {row['dab_block_mae']:.4f}" if c == 0 else ""), fontsize=7)
            axes[r, c].axis("off")
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=90)
    plt.close()


def summarise(df: pd.DataFrame, prefix: str = "") -> dict:
    cols = ["psnr", "ssim", "dab_block_mae"]
    out = {f"{prefix}{c}": round(float(df[c].mean()), 4) for c in cols}
    out[f"{prefix}dab_mean_corr"] = round(float(np.corrcoef(df["dab_mean_fake"], df["dab_mean_real"])[0, 1]), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="debug: first N images")
    ap.add_argument("--no-fid", action="store_true")
    ap.add_argument("--tile", type=int, default=0,
                    help="0 = full-image inference; N = overlapping NxN tiles (e.g. the training crop size). "
                         "Choose on the val split, then use the same value on test.")
    ap.add_argument("--overlap", type=float, default=0.25, help="fraction shared by neighbouring tiles (tiled mode only)")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    dcfg = deep_update(load_config(cfg["data_config"]), cfg.get("data_overrides"))
    if os.environ.get("HER2VS_RAW_ROOT"):  # Kaggle/Colab dataset location wins over the config
        dcfg["paths"]["raw_root"] = os.environ["HER2VS_RAW_ROOT"]
    seed_everything(cfg["seed"])
    device = torch.device(os.environ.get("HER2VS_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = use_amp(cfg["train"].get("amp", "auto"), device)
    G = build_generator(cfg["model"]).to(device).eval()
    G.load_state_dict(ck["G"])

    index = pd.read_csv(resolve(dcfg["paths"]["index_csv"]), dtype={"her2": str})
    root = resolve(dcfg["paths"]["raw_root"])
    ds = PairedBCIDataset(index, root, args.split, dcfg, train=False)
    sub = ds.df if args.limit is None else ds.df.iloc[: args.limit]
    out_img = PROJECT_ROOT / "results" / "precomputed" / args.name / args.split
    out_img.mkdir(parents=True, exist_ok=True)
    res_dir = PROJECT_ROOT / "results" / args.name
    res_dir.mkdir(parents=True, exist_ok=True)

    # same-level control: for each pair, the real IHC of another pair with the same label
    rng = np.random.default_rng(cfg["seed"])
    control = {}
    for lvl, g in sub.groupby("her2"):
        names = g["name"].tolist()
        if len(names) < 2:
            continue
        shift = rng.permutation(len(names))
        for i, n in enumerate(names):
            j = shift[i] if shift[i] != i else (i + 1) % len(names)
            control[n] = g.iloc[j]["ihc_path"]

    dist = None if args.no_fid else DistributionMetrics(device=str(device))
    rows, fbuf, rbuf = [], [], []
    for i in tqdm(range(len(sub)), desc="eval", mininterval=10):
        item = ds[i]
        with torch.no_grad():
            fake_t = predict_tiled(G, item["he"][None].to(device), args.tile or None, overlap=args.overlap, amp=amp)[0]
        fake, real, he = to_image(fake_t), to_image(item["ihc"]), to_image(item["he"])
        Image.fromarray(fake).save(out_img / item["name"])
        row = {"name": item["name"], "her2": sub.iloc[i]["her2"], **per_pair_metrics(fake, real, he)}
        row.update(multiscale_ncc(he, real))
        if item["name"] in control:
            c = per_pair_metrics(load_rgb(root / control[item["name"]]), real, he)
            row.update({f"ctrl_{k}": v for k, v in c.items()})
        rows.append(row)
        if dist is not None:
            fbuf.append(fake); rbuf.append(real)
            if len(fbuf) == 16:
                dist.update(fbuf, rbuf); fbuf, rbuf = [], []
    if dist is not None and fbuf:
        dist.update(fbuf, rbuf)

    df = pd.DataFrame(rows).merge(sub[["name", "he_path", "ihc_path"]], on="name")
    df.to_csv(res_dir / f"per_image_{args.split}.csv", index=False)

    # "well-corresponding" subset: tissue-scale NCC above the 95th percentile of
    # mismatched pairs measured in Phase 1 (results/phase1/multiscale_ncc.csv)
    ms = pd.read_csv(PROJECT_ROOT / "results" / "phase1" / "multiscale_ncc.csv")
    thr = float(ms.loc[ms.kind == "mismatched", "ncc_s32"].quantile(0.95))
    good = df[df["ncc_s32"] > thr]
    ctrl_cols = [c for c in df.columns if c.startswith("ctrl_")]
    ctrl = df[ctrl_cols].rename(columns=lambda c: c[len("ctrl_"):]).dropna()

    summary = {"n": len(df), "ckpt": str(args.ckpt), "epoch": ck.get("epoch"), "tile": args.tile, "overlap": args.overlap,
               "model": summarise(df), "control_same_level_real_ihc": summarise(ctrl),
               "well_corresponding_threshold_ncc_s32": round(thr, 4), "n_well_corresponding": len(good),
               "model_well_corresponding": summarise(good) if len(good) > 2 else None,
               "per_level_dab_block_mae": df.groupby("her2")["dab_block_mae"].mean().round(4).to_dict()}
    if dist is not None:
        summary["distribution"] = {k: round(v, 5) for k, v in dist.compute().items()}
    with open(res_dir / f"summary_{args.split}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    ranked = df.dropna(subset=["dab_block_mae"]).sort_values("dab_block_mae")
    grid(ranked.head(6), out_img, root, res_dir / f"grid_best_{args.split}.jpg", "Lowest block DAB error (successes)")
    grid(ranked.tail(6).iloc[::-1], out_img, root, res_dir / f"grid_worst_{args.split}.jpg", "Highest block DAB error (failures)")


if __name__ == "__main__":
    main()
