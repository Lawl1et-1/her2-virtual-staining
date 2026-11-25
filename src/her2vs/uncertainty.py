"""Uncertainty maps from MC Dropout, test-time augmentation (TTA) and, optionally, an ensemble.

For one H&E image the generator is run S times:
    S = n_members x len(tta) x mc_samples
- MC Dropout: dropout layers stay active (model otherwise in eval mode).
- TTA: dihedral transforms of the input, output transformed back.
- Ensemble: several checkpoints (only if trained; config flag in asp_*.yaml).

Outputs per image:
- prediction: deterministic output of member 0 (dropout off, no TTA). This is
  the image that is evaluated and shown, so the error and the uncertainty
  refer to the same prediction.
- unc_dab: per-pixel std of the DAB optical density across samples (HER2 signal)
- unc_rgb: per-pixel std of RGB, averaged over channels
Both are pooled to 256x256 (4x4 mean) to keep files small, and to 16x16
blocks (64 px), the unit used by the block DAB error.

Usage:
    python -m her2vs.uncertainty --ckpt checkpoints/asp_seed42/G_final.pt --name asp --split test
    python -m her2vs.uncertainty --ckpt a.pt b.pt c.pt --name asp_ensemble   # ensemble
"""
from __future__ import annotations

import argparse
import os
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from her2vs.data.dataset import PairedBCIDataset, to_image
from her2vs.data.stain import dab
from her2vs.eval.metrics import block_reduce_mean, scaled
from her2vs.inference import predict_tiled
from her2vs.train_pix2pix import build_generator, use_amp
from her2vs.utils import PROJECT_ROOT, deep_update, load_config, resolve


def tta_apply(x: torch.Tensor, k: int) -> torch.Tensor:
    """Dihedral transform k in [0, 8) on NCHW tensors (k%4 rotations, k>=4 adds a horizontal flip)."""
    x = torch.rot90(x, k % 4, dims=(-2, -1))
    return torch.flip(x, dims=(-1,)) if k >= 4 else x


def tta_invert(x: torch.Tensor, k: int) -> torch.Tensor:
    if k >= 4:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, -(k % 4), dims=(-2, -1))


def set_mc_dropout(G: nn.Module, on: bool) -> int:
    """Eval mode everywhere, dropout layers in train mode if `on`. Returns #dropout layers."""
    G.eval()
    n = 0
    for m in G.modules():
        if isinstance(m, nn.Dropout):
            m.train(on)
            n += 1
    return n


def load_generators(paths: list[str], device) -> tuple[list[nn.Module], dict]:
    gens, cfg = [], None
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        G = build_generator(ck["config"]["model"]).to(device)
        G.load_state_dict(ck["G"])
        gens.append(G)
        cfg = cfg or ck["config"]
    return gens, cfg


@torch.no_grad()
def sample_outputs(gens, he: torch.Tensor, tta: list[int], mc_samples: int, amp: bool, batch: int = 4,
                   tile: int | None = None, overlap: float = 0.5) -> torch.Tensor:
    """Returns S x 3 x H x W samples in [-1, 1] (float32, on CPU)."""
    outs = []
    for G in gens:
        n_drop = set_mc_dropout(G, on=mc_samples > 1)
        reps = mc_samples if n_drop > 0 else 1
        jobs = [k for k in tta for _ in range(reps)]
        for i in range(0, len(jobs), batch):
            ks = jobs[i : i + batch]
            x = torch.cat([tta_apply(he, k) for k in ks], 0)
            y = predict_tiled(G, x, tile, overlap=overlap, amp=amp)
            outs += [tta_invert(y[j : j + 1], k) for j, k in enumerate(ks)]
        set_mc_dropout(G, on=False)
    return torch.cat(outs, 0).cpu()


def uncertainty_maps(samples: torch.Tensor) -> dict:
    imgs = [to_image(s) for s in samples]
    dabs = np.stack([dab(im) for im in imgs])  # S x H x W
    rgb = np.stack(imgs).astype(np.float32) / 255.0
    unc_dab = dabs.std(0)
    unc_rgb = rgb.std(0).mean(-1)
    H = unc_dab.shape[0]
    p = max(1, H // 256)              # 256x256 maps whatever the input size
    blk = max(1, round(scaled(64, H)))  # same physical block as the DAB error (16x16 grid)
    return {
        "unc_dab_256": block_reduce_mean(unc_dab, p).astype(np.float16),
        "unc_rgb_256": block_reduce_mean(unc_rgb, p).astype(np.float16),
        "unc_dab_block": block_reduce_mean(unc_dab, blk).astype(np.float32),
        "unc_rgb_block": block_reduce_mean(unc_rgb, blk).astype(np.float32),
        "mean_dab_256": block_reduce_mean(dabs.mean(0), p).astype(np.float16),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help="one checkpoint, or several for an ensemble")
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--mc-samples", type=int, default=None)
    ap.add_argument("--tta", type=int, nargs="*", default=None, help="dihedral ids, e.g. 0 4")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tile", type=int, default=0, help="same meaning as in evaluate_translation; use the same value")
    ap.add_argument("--overlap", type=float, default=0.5, help="same meaning as in evaluate_translation")
    ap.add_argument("--resume", action="store_true",
                    help="skip images whose map already exists (Kaggle: continue in the next session). "
                         "Only use with the same checkpoint and settings")
    args = ap.parse_args()

    device = torch.device(os.environ.get("HER2VS_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    gens, cfg = load_generators(args.ckpt, device)
    ucfg = cfg.get("uncertainty", {})
    mc = args.mc_samples if args.mc_samples is not None else ucfg.get("mc_samples", 8)
    tta = args.tta if args.tta is not None else ucfg.get("tta", [0, 4])
    amp = use_amp(cfg["train"].get("amp", "auto"), device)
    dcfg = deep_update(load_config(cfg["data_config"]), cfg.get("data_overrides"))
    if os.environ.get("HER2VS_RAW_ROOT"):  # Kaggle/Colab dataset location wins over the config
        dcfg["paths"]["raw_root"] = os.environ["HER2VS_RAW_ROOT"]
    index = pd.read_csv(resolve(dcfg["paths"]["index_csv"]), dtype={"her2": str})
    ds = PairedBCIDataset(index, resolve(dcfg["paths"]["raw_root"]), args.split, dcfg, train=False)
    n = len(ds) if args.limit is None else min(args.limit, len(ds))

    out_dir = PROJECT_ROOT / "results" / "precomputed" / args.name / f"{args.split}_uncertainty"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"ckpts": args.ckpt, "tile": args.tile, "overlap": args.overlap, "mc_samples": mc, "tta": tta, "n_members": len(gens),
            "samples_per_image": len(gens) * len(tta) * (mc if mc > 1 else 1)}
    t0 = time.time()
    for i in tqdm(range(n), desc="uncertainty", mininterval=10):
        dst = out_dir / (ds.df.iloc[i]["name"].rsplit(".", 1)[0] + ".npz")
        if args.resume and dst.exists() and dst.stat().st_size > 0:
            continue
        item = ds[i]
        samples = sample_outputs(gens, item["he"][None].to(device), tta, mc, amp, tile=args.tile or None, overlap=args.overlap)
        np.savez_compressed(dst, **uncertainty_maps(samples))
    meta["sec_per_image"] = round((time.time() - t0) / max(n, 1), 3)
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(meta)


if __name__ == "__main__":
    main()
