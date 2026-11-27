"""PyTorch datasets for paired H&E/IHC images.

Train: random tissue-rich crop (same window in both images), random dihedral
transform (same for both), stain jitter on H&E only.
Eval: full image, no augmentation.

Crops are taken on the fly from the 1024x1024 images instead of being written
to disk as patches: this gives a different crop every epoch (more augmentation)
and costs no extra disk space on Kaggle/Colab.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .stain import hed_jitter, tissue_mask


def load_rgb(path: str | Path) -> np.ndarray:
    """Load an RGB image. If `path` (from the index, .png) does not exist, the
    .jpg with the same stem is used: that is the light copy made by
    data/make_light_copy.py, so one index serves both copies."""
    path = Path(path)
    if not path.exists() and path.suffix.lower() == ".png" and path.with_suffix(".jpg").exists():
        path = path.with_suffix(".jpg")
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def dihedral(img: np.ndarray, k: int) -> np.ndarray:
    """Element k in [0, 8) of the dihedral group D4: k%4 rotations, k>=4 adds a flip."""
    out = np.rot90(img, k % 4, axes=(0, 1))
    if k >= 4:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def to_tensor(img: np.ndarray, mean, std) -> torch.Tensor:
    t = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float() / 255.0
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (t - m) / s


def to_image(t: torch.Tensor, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)) -> np.ndarray:
    """Inverse of to_tensor, for visualisation. CxHxW tensor -> HxWx3 uint8."""
    m = torch.tensor(mean, device=t.device).view(3, 1, 1)
    s = torch.tensor(std, device=t.device).view(3, 1, 1)
    x = (t.detach() * s + m).clamp(0, 1)
    return (x.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


class PairedBCIDataset(Dataset):
    def __init__(self, index: pd.DataFrame, root: str | Path, split: str, cfg: dict, train: bool, seed: int = 0):
        self.df = index[index["split"] == split].reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(f"No samples for split '{split}'")
        self.root = Path(root)
        self.cfg = cfg
        self.train = train
        self.seed = seed
        self.epoch = 0
        # Phase 3b candidate a: per-pair affine registration (her2vs.data.registration).
        # Pairs that pass the check get their IHC warped onto the H&E and paired_ok = 1;
        # the others are left as they are with paired_ok = 0 (the trainer can then skip
        # the pixel losses for them). Off unless cfg["registration"]["enabled"].
        self.reg = self._load_registration(cfg.get("registration") or {}) if train else None

    @staticmethod
    def _load_registration(rcfg: dict) -> dict | None:
        """name -> 2x3 warp at native resolution (warp the IHC) or None (use the pair as it is).
        Pairs not in the dict fail the check: paired_ok = 0. Rule fixed before training
        (see PHASE3B_PLAN.md): warp a pair when it beats the registered mismatched control
        AND the warp raises its cell-cluster NCC (sigma 8) by more than min_gain_s8; otherwise
        keep it unwarped when it beats the unregistered control; otherwise it fails."""
        if not rcfg.get("enabled"):
            return None
        import json
        from her2vs.utils import resolve
        pairs = pd.read_csv(resolve(rcfg["pairs_csv"]))
        summ = json.loads(resolve(rcfg["summary_json"]).read_text())
        reg_ok = pairs["ncc_s32_reg"] > summ["ncc_s32_reg"]["control_p95"]
        raw_ok = pairs["ncc_s32_raw"] > summ["ncc_s32_raw"]["control_p95"]
        gain = pairs["ncc_s8_reg"] - pairs["ncc_s8_raw"]
        use_warp = reg_ok & (gain > float(rcfg.get("min_gain_s8", 0.02)))
        use_raw = ~use_warp & raw_ok
        down = int(rcfg.get("down", 2))  # resolution the warps were fitted at (native / down)
        out = {}
        for name, w in zip(pairs.loc[use_warp, "name"], pairs.loc[use_warp, "warp"]):
            m = np.array(json.loads(w), np.float32)
            m[:, 2] *= down               # same transform at native resolution
            out[name] = m
        for name in pairs.loc[use_raw, "name"]:
            out[name] = None
        print(f"registration: {int(use_warp.sum())} pairs warped, {int(use_raw.sum())} used as they are, "
              f"{len(pairs) - len(out)} without paired losses (of {len(pairs)})", flush=True)
        return out

    @staticmethod
    def _warp_ihc(ihc: np.ndarray, warp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import cv2
        h, w = ihc.shape[:2]
        if w != 1024:  # light copy: warps are stored for native 1024 px images
            warp = warp.copy(); warp[:, 2] *= w / 1024
        flags = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
        out = cv2.warpAffine(ihc, warp, (w, h), flags=flags, borderValue=(255, 255, 255))
        valid = cv2.warpAffine(np.ones((h, w), np.uint8), warp, (w, h), flags=flags, borderValue=0) > 0
        return out, valid

    def set_epoch(self, epoch: int) -> None:
        """Makes augmentation reproducible yet different per epoch."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.df)

    def _rng(self, idx: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, self.epoch, idx])

    def _crop(self, he: np.ndarray, ihc: np.ndarray, rng: np.random.Generator, valid: np.ndarray | None = None):
        size = self.cfg["patch"]["train_size"]
        h, w = he.shape[:2]
        if size >= min(h, w):
            return he, ihc
        best = None
        for _ in range(self.cfg["patch"]["max_crop_tries"]):
            y = int(rng.integers(0, h - size + 1))
            x = int(rng.integers(0, w - size + 1))
            frac = tissue_mask(he[y : y + size : 4, x : x + size : 4]).mean()
            if valid is not None:  # registered pair: the crop must lie inside the warped IHC
                frac = frac if valid[y : y + size : 4, x : x + size : 4].mean() > 0.98 else -1.0
            if best is None or frac > best[0]:
                best = (frac, y, x)
            if frac >= self.cfg["patch"]["min_tissue_fraction"]:
                break
        _, y, x = best
        return he[y : y + size, x : x + size], ihc[y : y + size, x : x + size]

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        he = load_rgb(self.root / row["he_path"])
        ihc = load_rgb(self.root / row["ihc_path"])
        if he.shape != ihc.shape:
            raise ValueError(f"Shape mismatch for {row['name']}: {he.shape} vs {ihc.shape}")
        paired_ok = 1
        if self.train:
            rng = self._rng(idx)
            valid = None
            if self.reg is not None:
                paired_ok = int(row["name"] in self.reg)
                warp = self.reg.get(row["name"])
                if warp is not None:
                    ihc, valid = self._warp_ihc(ihc, warp)
            he, ihc = self._crop(he, ihc, rng, valid)
            aug = self.cfg["augment"]
            if aug["dihedral"]:
                k = int(rng.integers(0, 8))
                he, ihc = dihedral(he, k), dihedral(ihc, k)
            jit = aug["he_stain_jitter"]
            if jit["enabled"]:
                he = hed_jitter(he, rng, jit["sigma_scale"], jit["sigma_shift"])
            if aug["he_brightness"] > 0:
                f = 1.0 + rng.uniform(-aug["he_brightness"], aug["he_brightness"])
                he = np.clip(he.astype(np.float32) * f, 0, 255).astype(np.uint8)
        norm = self.cfg["normalize"]
        return {
            "he": to_tensor(he, norm["mean"], norm["std"]),
            "ihc": to_tensor(ihc, norm["mean"], norm["std"]),
            "label": int(row["label"]),
            "paired_ok": paired_ok,
            "name": row["name"],
        }
