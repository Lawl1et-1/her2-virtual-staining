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

    def set_epoch(self, epoch: int) -> None:
        """Makes augmentation reproducible yet different per epoch."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.df)

    def _rng(self, idx: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, self.epoch, idx])

    def _crop(self, he: np.ndarray, ihc: np.ndarray, rng: np.random.Generator):
        size = self.cfg["patch"]["train_size"]
        h, w = he.shape[:2]
        if size >= min(h, w):
            return he, ihc
        best = None
        for _ in range(self.cfg["patch"]["max_crop_tries"]):
            y = int(rng.integers(0, h - size + 1))
            x = int(rng.integers(0, w - size + 1))
            frac = tissue_mask(he[y : y + size : 4, x : x + size : 4]).mean()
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
        if self.train:
            rng = self._rng(idx)
            he, ihc = self._crop(he, ihc, rng)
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
            "name": row["name"],
        }
