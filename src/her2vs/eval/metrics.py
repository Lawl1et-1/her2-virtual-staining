"""Image-translation metrics.

Pixel metrics (PSNR, SSIM) are reported for comparison with published BCI
numbers, but on BCI they mostly measure misalignment between adjacent
sections (see PHASE1_REPORT.md). The metrics we rely on are:
- KID / FID: distribution-level realism, insensitive to alignment.
- Block DAB error: |DAB_fake - DAB_real| averaged in 64x64 blocks after blur,
  on tissue only. DAB (brown) is the HER2 signal, and blocks + blur tolerate
  cell-level misalignment.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from her2vs.data.stain import dab, tissue_mask


def psnr(fake: np.ndarray, real: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(real, fake, data_range=255))


def ssim(fake: np.ndarray, real: np.ndarray) -> float:
    return float(structural_similarity(real, fake, channel_axis=-1, data_range=255))


REF_SIZE = 1024  # BCI native size (~0.46 um/px). Block sizes and blurs are defined at this size.


def scaled(v: float, size: int) -> float:
    """Convert a length given in native 1024-px BCI pixels to pixels of an image of side `size`
    (e.g. the 512 px light copy), so metrics keep the same physical scale."""
    return v * size / REF_SIZE


def block_reduce_mean(x: np.ndarray, block: int) -> np.ndarray:
    h, w = (x.shape[0] // block) * block, (x.shape[1] // block) * block
    return x[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))


def dab_maps(fake: np.ndarray, real: np.ndarray, blur: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    return gaussian_filter(dab(fake), blur), gaussian_filter(dab(real), blur)


def block_dab_error(fake: np.ndarray, real: np.ndarray, he: np.ndarray, block: int | None = None,
                    blur: float | None = None, min_tissue: float = 0.5) -> dict:
    """Per-block DAB error on tissue blocks (tissue from the H&E input).

    Defaults: 64 px blocks and blur 4 at 1024 px, scaled with the image size
    (32 px / 2 on the 512 px copy), so the grid is always 16x16 for full images.

    Returns the block error grid (NaN on non-tissue blocks), its mean, and the
    image-level mean DAB of fake and real (a proxy for overall HER2 intensity).
    """
    block = block or max(1, round(scaled(64, fake.shape[0])))
    blur = blur if blur is not None else scaled(4.0, fake.shape[0])
    df, dr = dab_maps(fake, real, blur)
    tissue = block_reduce_mean(tissue_mask(he).astype(np.float32), block) >= min_tissue
    err = block_reduce_mean(np.abs(df - dr), block)
    err[~tissue] = np.nan
    m = tissue_mask(he)
    return {
        "block_err": err,
        "dab_block_mae": float(np.nanmean(err)) if tissue.any() else float("nan"),
        "dab_mean_fake": float(df[m].mean()) if m.any() else float("nan"),
        "dab_mean_real": float(dr[m].mean()) if m.any() else float("nan"),
    }


class DistributionMetrics:
    """KID and FID with torchmetrics (Inception-v3 features, ImageNet weights).

    Images are resized to 299 by the metric. KID is the primary number: it is
    unbiased for small sample sizes (~1000 test images); FID is biased upward
    at this N and is reported only for comparison with the literature.
    """

    def __init__(self, device: str = "cuda", kid_subset: int = 100, fid: bool = True):
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance

        # fid=False: KID only (checkpoint selection on a few hundred val images, where FID is meaningless)
        self.fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device) if fid else None
        self.kid = KernelInceptionDistance(subset_size=kid_subset, normalize=False).to(device)
        self.device = device
        self.kid_subset = kid_subset
        self.n = 0

    @staticmethod
    def _to_uint8_tensor(imgs: list[np.ndarray]) -> torch.Tensor:
        return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()

    def update(self, fakes: list[np.ndarray], reals: list[np.ndarray]) -> None:
        self.n += len(fakes)
        f = self._to_uint8_tensor(fakes).to(self.device)
        r = self._to_uint8_tensor(reals).to(self.device)
        for m in (self.fid, self.kid):
            if m is None:
                continue
            m.update(r, real=True)
            m.update(f, real=False)

    def compute(self) -> dict:
        # KID needs subset_size < n; only matters for small debug runs
        self.kid.subset_size = min(self.kid_subset, self.n - 1)
        kid_mean, kid_std = self.kid.compute()
        out = {"kid": float(kid_mean), "kid_std": float(kid_std)}
        if self.fid is not None:
            out = {"fid": float(self.fid.compute()), **out}
        return out
