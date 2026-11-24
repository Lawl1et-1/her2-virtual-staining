"""Losses for the Pyramid Pix2Pix baseline.

Pyramid loss (Liu et al., BCI, CVPRW 2022): L1 between generated and real IHC
at several scales of a Gaussian pyramid (3x3 kernel, sigma 1, then /2). The
blurred, downsampled scales tolerate small misalignments that a full-resolution
L1 penalises, so the generator is pushed less towards blur.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gauss_kernel(size: int = 3, sigma: float = 1.0) -> torch.Tensor:
    ax = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-(ax**2) / (2 * sigma**2))
    k = torch.outer(g, g)
    return (k / k.sum()).view(1, 1, size, size).repeat(3, 1, 1, 1)


class PyramidL1(nn.Module):
    def __init__(self, scales: list[int], size: int = 3, sigma: float = 1.0):
        """scales: pyramid levels to use, 0 = full resolution. BCI default L1..L4 = [0, 1, 2, 3]."""
        super().__init__()
        self.scales = sorted(scales)
        self.register_buffer("kernel", _gauss_kernel(size, sigma))

    def _down(self, x: torch.Tensor) -> torch.Tensor:
        x = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), self.kernel.to(x.dtype), groups=3)
        return F.avg_pool2d(x, 2)

    def forward(self, fake: torch.Tensor, real: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
        total, parts = fake.new_zeros(()), []
        for s in range(max(self.scales) + 1):
            if s > 0:
                fake, real = self._down(fake), self._down(real)
            if s in self.scales:
                l = F.l1_loss(fake, real)
                total = total + l
                parts.append(float(l.detach()))
        return total, parts


class GANLoss(nn.Module):
    """Vanilla (BCE) or LSGAN loss on PatchGAN logits."""

    def __init__(self, mode: str = "vanilla"):
        super().__init__()
        self.mode = mode
        self.loss = nn.BCEWithLogitsLoss() if mode == "vanilla" else nn.MSELoss()

    def forward(self, pred: torch.Tensor, is_real: bool) -> torch.Tensor:
        target = torch.ones_like(pred) if is_real else torch.zeros_like(pred)
        return self.loss(pred, target)
