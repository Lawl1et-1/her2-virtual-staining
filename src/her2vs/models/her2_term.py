"""Image-level HER2 terms for the generator (Phase 3b candidate b).

Phase 3 found that the generated stain does not carry the HER2 level (mean DAB is
flat across 0..3+). The pixel losses cannot fix this on their own, because the
target IHC does not line up with the input at cell level. These terms act on a
whole crop instead, which tolerates misalignment inside the crop:

- "dab": L1 between the tissue-masked mean DAB optical density of the generated
  crop and of the real IHC crop of the same pair. Real IHC DAB rises with the
  HER2 level (Phase 1: 0.016 -> 0.034 median), so matching it per crop pushes
  the amount of stain toward the right level without telling the generator
  where to put it. No classifier involved, so nothing to over-fit.
- "classifier": cross-entropy of a FROZEN crop-level HER2 classifier trained on
  real IHC, applied to the generated crop, against the slide label. The
  classifier used for the final evaluation must be a DIFFERENT model, otherwise
  the generator is trained to please the judge.

Both are differentiable in the generator output. The DAB conversion matches
skimage.color.rgb2hed (tested in tests/test_her2_term.py).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.color import hed_from_rgb

_LOG_ADJUST = float(np.log(1e-6))


def to_unit(x: torch.Tensor) -> torch.Tensor:
    """Generator space [-1, 1] -> [0, 1]."""
    return (x.float() * 0.5 + 0.5).clamp(0, 1)


def torch_hed(rgb01: torch.Tensor) -> torch.Tensor:
    """B x 3 x H x W RGB in [0, 1] -> B x 3 x H x W HED, same as skimage.color.rgb2hed."""
    m = torch.as_tensor(hed_from_rgb, dtype=torch.float32, device=rgb01.device)
    log_rgb = torch.log(rgb01.clamp_min(1e-6)) / _LOG_ADJUST          # B,3,H,W
    hed = torch.einsum("bchw,cd->bdhw", log_rgb, m)
    return hed.clamp_min(0)


def torch_dab(rgb01: torch.Tensor) -> torch.Tensor:
    return torch_hed(rgb01)[:, 2]


def soft_tissue_mask(he01: torch.Tensor, thresh: float = 0.07, sharp: float = 50.0) -> torch.Tensor:
    """Soft saturation mask of the H&E crop (same rule as data.stain.tissue_mask), B x H x W.
    The H&E input is lined up with the generated image by construction."""
    mx, mn = he01.max(1).values, he01.min(1).values
    sat = (mx - mn) / (mx + 1e-6)
    sat = F.avg_pool2d(sat[:, None], 9, 1, 4)[:, 0]
    return torch.sigmoid(sharp * (sat - thresh))


def masked_mean(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (v * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1.0)


class DABLevelTerm(nn.Module):
    """|mean DAB(fake) - mean DAB(real)| over the H&E tissue mask, per crop, averaged over the batch."""

    def forward(self, fake: torch.Tensor, real: torch.Tensor, he: torch.Tensor) -> tuple[torch.Tensor, dict]:
        w = soft_tissue_mask(to_unit(he)).detach()
        d_fake = masked_mean(torch_dab(to_unit(fake)), w)
        with torch.no_grad():
            d_real = masked_mean(torch_dab(to_unit(real)), w)
        loss = (d_fake - d_real).abs().mean()
        return loss, {"dab_fake": float(d_fake.mean()), "dab_real": float(d_real.mean())}


class ClassifierTerm(nn.Module):
    """Cross-entropy of a frozen HER2 classifier on the generated crop."""

    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def __init__(self, ckpt: str, device, input_size: int | None = None):
        super().__init__()
        from her2vs.classifier import build_model
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.net = build_model({**ck["config"]["model"], "pretrained": False})
        self.net.load_state_dict(ck["model"] if "model" in ck else ck["state_dict"])
        self.net.eval().to(device)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.size = input_size
        self.register_buffer("m", torch.tensor(self.MEAN).view(1, 3, 1, 1).to(device))
        self.register_buffer("s", torch.tensor(self.STD).view(1, 3, 1, 1).to(device))

    def forward(self, fake: torch.Tensor, label: torch.Tensor) -> tuple[torch.Tensor, dict]:
        x = to_unit(fake)
        if self.size and x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        logits = self.net((x - self.m) / self.s)
        loss = F.cross_entropy(logits, label)
        return loss, {"clf_acc": float((logits.argmax(1) == label).float().mean())}
