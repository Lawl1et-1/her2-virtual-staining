"""ASP: Adaptive Supervised PatchNCE (Li et al., MICCAI 2023, MIST paper).

Re-implemented from the authors' code (github.com/lifangda01/AdaptiveSupervisedPatchNCE,
models/cpt_model.py, models/asp_loss.py, experiments/mist_launcher.py).
Objective (FastCUT variant used by the authors for HER2):
    L_G = L_GAN(unconditional D)
        + 10 * PatchNCE(input H&E  -> generated IHC)        unpaired, content
        + 10 * ASP(real IHC -> generated IHC)               paired, adaptively weighted
        + 10 * GaussianPyramidL1(generated, real)           coarse-scale paired L1

ASP weighting ("lambda_linear"): plain supervised PatchNCE for the first part
of training, then per-patch weights shift towards relu(cos(q_i, k_i)), so
patch pairs that do not correspond (misaligned sections) count less.

Deviations from the authors' code (documented, deliberate):
- Generator downsampling is plain strided conv (no anti-aliasing), same class
  as the baseline so both models share inference and evaluation code.
- Dropout in the residual blocks, needed for MC Dropout uncertainty.
- 256 crops with batch 4 instead of 512 crops with batch 1 (same pixels/iter);
  negatives are drawn within each image, as in the original.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from .networks import ResnetGenerator

# --- encoder taps ------------------------------------------------------------


def nce_layer_ids(G: ResnetGenerator) -> list[int]:
    """Indices into G.model whose OUTPUT is used as a feature map.

    Equivalent of the authors' nce_layers '0,4,8,12,16' on CUT's layout:
    RGB (padded input), conv of downsample 1, conv of downsample 2,
    residual block 1, residual block 5.
    """
    mods = list(G.model)
    convs = [i for i, m in enumerate(mods) if isinstance(m, nn.Conv2d) and m.stride == (2, 2)]
    from .networks import ResnetBlock

    blocks = [i for i, m in enumerate(mods) if isinstance(m, ResnetBlock)]
    return [0, convs[0], convs[1], blocks[0], blocks[min(4, len(blocks) - 1)]]


def encode(G: ResnetGenerator, x: torch.Tensor, layer_ids: list[int]) -> list[torch.Tensor]:
    feats, last = [], max(layer_ids)
    for i, m in enumerate(G.model):
        x = m(x)
        if i in layer_ids:
            feats.append(x)
        if i == last:
            break
    return feats


class PatchSampleF(nn.Module):
    """Per-layer 2-layer MLP projection (256-d) on randomly sampled locations."""

    def __init__(self, in_channels: list[int], nc: int = 256):
        super().__init__()
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(c, nc), nn.ReLU(), nn.Linear(nc, nc)) for c in in_channels])
        for mlp in self.mlps:
            for m in mlp:
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0.0, 0.02)
                    nn.init.zeros_(m.bias)

    def forward(self, feats: list[torch.Tensor], num_patches: int, patch_ids: list[torch.Tensor] | None = None):
        out, ids_out = [], []
        for li, f in enumerate(feats):
            B, C, H, W = f.shape
            flat = f.permute(0, 2, 3, 1).reshape(B, H * W, C)
            if patch_ids is None:
                ids = torch.randperm(H * W, device=f.device)[: min(num_patches, H * W)]
            else:
                ids = patch_ids[li]
            x = self.mlps[li](flat[:, ids, :])  # B x P x nc
            out.append(F.normalize(x, dim=-1))
            ids_out.append(ids)
        return out, ids_out


# --- losses ------------------------------------------------------------------


def asp_weight_p(epoch1: int, n_epochs: int, n_epochs_decay: int) -> float:
    """'lambda' scheduler from asp_loss.py: weight of the uniform term."""
    total = n_epochs + n_epochs_decay
    t = (epoch1 - 1) / total
    k = 1 - n_epochs_decay / total
    m = 1 / (1 - k)
    return m - m * t if t >= k else 1.0


class PatchNCELoss(nn.Module):
    def __init__(self, tau: float = 0.07):
        super().__init__()
        self.tau = tau

    def forward(self, q: torch.Tensor, k: torch.Tensor, p_uniform: float | None = None) -> torch.Tensor:
        """q, k: B x P x C unit vectors (k is the target/key side, no gradient).

        p_uniform=None: plain PatchNCE. Otherwise ASP 'linear' lookup:
        w_i = p + (1 - p) * relu(cos_i), normalised to mean 1.
        """
        k = k.detach()
        B, P, _ = q.shape
        l_pos = (q * k).sum(-1, keepdim=True)  # B x P x 1
        l_neg = torch.bmm(q, k.transpose(1, 2))  # B x P x P
        eye = torch.eye(P, device=q.device, dtype=torch.bool)[None]
        l_neg = l_neg.masked_fill(eye, -10.0)
        logits = torch.cat([l_pos, l_neg], -1).reshape(B * P, P + 1) / self.tau
        loss = F.cross_entropy(logits, torch.zeros(B * P, dtype=torch.long, device=q.device), reduction="none")
        if p_uniform is not None and p_uniform < 1.0:
            w1 = torch.relu(l_pos.detach().reshape(-1))
            w = p_uniform + (1 - p_uniform) * w1
            loss = loss * (w / w.sum() * len(w))
        return loss.mean()


class GaussPyramidL1(nn.Module):
    """L1 between Gaussian pyramids (authors: num_high=5, weights favour coarse levels)."""

    def __init__(self, weights=(0.015625, 0.03125, 0.0625, 0.125, 0.25, 1.0)):
        super().__init__()
        self.weights = list(weights)  # index 0 = full resolution, last = coarsest
        k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
        k = torch.outer(k, k)
        self.register_buffer("kernel", (k / k.sum()).view(1, 1, 5, 5).repeat(3, 1, 1, 1))

    def _blur(self, x):
        return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), self.kernel.to(x.dtype), groups=3)

    def forward(self, fake, real):
        losses = []
        for i, w in enumerate(self.weights):
            if i < len(self.weights) - 1:
                fb, rb = self._blur(fake), self._blur(real)
                losses.append(w * F.l1_loss(fb, rb))
                fake, real = fb[..., ::2, ::2], rb[..., ::2, ::2]
            else:
                losses.append(w * F.l1_loss(fake, real))
        return torch.stack(losses).mean()


class UnconditionalD(nn.Module):
    """PatchGAN on the IHC image only (as in ASP/CUT), spectral norm, instance norm."""

    def __init__(self, ndf: int = 32, n_layers: int = 5):
        super().__init__()
        sn = spectral_norm
        layers: list[nn.Module] = [sn(nn.Conv2d(3, ndf, 4, 2, 1)), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers):
            prev, mult = mult, min(2**n, 8)
            layers += [sn(nn.Conv2d(ndf * prev, ndf * mult, 4, 2, 1)), nn.InstanceNorm2d(ndf * mult), nn.LeakyReLU(0.2, True)]
        prev, mult = mult, min(2**n_layers, 8)
        layers += [sn(nn.Conv2d(ndf * prev, ndf * mult, 4, 1, 1)), nn.InstanceNorm2d(ndf * mult), nn.LeakyReLU(0.2, True)]
        layers += [sn(nn.Conv2d(ndf * mult, 1, 4, 1, 1))]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def feature_channels(G: ResnetGenerator, layer_ids: list[int], device) -> list[int]:
    with torch.no_grad():
        feats = encode(G, torch.zeros(1, 3, 64, 64, device=device), layer_ids)
    return [f.shape[1] for f in feats]


def nce_loss(G, Fnet, crit, src, tgt, layer_ids, num_patches, p_uniform=None, feat_q=None) -> torch.Tensor:
    """Authors' calculate_NCE_loss: keys from src, queries from tgt, same locations.

    feat_q: precomputed encoder features of tgt. The authors encode the generated
    image once per loss; encoding it once and reusing it for both PatchNCE and
    ASP gives the same objective (only dropout masks differ) at ~1/3 less cost.
    """
    with torch.no_grad():  # keys are detached in the loss anyway; saves memory
        feat_k = encode(G, src, layer_ids)
    if feat_q is None:
        feat_q = encode(G, tgt, layer_ids)
    k_pool, ids = Fnet(feat_k, num_patches)
    q_pool, _ = Fnet(feat_q, num_patches, ids)
    return torch.stack([crit(q, k, p_uniform) for q, k in zip(q_pool, k_pool)]).mean()
