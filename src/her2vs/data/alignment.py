"""Measure misalignment between H&E and IHC of a pair.

Both stains contain haematoxylin, so the H channel (colour deconvolution) is
compared. For each tile, phase correlation gives the translation that best
aligns the two H channels, and normalised cross-correlation (NCC) is reported
before and after applying that shift. A large shift or a low NCC after
shifting means the tissue differs between the adjacent sections, not only
by a translation.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.registration import phase_cross_correlation

from .stain import haematoxylin, tissue_mask


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def _shift(img: np.ndarray, dy: int, dx: int) -> tuple[slice, slice, slice, slice]:
    """Slices giving the overlapping region of img and img shifted by (dy, dx)."""
    h, w = img.shape
    ys = slice(max(dy, 0), h + min(dy, 0))
    xs = slice(max(dx, 0), w + min(dx, 0))
    yt = slice(max(-dy, 0), h + min(-dy, 0))
    xt = slice(max(-dx, 0), w + min(-dx, 0))
    return ys, xs, yt, xt


def pair_alignment(he: np.ndarray, ihc: np.ndarray, tile: int = 256, blur: float = 2.0, min_tissue: float = 0.5) -> list[dict]:
    """Per-tile alignment stats for one pair (uint8 RGB arrays of same shape)."""
    h_he = gaussian_filter(haematoxylin(he), blur)
    h_ihc = gaussian_filter(haematoxylin(ihc), blur)
    mask = tissue_mask(he)  # IHC counterstain is too pale for a saturation mask
    out = []
    H, W = h_he.shape
    for y in range(0, H - tile + 1, tile):
        for x in range(0, W - tile + 1, tile):
            m = mask[y : y + tile, x : x + tile]
            if m.mean() < min_tissue:
                continue
            a = h_he[y : y + tile, x : x + tile]
            b = h_ihc[y : y + tile, x : x + tile]
            shift, _, _ = phase_cross_correlation(a, b, normalization=None)
            dy, dx = int(round(shift[0])), int(round(shift[1]))
            ys, xs, yt, xt = _shift(a, dy, dx)
            out.append(
                {
                    "y": y,
                    "x": x,
                    "dy": dy,
                    "dx": dx,
                    "shift_px": float(np.hypot(dy, dx)),
                    "ncc_raw": ncc(a, b),
                    "ncc_shifted": ncc(a[ys, xs], b[yt, xt]),
                }
            )
    return out


def multiscale_ncc(he: np.ndarray, ihc: np.ndarray, sigmas=(2, 8, 32), down: int | None = None) -> dict:
    """Whole-image NCC of the haematoxylin channels after Gaussian blur.

    sigmas are in full-resolution pixels. Small sigma = nuclear scale,
    large sigma = tissue-layout scale. Compare against mismatched pairs to
    know what "no correspondence" looks like.
    sigmas are given in native 1024-px BCI pixels and scaled for smaller
    images (512 px light copy), so the Phase 1 thresholds still apply.
    """
    f = he.shape[0] / 1024
    down = down or max(1, round(4 * f))
    a = haematoxylin(he)[::down, ::down]
    b = haematoxylin(ihc)[::down, ::down]
    return {f"ncc_s{s}": ncc(gaussian_filter(a, s * f / down), gaussian_filter(b, s * f / down)) for s in sigmas}
