"""Stain-space utilities (colour deconvolution, tissue mask).

H&E and HER2 IHC share the haematoxylin (H) counterstain, which makes the H
channel the natural common ground for measuring alignment between a pair.
The DAB channel of the IHC carries the HER2 signal.
"""
from __future__ import annotations

import numpy as np
from skimage.color import hed2rgb, rgb2hed


def to_float(img: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 -> float32 in [0, 1]."""
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return img.astype(np.float32)


def hed(img: np.ndarray) -> np.ndarray:
    """RGB -> HED optical densities (Ruifrok & Johnston), HxWx3 float."""
    return rgb2hed(to_float(img)).astype(np.float32)


def haematoxylin(img: np.ndarray) -> np.ndarray:
    return hed(img)[..., 0]


def dab(img: np.ndarray) -> np.ndarray:
    return hed(img)[..., 2]


def tissue_mask(img: np.ndarray, sat_thresh: float = 0.07, bright_thresh: float = 0.92) -> np.ndarray:
    """Boolean mask of tissue pixels: not white background.

    Background in brightfield slides is bright and unsaturated.
    """
    x = to_float(img)
    mx, mn = x.max(-1), x.min(-1)
    sat = (mx - mn) / (mx + 1e-6)
    return (sat > sat_thresh) | (mx < bright_thresh)


def hed_jitter(img: np.ndarray, rng: np.random.Generator, sigma_scale: float, sigma_shift: float) -> np.ndarray:
    """Stain augmentation in HED space (Tellez et al. 2018). Returns uint8 RGB."""
    h = hed(img)
    alpha = rng.normal(1.0, sigma_scale, size=3).astype(np.float32)
    beta = rng.normal(0.0, sigma_shift, size=3).astype(np.float32)
    out = hed2rgb(h * alpha + beta)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)
