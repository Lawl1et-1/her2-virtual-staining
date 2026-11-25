"""Tiled inference at the training crop size.

Why: the generators use instance normalisation, whose statistics depend on
the input size and content. Measured on the baseline (epoch 18), the same
region generated from a full 1024 input had ~3x less DAB than when generated
from a 256 crop, the size the model was trained on. So inference runs on
overlapping tiles of the training size, blended with a 2D Hann window to
avoid seams (each tile has its own normalisation statistics).
"""
from __future__ import annotations

import torch


def _positions(size: int, tile: int, stride: int) -> list[int]:
    if size <= tile:
        return [0]
    pos = list(range(0, size - tile + 1, stride))
    if pos[-1] != size - tile:
        pos.append(size - tile)
    return pos


def _window(tile: int, device, dtype) -> torch.Tensor:
    w = torch.hann_window(tile, periodic=False, device=device, dtype=dtype)
    w = w * 0.98 + 0.02  # keep border weights > 0 so image edges are covered
    return torch.outer(w, w)[None, None]


def predict_tiled(G, x: torch.Tensor, tile: int | None, overlap: float = 0.5, batch: int = 8,
                  amp: bool = False) -> torch.Tensor:
    """x: N x 3 x H x W in [-1, 1]. Returns N x 3 x H x W (float32).

    tile=None or tile >= H, W: single full-image pass.
    overlap: fraction of the tile shared by neighbours (0.5 -> 1024 image in 7x7 tiles of 256; chosen on val: 0.25 left visible seams, val KID 0.189 vs 0.139).
    """
    N, _, H, W = x.shape
    if tile is None or (tile >= H and tile >= W):
        with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=amp):
            return G(x).float()
    stride = max(1, int(round(tile * (1 - overlap))))
    ys, xs = _positions(H, tile, stride), _positions(W, tile, stride)
    win = _window(tile, x.device, torch.float32)
    out = torch.zeros(N, 3, H, W, device=x.device)
    norm = torch.zeros(1, 1, H, W, device=x.device)
    coords = [(y, xx) for y in ys for xx in xs]
    for n in range(N):
        for i in range(0, len(coords), batch):
            cs = coords[i : i + batch]
            tiles = torch.cat([x[n : n + 1, :, y : y + tile, xx : xx + tile] for y, xx in cs], 0)
            with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=amp):
                y_t = G(tiles).float()
            for (y, xx), t in zip(cs, y_t):
                out[n, :, y : y + tile, xx : xx + tile] += t * win[0]
                if n == 0:
                    norm[..., y : y + tile, xx : xx + tile] += win
    return out / norm
