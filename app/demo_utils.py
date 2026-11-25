"""Pure functions used by the demo (kept apart from Streamlit so they can be tested)."""
from __future__ import annotations

import base64
import io

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from her2vs.data.stain import tissue_mask


def colormap(x: np.ndarray, vmax: float, name: str = "magma") -> np.ndarray:
    """Float map -> HxWx3 uint8 using a matplotlib colormap, values clipped to [0, vmax]."""
    from matplotlib import colormaps
    v = np.clip(x / max(vmax, 1e-8), 0, 1)
    return (colormaps[name](v)[..., :3] * 255).astype(np.uint8)


def upsample(m: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(m.astype(np.float32)).resize((shape[1], shape[0]), Image.BILINEAR))


def overlay(base: np.ndarray, unc: np.ndarray, alpha: float, vmax: float, tissue: np.ndarray | None = None) -> np.ndarray:
    """Blend the uncertainty heatmap over `base`; background (non-tissue) is left untouched."""
    heat = colormap(upsample(unc, base.shape[:2]), vmax).astype(np.float32)
    a = np.full(base.shape[:2], alpha, np.float32)
    if tissue is not None:
        a *= tissue.astype(np.float32)
    out = base.astype(np.float32) * (1 - a[..., None]) + heat * a[..., None]
    return out.clip(0, 255).astype(np.uint8)


def recheck_blocks(unc_block: np.ndarray, he: np.ndarray, threshold: float, min_tissue: float = 0.5) -> list[tuple[int, int]]:
    """(row, col) of the blocks whose uncertainty exceeds the threshold, on tissue only."""
    n = unc_block.shape[0]
    b = he.shape[0] // n
    t = tissue_mask(he).astype(np.float32)
    t = t[: n * b, : n * b].reshape(n, b, n, b).mean((1, 3))
    rr, cc = np.nonzero((unc_block > threshold) & (t >= min_tissue))
    return list(zip(rr.tolist(), cc.tolist()))


def draw_blocks(img: np.ndarray, blocks: list[tuple[int, int]], n: int, color=(0, 200, 255), width: int = 4) -> np.ndarray:
    im = Image.fromarray(img).copy()
    d = ImageDraw.Draw(im)
    b = img.shape[0] // n
    for r, c in blocks:
        d.rectangle([c * b, r * b, (c + 1) * b - 1, (r + 1) * b - 1], outline=color, width=width)
    return np.asarray(im)


def to_data_uri(img: np.ndarray, size: int = 768) -> str:
    im = Image.fromarray(img)
    if max(im.size) > size:
        im = im.resize((size, size * im.size[1] // im.size[0]), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def slider_html(left: np.ndarray, right: np.ndarray, left_label: str, right_label: str, size: int = 640) -> str:
    """Before/after comparison: drag the range input to reveal the right image (no extra dependency)."""
    l, r = to_data_uri(left), to_data_uri(right)
    return f"""
<div style="position:relative;width:{size}px;max-width:100%;aspect-ratio:1;user-select:none;font-family:sans-serif">
  <img src="{r}" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover">
  <div id="clip" style="position:absolute;inset:0;overflow:hidden;width:50%">
    <img src="{l}" style="position:absolute;top:0;left:0;height:100%;width:{size}px;max-width:none;object-fit:cover" id="limg">
  </div>
  <div id="bar" style="position:absolute;top:0;bottom:0;left:50%;width:3px;background:#fff;box-shadow:0 0 4px #000"></div>
  <span style="position:absolute;left:8px;top:8px;background:#000a;color:#fff;padding:2px 6px;border-radius:4px;font-size:13px">{left_label}</span>
  <span style="position:absolute;right:8px;top:8px;background:#000a;color:#fff;padding:2px 6px;border-radius:4px;font-size:13px">{right_label}</span>
  <input type="range" min="0" max="100" value="50" aria-label="comparison position"
         style="position:absolute;bottom:8px;left:5%;width:90%"
         oninput="document.getElementById('clip').style.width=this.value+'%';document.getElementById('bar').style.left=this.value+'%'">
</div>
<script>
  const w = document.getElementById('clip').parentElement.clientWidth;
  document.getElementById('limg').style.width = w + 'px';
</script>"""


CKPTS = {"asp": "checkpoints/asp_seed42", "asp_light": "checkpoints/asp_light_seed42",
         "pyramidp2p": "checkpoints/pyramidp2p_local_seed42"}


def find_ckpt_in(root: Path, model: str) -> Path | None:
    """Generator weights: local training output, or the copy shipped inside the Kaggle results zip.

    'asp_light' uses the checkpoint selected on val (G_best_val.pt, lowest val KID), the model
    evaluated on test; '<name>_final' uses the last epoch (G_final.pt)."""
    base, files = model, ["G_best_val.pt", "G_final.pt"]
    if model.endswith("_final"):
        base, files = model[: -len("_final")], ["G_final.pt"]
    if base.startswith("pyramidp2p"):
        files = ["G_final.pt"]  # the baseline's reported model is the last epoch
    rel = CKPTS.get(base, f"checkpoints/{base}_seed42")
    for f in files:
        for c in (root / rel / f, root / "results" / rel / f):
            if c.exists():
                return c
    return None


def match_size(img: np.ndarray | None, ref: np.ndarray) -> np.ndarray | None:
    """Resize a full-size BCI image to the generated image's size (models trained on the 512 px light copy)."""
    if img is None or img.shape[:2] == ref.shape[:2]:
        return img
    return np.asarray(Image.fromarray(img).resize(ref.shape[1::-1], Image.LANCZOS))
