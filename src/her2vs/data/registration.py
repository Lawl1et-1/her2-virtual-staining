"""Registration check: how well can each H&E/IHC pair be lined up?

Phase 1 showed that a *local* translation (phase correlation per 256 px tile)
finds no consistent shift. This module asks the global question: does one
affine transform per pair (shift + rotation + small scale/shear, as expected
between adjacent sections) bring the two haematoxylin (H) channels into
correspondence, and at which scale (nuclei, cell clusters, tissue layout)?

Method, per pair, on 512 px images (native 1024 / 2):
1. H optical density of both stains (shared counterstain), Gaussian-blurred.
2. Translation by phase correlation on the tissue-layout scale (sigma 32 native px).
3. Affine refinement with OpenCV ECC, coarse (sigma 32) then finer (sigma 8),
   initialised with that translation. An affine with |scale - 1| > 0.15 or
   shear > 0.15 is rejected (not plausible between adjacent sections) and the
   translation is kept instead.
4. NCC of the H channels at sigma 2 / 8 / 32 native px, before and after the
   transform, over the overlap only.

The same procedure on MISMATCHED pairs (H&E of one image, IHC of another) gives
the control: registration also raises the NCC of unrelated images, so a pair is
called "well aligned" only if its registered NCC beats the 95th percentile of
the registered control, at the same scale.

    python -m her2vs.data.registration --workers 6
writes results/registration/{pairs.csv, control.csv, summary.json, *.png}.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from skimage.registration import phase_cross_correlation

from .stain import haematoxylin

SIGMAS = (2, 8, 32)          # native 1024 px units, as in Phase 1
DOWN = 2                     # work at 512 px
MAX_SCALE_DEV = 0.15
MAX_SHEAR = 0.15


def ncc_masked(a: np.ndarray, b: np.ndarray, m: np.ndarray | None = None) -> float:
    if m is not None:
        a, b = a[m], b[m]
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def h_channel(img: np.ndarray, down: int = DOWN) -> np.ndarray:
    if down > 1:
        img = cv2.resize(img, (img.shape[1] // down, img.shape[0] // down), interpolation=cv2.INTER_AREA)
    return haematoxylin(img).astype(np.float32)


def decompose(warp: np.ndarray) -> dict:
    """2x3 affine -> translation (native px), rotation (deg), mean scale, shear."""
    A = warp[:, :2].astype(np.float64)
    sx = float(np.hypot(A[0, 0], A[1, 0]))
    rot = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
    shear_num = A[0, 0] * A[0, 1] + A[1, 0] * A[1, 1]
    sy = float(np.linalg.det(A) / sx) if sx > 0 else float("nan")
    shear = float(shear_num / (sx * sx)) if sx > 0 else float("nan")
    return {"tx": float(warp[0, 2]) * DOWN, "ty": float(warp[1, 2]) * DOWN, "rot_deg": rot,
            "scale": (sx + sy) / 2, "shear": shear}


def plausible(warp: np.ndarray) -> bool:
    d = decompose(warp)
    return abs(d["scale"] - 1) <= MAX_SCALE_DEV and abs(d["shear"]) <= MAX_SHEAR


def _ecc(template: np.ndarray, moving: np.ndarray, warp: np.ndarray, iters: int = 100) -> tuple[np.ndarray, float]:
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5)
    w = warp.astype(np.float32).copy()
    cc, w = cv2.findTransformECC(template, moving, w, cv2.MOTION_AFFINE, crit, None, 1)
    return w, float(cc)


def warp_img(img: np.ndarray, warp: np.ndarray) -> np.ndarray:
    """Apply warp so that the result lines up with the template (ECC convention)."""
    h, w = img.shape[:2]
    return cv2.warpAffine(img, warp.astype(np.float32), (w, h),
                          flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderValue=np.nan)


def register_h(h_he: np.ndarray, h_ihc: np.ndarray) -> dict:
    """Register IHC H channel onto H&E H channel (both at working resolution)."""
    s32 = 32 / DOWN
    a32, b32 = gaussian_filter(h_he, s32), gaussian_filter(h_ihc, s32)
    shift, _, _ = phase_cross_correlation(a32, b32, normalization=None)
    # phase_cross_correlation: moving shifted by `shift` lines up with reference.
    # ECC inverse map: aligned(x) = moving(A x + t), so t = -shift (x, y order).
    w_t = np.array([[1, 0, -shift[1]], [0, 1, -shift[0]]], np.float32)
    method, w, cc = "translation", w_t, float("nan")
    try:
        w1, _ = _ecc(a32, b32, w_t)
        w2, cc = _ecc(gaussian_filter(h_he, 8 / DOWN), gaussian_filter(h_ihc, 8 / DOWN), w1)
        if plausible(w2):
            method, w = "affine", w2
        elif plausible(w1):
            method, w = "affine_coarse", w1
        else:
            method = "translation_affine_rejected"
    except cv2.error:
        method = "translation_ecc_failed"
    return {"warp": w, "method": method, "ecc_cc": cc}


def score(h_he: np.ndarray, h_ihc: np.ndarray, warp: np.ndarray | None) -> dict:
    out = {}
    for s in SIGMAS:
        a, b = gaussian_filter(h_he, s / DOWN), gaussian_filter(h_ihc, s / DOWN)
        if warp is None:
            out[f"ncc_s{s}"] = ncc_masked(a, b)
        else:
            bw = warp_img(b, warp)
            m = np.isfinite(bw)
            out[f"ncc_s{s}"] = ncc_masked(a, bw, m)
            out["overlap"] = float(m.mean())
    return out


def analyse_pair(he: np.ndarray, ihc: np.ndarray) -> dict:
    h_he, h_ihc = h_channel(he), h_channel(ihc)
    r = register_h(h_he, h_ihc)
    before = score(h_he, h_ihc, None)
    after = score(h_he, h_ihc, r["warp"])
    row = {f"{k}_raw": v for k, v in before.items()}
    row.update({f"{k}_reg": v for k, v in after.items()})
    row.update(decompose(r["warp"]))
    row.update(method=r["method"], ecc_cc=r["ecc_cc"],
               warp=json.dumps(np.round(r["warp"], 5).tolist()))
    return row


# ----------------------------------------------------------------- batch run
def _job(args) -> dict:
    from .dataset import load_rgb
    root, he_path, ihc_path, meta = args
    try:
        row = analyse_pair(load_rgb(Path(root) / he_path), load_rgb(Path(root) / ihc_path))
    except Exception as e:  # keep going; record the failure
        row = {"error": repr(e)}
    row.update(meta)
    return row


def run(index: pd.DataFrame, root: str, workers: int, n_control: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    jobs = [(root, r.he_path, r.ihc_path, {"name": r.name, "split": r.split, "her2": r.her2})
            for r in index.itertuples(index=False)]
    rng = np.random.default_rng(seed)
    i = rng.choice(len(index), n_control, replace=False)
    j = (i + rng.integers(1, len(index), n_control)) % len(index)
    ctrl = [(root, index.he_path.iloc[a], index.ihc_path.iloc[b],
             {"name": index.name.iloc[a], "ihc_of": index.name.iloc[b], "split": index.split.iloc[a],
              "her2": index.her2.iloc[a]}) for a, b in zip(i, j)]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        pairs = list(ex.map(_job, jobs, chunksize=16))
        print(f"pairs done in {time.time() - t0:.0f} s", flush=True)
        control = list(ex.map(_job, ctrl, chunksize=16))
    print(f"all done in {time.time() - t0:.0f} s", flush=True)
    return pd.DataFrame(pairs), pd.DataFrame(control)


def summarize(pairs: pd.DataFrame, control: pd.DataFrame, report_thr: float | None) -> dict:
    out = {"n_pairs": int(len(pairs)), "n_control": int(len(control)),
           "n_errors": int(pairs.get("error", pd.Series(dtype=object)).notna().sum()),
           "method_counts": pairs.method.value_counts().to_dict()}
    for s in SIGMAS:
        for kind in ("raw", "reg"):
            c = f"ncc_s{s}_{kind}"
            thr = float(np.nanpercentile(control[c], 95))
            out[c] = {"pairs_median": float(np.nanmedian(pairs[c])), "control_median": float(np.nanmedian(control[c])),
                      "control_p95": thr, "share_above_control_p95": float((pairs[c] > thr).mean())}
    thr_raw = out["ncc_s32_raw"]["control_p95"]
    thr_reg = out["ncc_s32_reg"]["control_p95"]
    raw_ok = pairs.ncc_s32_raw > (report_thr if report_thr is not None else thr_raw)
    reg_ok = pairs.ncc_s32_reg > thr_reg
    out["filters"] = {
        "report_threshold_ncc_s32_raw": report_thr,
        "report_filter_share": float(raw_ok.mean()),
        "registered_filter_share": float(reg_ok.mean()),
        "both": float((raw_ok & reg_ok).mean()), "report_only": float((raw_ok & ~reg_ok).mean()),
        "registered_only": float((~raw_ok & reg_ok).mean()), "neither": float((~raw_ok & ~reg_ok).mean()),
        "registered_filter_share_by_split": pairs.assign(ok=reg_ok).groupby("split").ok.mean().round(3).to_dict(),
        "registered_filter_share_by_her2": pairs.assign(ok=reg_ok).groupby("her2").ok.mean().round(3).to_dict(),
    }
    # cell-scale gain on the pairs that pass: does registration make pixels comparable?
    sub = pairs[reg_ok]
    out["passing_pairs"] = {s: {"pairs_median": float(np.nanmedian(sub[f"ncc_s{s}_reg"])),
                                "control_p95": out[f"ncc_s{s}_reg"]["control_p95"],
                                "share_above_control_p95": float((sub[f"ncc_s{s}_reg"] > out[f"ncc_s{s}_reg"]["control_p95"]).mean())}
                            for s in SIGMAS}
    out["transform_passing_pairs"] = {k: {"median_abs": float(np.nanmedian(np.abs(sub[k]))),
                                          "p90_abs": float(np.nanpercentile(np.abs(sub[k]), 90))}
                                      for k in ("tx", "ty", "rot_deg")}
    out["transform_passing_pairs"]["scale"] = {"median": float(np.nanmedian(sub.scale)),
                                               "p10": float(np.nanpercentile(sub.scale, 10)),
                                               "p90": float(np.nanpercentile(sub.scale, 90))}
    return out


def main() -> None:
    from ..utils import load_config, resolve
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-control", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="only the first N pairs (smoke test)")
    ap.add_argument("--out", default="results/registration")
    a = ap.parse_args()
    cfg = load_config(a.config)
    index = pd.read_csv(resolve(cfg["paths"]["index_csv"]), dtype={"her2": str})
    if a.limit:
        index = index.iloc[: a.limit]
    root = str(resolve(cfg["paths"]["raw_root"]))
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs, control = run(index, root, a.workers, min(a.n_control, len(index)), cfg.get("seed", 42))
    pairs.to_csv(out / "pairs.csv", index=False)
    control.to_csv(out / "control.csv", index=False)
    rep = resolve("results/pyramidp2p/summary_test.json")
    report_thr = json.loads(rep.read_text())["well_corresponding_threshold_ncc_s32"] if rep.exists() else None
    summ = summarize(pairs, control, report_thr)
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
