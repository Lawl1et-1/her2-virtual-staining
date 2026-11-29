"""Static, read-only version of the demo for GitHub Pages (no Python on the server).

    python scripts/make_static_site.py [OUT_DIR]     # default: ../her2-demo-site

Exports a fixed set of test cases from the precomputed results: for each HER2 level,
the typical, best and worst case of the main model, chosen by the same rule as the
Streamlit demo (block DAB error, mostly-tissue, well-corresponding pairs; not hand-picked).
For each case: H&E, generated IHC (ASP), baseline (Pyramid Pix2Pix), real IHC (adjacent
section), the uncertainty heatmap (tissue only), the 16x16 block uncertainties and tissue
fractions (so the page can box blocks for any threshold), and the classifier's scores.
The page itself is site_template/index.html. Nothing is computed live on the site.

BCI images are published downscaled, for non-commercial demonstration, with the citation
the BCI licence asks for.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]

from demo_utils import cases_per_level, colormap, model_card, upsample  # noqa: E402
from her2vs.data.bci import HER2_LEVELS  # noqa: E402
from her2vs.data.dataset import load_rgb  # noqa: E402
from her2vs.data.stain import tissue_mask  # noqa: E402
from her2vs.utils import load_config, resolve  # noqa: E402

MODEL, BASELINE = "asp256", "pyramidp2p"
PRE = ROOT / "results" / "precomputed"
SIZE = 640  # published image side, px (BCI originals are 1024)
KINDS = ["typical", "best", "worst"]


def save_jpg(img: np.ndarray, path: Path) -> None:
    Image.fromarray(img).resize((SIZE, SIZE), Image.LANCZOS).save(path, quality=85, optimize=True)


def heat_png(unc: np.ndarray, tissue: np.ndarray, path: Path) -> None:
    """Magma heatmap of the DAB uncertainty, transparent off tissue (the page sets the opacity)."""
    vmax = float(np.percentile(unc, 99)) or 1e-3
    rgb = colormap(upsample(unc, (SIZE, SIZE)), vmax)
    a = np.asarray(Image.fromarray(tissue.astype(np.uint8) * 255).resize((SIZE, SIZE), Image.BILINEAR))
    Image.fromarray(np.dstack([rgb, a])).save(path, optimize=True)


def probs(df: pd.DataFrame | None, name: str) -> list[float] | None:
    if df is None or name not in df.index:
        return None
    return [round(float(df.loc[name, f"p_{l}"]), 4) for l in HER2_LEVELS]


def read_json(rel: str):
    p = ROOT / rel
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "her2-demo-site"
    if (out / "img").exists():
        shutil.rmtree(out / "img")  # file names changed once; never leave stale images behind
    (out / "img").mkdir(parents=True)

    d = load_config("configs/data.yaml")
    idx = pd.read_csv(resolve(d["paths"]["index_csv"]), dtype={"her2": str}).set_index("name")
    raw = resolve(d["paths"]["raw_root"])
    per = pd.read_csv(ROOT / "results" / MODEL / "per_image_test.csv", dtype={"her2": str})
    have = {p.name for p in (PRE / MODEL / "test").glob("*.png")}
    per = per[per["name"].isin(have)]
    tissue_fr = pd.read_csv(ROOT / "results" / "demo" / "test_tissue.csv").set_index("name")["tissue_fraction"]
    summ = read_json(f"results/{MODEL}/summary_test.json") or {}
    pred = {s: pd.read_csv(ROOT / "results" / "classifier" / f"pred_{s}_test.csv").set_index("name")
            for s in (MODEL, BASELINE, "real")}

    chosen: dict[str, set[str]] = {}
    for kind in KINDS:
        for lvl, name in cases_per_level(per, kind, tissue_fr, 0.8,
                                         summ.get("well_corresponding_threshold_ncc_s32")).items():
            chosen.setdefault(name, set()).add(f"{kind}:{lvl}")

    cases = []
    for name, tags in sorted(chosen.items()):
        stem = name.rsplit(".", 1)[0]
        key = stem.replace("+", "p")  # no "+" in published file names: some servers decode it as a space
        row = idx.loc[name]
        he = load_rgb(raw / row.he_path)
        real = load_rgb(raw / row.ihc_path)
        gen = load_rgb(PRE / MODEL / "test" / name)
        base = load_rgb(PRE / BASELINE / "test" / name)
        maps = np.load(PRE / MODEL / "test_uncertainty" / f"{stem}.npz")
        tissue = tissue_mask(he)
        n = maps["unc_dab_block"].shape[0]
        b = he.shape[0] // n
        tb = tissue[: n * b, : n * b].astype(np.float32).reshape(n, b, n, b).mean((1, 3))
        for kind, img in (("he", he), ("gen", gen), ("real", real), ("base", base)):
            save_jpg(img, out / "img" / f"{key}_{kind}.jpg")
        heat_png(maps["unc_dab_256"].astype(np.float32), tissue, out / "img" / f"{key}_heat.png")
        cases.append({
            "name": stem, "file": key, "level": str(row.her2), "tags": sorted(tags),
            "dab_block_mae": round(float(per.set_index("name").loc[name, "dab_block_mae"]), 4),
            "unc_block": np.round(maps["unc_dab_block"], 6).tolist(),
            "tissue_block": np.round(tb, 3).tolist(),
            "p_gen": probs(pred[MODEL], name), "p_base": probs(pred[BASELINE], name),
            "p_real": probs(pred["real"], name),
        })
        print("exported", stem, sorted(tags))

    blocks = pd.read_csv(ROOT / "results" / MODEL / "uncertainty_test" / "blocks.csv.gz", usecols=["unc"])["unc"]
    rep = read_json(f"results/classifier/report_{MODEL}_test.json") or {}
    rep_b = read_json(f"results/classifier/report_{BASELINE}_test.json") or {}
    meta = {
        "model": MODEL, "levels": HER2_LEVELS, "kinds": KINDS,
        "threshold_by_percentile": {str(q): float(np.percentile(blocks, q)) for q in range(50, 100)},
        "model_card": model_card(ROOT, MODEL),
        "uncertainty_verdict": (read_json(f"results/{MODEL}/uncertainty_test/summary.json") or {}).get("verdict"),
        "bal_acc_gen": (rep.get(MODEL) or {}).get("balanced_accuracy"),
        "bal_acc_base": (rep_b.get(BASELINE) or {}).get("balanced_accuracy"),
        "bal_acc_real": (rep.get("real") or {}).get("balanced_accuracy"),
        "samples_per_image": (read_json(f"results/precomputed/{MODEL}/test_uncertainty/meta.json") or {}).get("samples_per_image"),
        "cases": cases,
    }
    (out / "data.json").write_text(json.dumps(meta, separators=(",", ":")))
    shutil.copy(ROOT / "site_template" / "index.html", out / "index.html")
    (out / ".nojekyll").write_text("")
    print(f"{len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
