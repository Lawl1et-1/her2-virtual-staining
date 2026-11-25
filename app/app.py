"""Demo: H&E -> HER2 IHC virtual staining with an uncertainty map.

Run:  streamlit run app/app.py
Test-set images use PRECOMPUTED outputs (generated IHC, uncertainty maps,
HER2 scores), so the app itself only draws overlays and is instant. Uploaded
images are processed live with the generator checkpoint (slower, fewer
uncertainty samples), and the app says so.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]

from demo_utils import CKPTS, draw_blocks, find_ckpt_in, match_size, overlay, recheck_blocks, slider_html  # noqa: E402
from her2vs.data.bci import HER2_LEVELS  # noqa: E402
from her2vs.data.dataset import load_rgb  # noqa: E402
from her2vs.data.stain import tissue_mask  # noqa: E402
from her2vs.utils import load_config, resolve  # noqa: E402

PRE = ROOT / "results" / "precomputed"


def find_ckpt(model: str) -> Path | None:
    return find_ckpt_in(ROOT, model)


CLF = ROOT / "checkpoints" / "her2_classifier" / "best.pt"

st.set_page_config(page_title="HER2 virtual staining (research prototype)", layout="wide")
st.error("**Research prototype, not a diagnostic tool.** Generated IHC is a model's guess from H&E. "
         "It must not be used for any clinical decision; HER2 status requires a real IHC/ISH test.")


@st.cache_data
def index_df() -> pd.DataFrame:
    d = load_config("configs/data.yaml")
    df = pd.read_csv(resolve(d["paths"]["index_csv"]), dtype={"her2": str})
    df["raw_root"] = str(resolve(d["paths"]["raw_root"]))
    return df


@st.cache_data
def models_available() -> list[str]:
    if not PRE.exists():
        return []
    return [p.name for p in sorted(PRE.iterdir()) if (p / "test").exists()]


@st.cache_data
def global_threshold(model: str, q: float) -> float | None:
    """Uncertainty threshold = q-th percentile over all tissue blocks of the test set (Phase 3 file)."""
    bf = ROOT / "results" / model / "uncertainty_test" / "blocks.csv.gz"
    if bf.exists():
        return float(np.percentile(pd.read_csv(bf, usecols=["unc"])["unc"], q))
    files = list((PRE / model / "test_uncertainty").glob("*.npz"))[:300]
    if not files:
        return None
    return float(np.percentile(np.concatenate([np.load(f)["unc_dab_block"].ravel() for f in files]), q))


@st.cache_data
def predictions(source: str) -> pd.DataFrame | None:
    p = ROOT / "results" / "classifier" / f"pred_{source}_test.csv"
    return pd.read_csv(p).set_index("name") if p.exists() else None


@st.cache_data
def json_or_none(path: str):
    p = ROOT / path
    return json.loads(p.read_text()) if p.exists() else None


def score_box(title: str, row, note: str = "") -> None:
    st.markdown(f"**{title}**")
    if row is None:
        st.caption("No classifier prediction available (run Phase 4).")
        return
    probs = [float(row[f"p_{l}"]) for l in HER2_LEVELS]
    k = int(np.argmax(probs))
    st.metric("HER2 score", HER2_LEVELS[k], f"confidence {probs[k]:.0%}", delta_color="off")
    st.bar_chart(pd.DataFrame({"probability": probs}, index=HER2_LEVELS), height=160)
    if note:
        st.caption(note)


@st.cache_resource
def load_generator(path: str):
    import torch
    from her2vs.uncertainty import load_generators
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gens, cfg = load_generators([path], dev)
    return gens, cfg, dev


@st.cache_resource
def load_classifier():
    import torch
    from her2vs.classifier import build_model
    ck = torch.load(CLF, map_location="cpu", weights_only=False)
    m = build_model({**ck["config"]["model"], "pretrained": False})
    m.load_state_dict(ck["model"])
    return m.eval(), ck


def run_live(he: np.ndarray, ckpt: str, mc: int, tile: int | None):
    import torch
    from her2vs.data.dataset import to_image, to_tensor
    from her2vs.inference import predict_tiled
    from her2vs.uncertainty import sample_outputs, set_mc_dropout, uncertainty_maps
    gens, cfg, dev = load_generator(ckpt)
    x = to_tensor(he, (0.5,) * 3, (0.5,) * 3)[None].to(dev)
    t0 = time.time()
    with torch.no_grad():
        set_mc_dropout(gens[0], False)
        fake = to_image(predict_tiled(gens[0], x, tile)[0])
        maps = uncertainty_maps(sample_outputs(gens, x, [0, 4], mc, False, tile=tile))
    return fake, maps, time.time() - t0


def classify_live(img: np.ndarray):
    import torch
    import torch.nn.functional as F
    from her2vs.classifier import IHCDataset, MEAN, STD, tta
    m, ck = load_classifier()
    size = ck["config"]["model"]["input_size"]
    x = torch.from_numpy(img.copy()).permute(2, 0, 1).float()[None] / 255
    x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
    x = (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
    with torch.no_grad():
        lg = torch.stack([F.log_softmax(m(tta(x, k)), 1) for k in ck["config"]["eval"]["tta"]]).mean(0)
    p = torch.softmax(lg / ck.get("temperature", 1.0), 1)[0].numpy()
    return {f"p_{l}": p[i] for i, l in enumerate(HER2_LEVELS)}


# ---------------------------------------------------------------- sidebar
models = models_available()
with st.sidebar:
    st.header("Input")
    mode = st.radio("Source", ["Test-set image (precomputed)", "Upload H&E (live)"])
    model = st.selectbox("Model", models or list(CKPTS), help="Precomputed results found in results/precomputed/")
    st.header("Uncertainty display")
    alpha = st.slider("Overlay opacity", 0.0, 1.0, 0.5, 0.05)
    q = st.slider("Re-check threshold (percentile of test-set blocks)", 50, 99, 90,
                  help="Blocks (64x64 px) whose uncertainty is above this percentile of all test tissue blocks are boxed.")
    st.caption("Uncertainty = per-pixel std of the DAB (HER2 brown) channel across MC Dropout x flip samples.")

# ---------------------------------------------------------------- inputs
idx = index_df()
real_ihc, maps, fake, he, name, live_info, gen_row, real_row = None, None, None, None, None, None, None, None
if mode.startswith("Test"):
    if not models:
        st.warning("No precomputed results yet. Run evaluate_translation and uncertainty (see README).")
        st.stop()
    test = idx[idx.split == "test"]
    have = {p.name for p in (PRE / model / "test").glob("*.png")}
    test = test[test["name"].isin(have)]
    lvl = st.sidebar.selectbox("Filter by slide-level HER2", ["all"] + HER2_LEVELS)
    if lvl != "all":
        test = test[test.her2 == lvl]
    if test.empty:
        st.warning("No test images for this filter.")
        st.stop()
    name = st.sidebar.selectbox("Image", test["name"].tolist())
    row = test.set_index("name").loc[name]
    he = load_rgb(Path(row.raw_root) / row.he_path)
    real_ihc = load_rgb(Path(row.raw_root) / row.ihc_path)
    fake = load_rgb(PRE / model / "test" / name)
    resized = he.shape[:2] != fake.shape[:2]
    he, real_ihc = match_size(he, fake), match_size(real_ihc, fake)
    npz = PRE / model / "test_uncertainty" / (name.rsplit(".", 1)[0] + ".npz")
    maps = dict(np.load(npz)) if npz.exists() else None
    gp, rp = predictions(model), predictions("real")
    gen_row = gp.loc[name] if gp is not None and name in gp.index else None
    real_row = rp.loc[name] if rp is not None and name in rp.index else None
    meta = json_or_none(f"results/precomputed/{model}/test_uncertainty/meta.json")
    live_info = ("Precomputed offline: generated IHC, uncertainty "
                 f"({meta['samples_per_image']} samples per image)" if meta else "Precomputed offline: generated IHC") + \
                (", HER2 score" if gen_row is not None else "") + ". Computed now: overlays and boxes only." +                 (f" H&E and real IHC downsampled to {fake.shape[0]} px to match this model (trained on the "
                 "512 px light copy, half the magnification)." if resized else "")
else:
    ckpt = find_ckpt(model)
    if ckpt is None:
        st.warning(f"Live mode needs the generator weights for `{model}` (not in git: they come with the Kaggle "
                   "results zip, or from local training).")
        st.stop()
    up = st.sidebar.file_uploader("H&E image (RGB, ~20x/0.5 um per px like BCI)", type=["png", "jpg", "jpeg", "tif", "tiff"])
    mc = st.sidebar.slider("MC Dropout samples per view", 2, 8, 4)
    if up is None:
        st.info("Upload an H&E image to run the model live.")
        st.stop()
    img = Image.open(up).convert("RGB")
    # a model trained on the 512 px light copy expects half the BCI magnification: the upload
    # (assumed at BCI's ~0.46 um/px) is downsampled by 1024 / training image size
    train_px = load_generator(str(ckpt))[1].get("data_image_size", 1024)
    step = 256 * 1024 // train_px  # crop side must give at least one 256 px tile after downsampling
    s = min(1024, (min(img.size) // step) * step)
    if s < step:
        st.warning(f"Image too small (needs at least {step} px).")
        st.stop()
    he = np.asarray(img.crop(((img.width - s) // 2, (img.height - s) // 2, (img.width + s) // 2, (img.height + s) // 2)))
    if train_px < 1024:
        he = np.asarray(Image.fromarray(he).resize((s * train_px // 1024,) * 2, Image.LANCZOS))
    with st.spinner("Running generator and uncertainty sampling..."):
        cfg_tile = json_or_none(f"results/{model}/summary_test.json") or {}
        fake, maps, secs = run_live(he, str(ckpt), mc, cfg_tile.get("tile") or None)
    gen_row = classify_live(fake) if CLF.exists() else None
    name = up.name
    live_info = f"Computed live in {secs:.1f} s ({2 * mc} samples, centre {s}x{s} crop). No real IHC available for uploads."

# ---------------------------------------------------------------- display
st.subheader(name)
st.caption(live_info)
tissue = tissue_mask(he)
thr = global_threshold(model, q) if mode.startswith("Test") else (
    float(np.percentile(maps["unc_dab_block"], q)) if maps is not None else None)

c1, c2 = st.columns([3, 2])
with c1:
    st.markdown("**H&E input vs generated HER2 IHC** (drag the slider)")
    components.html(slider_html(he, fake, "H&E", "generated IHC"), height=660)
with c2:
    score_box("Score on the generated IHC", gen_row,
              "Classifier trained on real IHC; on generated images its confidence is not calibrated "
              "(see Phase 4 report). Labels in BCI are slide-level.")
    if real_ihc is not None:
        score_box("Score on the real IHC (same tissue block, adjacent section)", real_row)
        st.markdown(f"Slide-level label: **{idx.set_index('name').loc[name, 'her2']}**")

st.markdown("---")
c3, c4, c5 = st.columns(3)
if maps is not None:
    vmax = float(np.percentile(maps["unc_dab_256"].astype(np.float32), 99)) or 1e-3
    with c3:
        st.markdown("**Uncertainty overlay** on the generated IHC")
        st.image(overlay(fake, maps["unc_dab_256"].astype(np.float32), alpha, vmax, tissue), width="stretch")
    with c4:
        boxes = recheck_blocks(maps["unc_dab_block"], he, thr) if thr is not None else []
        st.markdown(f"**Re-check with a real IHC test**: {len(boxes)} region(s) boxed")
        st.image(draw_blocks(fake, boxes, maps["unc_dab_block"].shape[0]), width="stretch")
        ua_v = json_or_none(f"results/{model}/uncertainty_test/summary.json")
        st.caption("Boxes mark where the model is least sure. Unboxed regions are NOT confirmed correct. "
                   + (f"Evaluation: {ua_v['verdict']}" if ua_v else "Whether uncertainty predicts error has not been evaluated for this model yet."))
else:
    with c3:
        st.info("No uncertainty map for this image.")
with c5:
    if real_ihc is not None:
        st.markdown("**Real IHC** (adjacent section, not cell-aligned)")
        st.image(real_ihc, width="stretch")

with st.expander("How reliable is this? (numbers from the evaluation)"):
    ua = json_or_none(f"results/{model}/uncertainty_test/summary.json")
    rep = json_or_none(f"results/classifier/report_{model}_test.json")
    if ua:
        st.write("**Uncertainty vs error (Phase 3):**", ua.get("verdict"))
        a = ua["subsets"]["all"]
        st.write({"within-image Spearman rho (median)": a["correlation"]["within_image_median"],
                  "sparsification AURG, uncertainty": a["sparsification"]["uncertainty"]["AURG"],
                  "sparsification AURG, random control": a["sparsification"]["random"]["AURG"]})
    if rep:
        st.write("**HER2 score (Phase 4):**",
                 {k: {m: rep[k][m] for m in ("balanced_accuracy", "quadratic_kappa", "ece")} for k in rep if k in ("real", model)})
    if not (ua or rep):
        st.caption("Evaluation files not found yet.")
