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

from demo_utils import (CKPTS, cases_per_level, demo_models, display_name, draw_blocks, find_ckpt_in,  # noqa: E402
                        match_size, model_card, overlay, recheck_blocks, slider_html)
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
st.title("Virtual HER2 staining from H&E, with an uncertainty map")
st.caption("Breast cancer tissue. Input: a routine H&E image. Output: a generated HER2 immunohistochemistry (IHC) image, "
           "a map of where the model is unsure, and the HER2 score (0, 1+, 2+, 3+) read from the generated image.")
with st.expander("How to read this demo", expanded=False):
    st.markdown(
        "1. **Slider (top left):** drag it to compare the H&E input with the generated IHC. In real IHC, "
        "**brown** (DAB) membrane staining marks HER2 protein: the more and stronger the brown, the higher the score.\n"
        "2. **Real IHC (bottom right):** the true stain, from the *adjacent* tissue section. It is not cell-by-cell "
        "aligned with the H&E, so compare regions, not single cells.\n"
        "3. **Uncertainty (bottom left):** bright = the model's samples disagree there (MC Dropout x flips). "
        "Boxed blocks are the ones to re-check with a real IHC test. An unboxed region is *not* confirmed correct.\n"
        "4. **HER2 score (top right):** a classifier trained on real IHC reads the generated image. If it reads the "
        "real IHC correctly but not the generated one, the generated image lost the HER2 information.\n"
        "5. **Model card (sidebar):** whether, on the whole test set, the generated images keep the HER2 level and "
        "whether the uncertainty map actually points at errors. These numbers include negative results.")
    st.markdown(
        "**Tried and failed (Phase 3b):** two changes aimed at making the generated brown follow the HER2 level. "
        "(a) Aligning each IHC image to its H&E and training the pixel losses only on pairs that line up made images "
        "more realistic (KID 0.032 to 0.022 on val) but less faithful pixel by pixel. (b) Asking each generated crop "
        "for the same average brown as its real crop made images less realistic and was stopped early. In both, the "
        "HER2 level still could not be read from the generated image (classifier 0.37 and 0.29 balanced accuracy on "
        "val; the bar was 0.45). This demo therefore keeps the original ASP model. Details: PHASE3B_PLAN.md.")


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
def tissue_fraction() -> pd.Series | None:
    p = ROOT / "results" / "demo" / "test_tissue.csv"  # scripts/make_demo_index.py
    return pd.read_csv(p).set_index("name")["tissue_fraction"] if p.exists() else None


@st.cache_data
def per_image(model: str) -> pd.DataFrame | None:
    p = ROOT / "results" / model / "per_image_test.csv"
    return pd.read_csv(p, dtype={"her2": str}) if p.exists() else None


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
models = demo_models(models_available())
with st.sidebar:
    st.header("Input")
    mode = st.radio("Source", ["Test-set image (precomputed)", "Upload H&E (live)"])
    model = st.selectbox("Model", models or list(CKPTS), format_func=display_name,
                         help="Models with precomputed test results (results/precomputed/)")

# ---------------------------------------------------------------- inputs
idx = index_df()
real_ihc, maps, fake, he, name, live_info, gen_row, real_row = None, None, None, None, None, None, None, None
compare = "(none)"
if mode.startswith("Test"):
    if not models:
        st.warning("No precomputed results yet. Run evaluate_translation and uncertainty (see README).")
        st.stop()
    test = idx[idx.split == "test"]
    have = {p.name for p in (PRE / model / "test").glob("*.png")}
    test = test[test["name"].isin(have)]
    pick = st.sidebar.radio("Choose an image", ["Typical case per HER2 level", "Best / worst cases", "Browse all"],
                            help="Typical = median HER2-channel error for that level; best/worst = lowest/highest. "
                                 "Chosen automatically from the test set, not hand-picked.")
    per_img = per_image(model)
    kind = "typical"
    if pick != "Browse all" and per_img is not None:
        if pick.startswith("Best"):
            kind = st.sidebar.radio("Which", ["best", "worst"], horizontal=True)
        summ = json_or_none(f"results/{model}/summary_test.json") or {}
        cases = cases_per_level(per_img[per_img["name"].isin(have)], kind, tissue_fraction(), 0.8,
                                summ.get("well_corresponding_threshold_ncc_s32"))
        lvl = st.sidebar.radio("HER2 level (slide label)", [l for l in HER2_LEVELS if l in cases], horizontal=True)
        name = cases[lvl]
    else:
        lvl = st.sidebar.selectbox("Filter by slide-level HER2", ["all"] + HER2_LEVELS)
        if lvl != "all":
            test = test[test.her2 == lvl]
        if test.empty:
            st.warning("No test images for this filter.")
            st.stop()
        name = st.sidebar.selectbox("Image", test["name"].tolist())
    row = test.set_index("name").loc[name]
    others = [m for m in models if m != model and (PRE / m / "test" / name).exists()]
    compare = st.sidebar.selectbox("Compare with", ["(none)"] + others,
                                   format_func=lambda m: m if m == "(none)" else display_name(m))
    he = load_rgb(Path(row.raw_root) / row.he_path)
    real_ihc = load_rgb(Path(row.raw_root) / row.ihc_path)
    fake = load_rgb(PRE / model / "test" / name)
    resized = he.shape[:2] != fake.shape[:2]
    he, real_ihc = match_size(he, fake), match_size(real_ihc, fake)
    npz = PRE / model / "test_uncertainty" / (name.rsplit(".", 1)[0] + ".npz")
    maps = dict(np.load(npz)) if npz.exists() else None
    # a light-copy model is scored against the classifier's reading of the light copy's real IHC
    real_src = "real_light512" if resized and predictions("real_light512") is not None else "real"
    gp, rp = predictions(model), predictions(real_src)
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

if mode.startswith("Test") and maps is None:
    # no precomputed map for this image: compute the real one on demand instead of showing a fake placeholder
    key = f"unc::{model}::{name}"
    ckpt = find_ckpt(model)
    if key in st.session_state:
        maps, secs = st.session_state[key]
        live_info += f" Uncertainty computed now in {secs:.0f} s (16 samples)."
    elif ckpt is not None and st.sidebar.button("Compute the uncertainty map for this image"):
        with st.spinner("MC Dropout x flip sampling (a few seconds on GPU, ~1 min on CPU)..."):
            cfg_tile = json_or_none(f"results/{model}/summary_test.json") or {}
            _, maps, secs = run_live(he, str(ckpt), 8, cfg_tile.get("tile") or None)
        st.session_state[key] = (maps, secs)
        live_info += f" Uncertainty computed now in {secs:.0f} s (16 samples)."

with st.sidebar:
    st.header("Uncertainty display")
    alpha = st.slider("Overlay opacity", 0.0, 1.0, 0.5, 0.05)
    q = st.slider("Re-check threshold (percentile of test-set blocks)", 50, 99, 90,
                  help="Blocks (64x64 px) whose uncertainty is above this percentile of all test tissue blocks are boxed.")
    st.caption("Uncertainty = per-pixel std of the DAB (HER2 brown) channel across MC Dropout x flip samples.")

# ---------------------------------------------------------------- display
if mode.startswith("Test"):
    lab = idx.set_index("name").loc[name, "her2"]
    how = {"Typical case per HER2 level": "typical case", "Best / worst cases": f"{kind} case"}.get(pick, "test image")
    st.subheader(f"Test image {name.rsplit('.', 1)[0]}: slide label HER2 {lab} ({how})")
else:
    st.subheader(name)
st.caption(live_info)
tissue = tissue_mask(he)
thr = global_threshold(model, q) if mode.startswith("Test") else None
if thr is None and maps is not None:  # no test-set reference: threshold within this image
    thr = float(np.percentile(maps["unc_dab_block"], q))

c1, c2 = st.columns([3, 2])
with c1:
    st.markdown("**H&E input vs generated HER2 IHC** (drag the slider)")
    components.html(slider_html(he, fake, "H&E", "generated IHC"), height=660)
with c2:
    _rep = json_or_none(f"results/classifier/report_{model}_test.json") or {}
    _bal = (_rep.get(model) or {}).get("balanced_accuracy")
    _acc_note = (f" On this model's generated test images it finds the right level with balanced accuracy "
                 f"{_bal:.0%} (chance: 25%), so treat this score as unreliable." if _bal is not None else "")
    score_box("Score on the generated IHC", gen_row,
              "Classifier trained on real IHC; on generated images its confidence is not calibrated "
              "(see Phase 4 report)." + _acc_note + " Labels in BCI are slide-level.")
    if real_ihc is not None:
        score_box("Score on the real IHC (same tissue block, adjacent section)", real_row)
        st.markdown(f"Slide-level label: **{idx.set_index('name').loc[name, 'her2']}**")

def score_caption(row) -> str:
    if row is None:
        return "no HER2 score"
    probs = [float(row[f"p_{l}"]) for l in HER2_LEVELS]
    k = int(np.argmax(probs))
    return f"read as **{HER2_LEVELS[k]}** ({probs[k]:.0%})"


if compare != "(none)":
    st.markdown("---")
    st.markdown(f"**Side by side:** {display_name(model)} vs {display_name(compare)}")
    other = load_rgb(PRE / compare / "test" / name)
    o_pred = predictions(compare)
    k1, k2, k3 = st.columns(3)
    with k1:
        st.image(fake, caption=display_name(model), width="stretch")
        st.markdown(score_caption(gen_row))
    with k2:
        st.image(match_size(other, fake), caption=display_name(compare), width="stretch")
        st.markdown(score_caption(o_pred.loc[name] if o_pred is not None and name in o_pred.index else None))
    with k3:
        st.image(real_ihc, caption="Real IHC (adjacent section)", width="stretch")
        st.markdown(score_caption(real_row) + f", slide label **{idx.set_index('name').loc[name, 'her2']}**")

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
        st.info("No uncertainty map precomputed for this image. "
                + ("Use **Compute the uncertainty map for this image** in the sidebar." if find_ckpt(model) is not None
                   else "Its generator weights are not on this machine, so it cannot be computed here."))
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

with st.sidebar:
    st.header("Model card")
    st.caption(f"{display_name(model)}, whole test set")
    card = model_card(ROOT, model)
    for k, v in card.items():
        st.markdown(f"**{k}:** {v}")
    if not card:
        st.caption("No evaluation files for this model yet.")
