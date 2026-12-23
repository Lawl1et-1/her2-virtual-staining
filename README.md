# Virtual staining from H&E to HER2 IHC, with an uncertainty map

> **Research prototype, not a diagnostic tool.** Nothing here is clinically validated. A generated IHC image is a model's guess from H&E; HER2 status needs a real IHC/ISH test.

The project trains a model that turns an H&E image of breast cancer tissue into a HER2 immunohistochemistry (IHC) image. It adds a map of where that model is unsure, and then tests whether the map actually points at the model's errors.

## What is in the repository

| Part | Where | Status |
|---|---|---|
| Data index, splits, exploration (Phase 1) | `data/`, `src/her2vs/data/`, `PHASE1_REPORT.md` | done |
| Baseline: Pyramid Pix2Pix (Phase 2) | `src/her2vs/train_pix2pix.py`, `configs/pyramidp2p*.yaml` | trained locally (100 epochs), evaluated: see `PHASE2_REPORT.md` (weak: generated images lose the HER2 level) |
| Main model: ASP + dropout (Phase 3) | `src/her2vs/train_asp.py`, `src/her2vs/models/asp.py`, `configs/asp_local256.yaml` | trained locally (40 epochs, 256 crops), evaluated: see **`PHASE3_REPORT.md`** (far more realistic than the baseline, but the stain still does not carry the HER2 level). Kaggle route kept in `KAGGLE_ASP.md`, not used |
| Uncertainty: MC Dropout x test-time flips, optional 3-model ensemble | `src/her2vs/uncertainty.py` | run on all 977 test images (8 MC passes x 2 flips); ensemble not run |
| Does uncertainty flag errors? (Phase 3) | `src/her2vs/eval/uncertainty_analysis.py` | baseline: does NOT predict error. ASP: weakly predicts block error, mostly by tracking predicted brown; does not flag misread images |
| HER2 score from the generated image (Phase 4) | `src/her2vs/classifier.py`, `configs/classifier.yaml` | trained on real IHC (95% on real IHC); generated images from both models score at chance |
| Two attempts to make the stain carry the HER2 level (Phase 3b) | `PHASE3B_PLAN.md`, `src/her2vs/data/registration.py`, `src/her2vs/models/her2_term.py`, `configs/asp_reg256.yaml`, `configs/asp_her2dab256.yaml` | both trained and judged on val against criteria fixed beforehand: **neither worked** (see below) |
| Demo (Phase 5) | `app/app.py`, `run_demo.bat`; static web version in `docs/` | done: the full demo runs locally on precomputed results, with ASP as the default model; the [web version](https://lawl1et-1.github.io/her2-virtual-staining/) shows 12 fixed test cases |

## Results (test split, 977 pairs)

| | KID ↓ | FID ↓ | block DAB error ↓ | HER2 score read from the generated image (balanced acc., chance 0.25) |
|---|---|---|---|---|
| ASP, epoch 40 (main model) | **0.031** | **68** | **0.0168** | 0.29 |
| Pyramid Pix2Pix baseline | 0.146 | 179 | 0.0190 | 0.25 |
| control: real IHC of another pair, same level | – | – | 0.0239 | – |
| real IHC, for reference | – | – | – | 0.95 |

- **Works:** ASP's images look like real IHC (KID 4.7x lower than the baseline's).
- **Partly works:** block stain error is the best of all runs, and ASP's uncertainty map correlates with error within images, but mostly because it marks brown areas.
- **Doesn't work:** the amount of brown is the same for HER2 0 and 3+ tissue, so the HER2 level cannot be read from the generated image, and the uncertainty map does not warn about it.

Details: `PHASE2_REPORT.md`, `PHASE3_REPORT.md`.

### Phase 3b: two attempts to fix the HER2 level (neither worked)

Two changes to ASP were each trained for a full run and judged on the val split (390 images). The success criteria were written down before either run:
- **C1:** generated brown rises with the HER2 level;
- **C2:** a classifier reads the level from the generated image (balanced accuracy ≥ 0.45);
- **C3 and C4:** realism (KID) and block stain error no worse than the current model.

| | C1 level in the stain | C2 classifier | C3 KID | C4 block DAB error | outcome |
|---|---|---|---|---|---|
| current ASP (reference) | ρ 0.105, gap 0.002 | 0.36 | 0.032 | 0.0166 | – |
| **a: register the pairs, paired losses only on aligned pairs** | fail (ρ 0.14, gap 0.002) | fail (0.37) | **pass (0.022)** | fail (0.0175) | no effect |
| **b: per-crop DAB-intensity target** (stopped at epoch 15, realism degrading) | fail (ρ 0.04, gap 0.000) | fail (0.29) | fail (0.088) | pass (0.0165) | no effect |

Registration (a) makes the images more realistic, but not more faithful: SSIM drops from 0.51 to 0.35. Neither change makes the amount of brown follow the HER2 level. The test split was not used, because neither change passed on val. The demo keeps the current ASP model. Details: `PHASE3B_PLAN.md`.

## Data

[BCI dataset](https://github.com/bupt-ai-cz/BCI) (Liu et al., *BCI: Breast Cancer Immunohistochemical Image Generation through Pyramid Pix2pix*, CVPR Workshops 2022):
- 4,873 H&E/IHC pairs at 1024x1024, with slide-level HER2 labels 0 / 1+ / 2+ / 3+;
- non-commercial use only, and you must cite the paper;
- the dataset is not included in this repository. Only a few example images are: the website's 12 test cases (`docs/img/`, downscaled to 640 px) and the example figures in `results/`.

Put the extracted dataset at `data/raw/BCI_dataset/{HE,IHC}/{train,test}/`. To use another location, set `paths.raw_root` in `configs/data.yaml` or the `HER2VS_RAW_ROOT` environment variable. The train/val/test split is committed in `data/splits/bci_index.csv`.

**Light copy for slow uploads (Plan B):** `python data/make_light_copy.py --size 512 --quality 95 --zip` writes `data/raw/BCI_light512/` and a zip. The copy has the same folder structure and file stems, as 512 px JPEGs with 4:4:4 chroma. The same index works on it, because `.png` paths fall back to the `.jpg` with the same stem.
- **Magnification:** 512 px is half the native magnification.
- **Same physical scale:** metric blocks, blur, alignment measures and uncertainty pooling all scale with image size, so numbers stay in the same physical units.
- **Matching config:** use `configs/asp_kaggle_light.yaml` (256 crops, the same field of view as 512 crops at full size). The Kaggle notebook detects which copy is attached.
- **Not comparable:** a model trained on the light copy is evaluated on the light copy, and its numbers are not directly comparable to full-size numbers in the literature.

Two facts limit everything that follows (see `PHASE1_REPORT.md`):
1. **The two images of a pair don't line up cell by cell.** H&E and IHC come from adjacent tissue sections. They are registered at slide level only. For about 60% of pairs, the coarse tissue correspondence is no better than for a random pair. So every pixel metric is computed against an image that doesn't line up exactly, and each result is also given for a "well-corresponding" subset.
2. **HER2 labels are per slide, not per image.** One 1024 px field may not show its slide's score.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -e .
.venv\Scripts\python -m pytest -q
```

Seeds are fixed and every setting lives in `configs/*.yaml`. All trainers resume from `checkpoints/<run>/latest.pt` when you rerun the same command.

## How to reproduce

```powershell
# Phase 1: index and exploration
python data/prepare_index.py
python data/explore.py

# Phase 2: baseline (local GTX 1660 Ti, FP32, 256 crops), then evaluation
python -m her2vs.train_pix2pix --config configs/pyramidp2p_local.yaml
bash scripts/after_baseline.sh    # picks full-image vs tiled inference on VAL, evaluates on test, trains the HER2 classifier

# Phase 3: ASP, local GTX 1660 Ti (FP32, batch 1, 256 crops, ~7 h + 6 val passes), then
# test metrics, uncertainty (977 images, ~7.5 h), Phase 3 analysis, Phase 4 HER2 score, figures:
python -m her2vs.train_asp --config configs/asp_local256.yaml
bash scripts/after_asp_local.sh
# (alternative Kaggle route: KAGGLE_ASP.md, notebooks/03_train_asp.ipynb, scripts/after_asp.sh)

# Phase 5: demo
streamlit run app/app.py
```

**Running the demo for the jury (on this PC).** Double-click `run_demo.bat` at the repo root. It checks that `.venv`, `results/precomputed/asp256` and the classifier weights are present, starts the app on http://localhost:8501 and opens the browser as soon as the app answers. A first start can take about a minute while the libraries load; later starts take a few seconds. If the demo is already running, it just opens it. Close the window to stop the demo. Set `DEMO_PORT` to use another port. The full demo is not hosted online: it reads BCI images, precomputed outputs and weights that are kept out of git.

**Static web version:** https://lawl1et-1.github.io/her2-virtual-staining/ (GitHub Pages, served from `docs/` on the `night-work` branch). It's read-only and has 12 precomputed test cases: typical, best and worst per HER2 level, picked by the same rule as the app. It has the slider, uncertainty overlay, re-check boxes with an adjustable threshold, HER2 scores, the baseline side by side and the model card. Nothing is computed live, and there is no upload. Rebuild it with `python scripts/make_static_site.py` (writes `docs/`), then commit and push. The page template is `site_template/index.html`.

## How the evaluation is set up to avoid fooling ourselves

- **Distribution metrics are the headline.** KID is the primary metric and FID secondary; PSNR/SSIM are reported only for comparison with the literature, because the target image doesn't line up with the input.
- **HER2 signal is measured directly.** The HER2 metric is the error in the DAB (brown) channel, computed per 64 px tissue block after colour deconvolution.
- **A control for what "good" means.** Every metric is also computed for a real IHC image of another pair with the same HER2 level. A model that scores no better than this control is not using the specific tissue.
- **Uncertainty is checked against three references:**
  - an oracle, which drops the true largest errors first;
  - a random ordering;
  - the predicted brown intensity itself, which asks whether the map adds anything beyond "brown areas are risky".

  Correlations are also measured within each image and come with bootstrap confidence intervals over images.
- **Choices are fixed before training and made on val.** For ASP, the test checkpoint is the epoch with the lowest val KID (200 val images, the same tiled inference as on test). The last epoch is reported only as a comparison. Phase 2 showed block DAB error cannot select checkpoints. The inference mode is also chosen by val KID.
- **The HER2 classifier is tested on both kinds of image.** It is trained on real IHC only and applied to both real and generated test images. That separates "the classifier can't read the label" from "the generated image lost the HER2 information".

## Licences

- **Code:** written for an academic project.
- **ASP method:** follows Li et al., MICCAI 2023 (BSD-style licence); the code here is a re-implementation, not a copy.
- **BCI data:** non-commercial use only, with a citation. All other rights are reserved by its authors, and the example images here remain under their terms.
