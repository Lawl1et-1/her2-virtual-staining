# Project state

*Last updated: 2026-11-25 20:45. Keep this file current; it is the hand-over between sessions.*

**Goal:** H&E → HER2 IHC virtual staining on BCI, with an uncertainty map that shows where the generated image is unreliable, and a check that the map really flags errors. The jury mostly judges the **demo**.

**Branches:**
- Work happens on `night-work`; `main` is behind and is never pushed to directly.
- Remote `origin/night-work` is at `75a04fd`. Local `night-work` has unpushed commits; push only after Rayan confirms.

## Per phase

| phase | status | where |
|---|---|---|
| 0. Exploration / plan | done | `PHASE0_REPORT.md` |
| 1. Data pipeline | done: index, leakage-safe splits, paired augmentations, misalignment analysis | `src/her2vs/data/`, `PHASE1_REPORT.md` |
| 1b. Light copy (Plan B) | done: `data/raw/BCI_light512.zip`, 1.27 GB, complete (4,873 + 4,873), 512 px JPEG q95 4:4:4. Loader falls back from `.png` to `.jpg` | `data/make_light_copy.py` |
| 2. Baseline Pyramid Pix2Pix | trained locally (GTX 1660 Ti, FP32, 256 crops, 100 epochs). Weak: GAN collapse from epoch ~32; generated images lose the HER2 level (classifier at chance) | `PHASE2_REPORT.md` |
| 3. ASP + dropout, MC Dropout uncertainty, ensemble flag (off) | code done and tested on CPU. **Kaggle run not started** | `src/her2vs/train_asp.py`, `notebooks/03_train_asp.ipynb`, `KAGGLE_ASP.md` |
| 3b. Uncertainty analysis (oracle / random / predicted-DAB references, bootstrap CIs) | code done; run on the baseline: TTA-only uncertainty does **not** predict error | `src/her2vs/eval/uncertainty_analysis.py` |
| 4. HER2 classifier | trained on real IHC (bal. acc 0.95 on real test). Baseline outputs score at chance | `src/her2vs/classifier.py` |
| 5. Demo (Streamlit) | works on the baseline's precomputed results: slider, uncertainty overlay with opacity, re-check boxes, HER2 score with confidence, banner, live upload mode. Jury polish done: a "how to read" panel, readable model names, automatic typical/best/worst case per HER2 level (only tissue-rich, well-corresponding pairs), a side-by-side model comparison, and a sidebar model card | `app/app.py`, `app/demo_utils.py`, `results/demo/test_tissue.csv` |
| 6. README + figures | README up to date for what is measured; figures for the baseline. ASP results pending | `README.md`, `results/figures/` |

## Running now

The local `scripts/after_baseline.sh` reruns the baseline evaluation with 50% tile overlap. Log: `logs/after_baseline_ov50.log`.
- **Done and in `PHASE2_REPORT.md`:** the test evaluation (final KID 0.146, epoch 30 KID 0.100) and the classifier predictions.
- **Running:** TTA uncertainty at about 14 s per image, expected end around 00:15 on 2026-11-26. It is slower than at 25% overlap because there are about twice as many tiles.
- **After that:** the uncertainty analysis, the classifier report and the figures. Then update the uncertainty table in `PHASE2_REPORT.md` and the "uncertainty on the baseline" line in the README.

No other GPU job may run locally until it finishes.

## Next steps

1. **Rayan:** launch the ASP run on Kaggle by following `KAGGLE_ASP.md`.
   - Upload `BCI_light512.zip` and `kaggle_upload/her2vs_code.zip` as private datasets.
   - In the already-imported notebook: File → Import Notebook with the new `notebooks/03_train_asp.ipynb`, attach both datasets, set GPU T4 and Internet on, then Save & Run All.
2. **After the baseline rerun:** update the baseline tables.
3. **After the Kaggle run:** extract `asp_results.zip`, run `bash scripts/after_asp.sh`, then write the Phase 3/4 results for ASP, including negative ones.
4. **Demo polish for the jury,** with ASP as the default model:
   - a short "how to read this" panel;
   - a few curated test cases per HER2 level;
   - a baseline vs ASP comparison;
   - a check of the light-copy display.
5. **Only if ASP's MC Dropout uncertainty is weak:** the 3-model ensemble (`ensemble.enabled: true`, 2–3 more Kaggle sessions).
6. **Final README and figures,** then merge `night-work` into `main` once Rayan confirms.

## Rules

- **No AI-assistant names or attribution anywhere in the repo,** commit messages included.
- No data or weights in git.
- No Kaggle or GitHub upload, start or publish without Rayan's confirmation.
- No push to `main`.
- Local GPU: FP32 only (GTX 16xx), one GPU job at a time.
- Results go in the README only once measured, including negative ones.
- Choices are made on val and fixed before looking at test.
