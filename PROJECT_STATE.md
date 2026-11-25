# Project state

*Last updated: 2026-11-26 00:35 (overnight session). Keep this file current; it is the hand-over between sessions.*

**Goal:** H&E → HER2 IHC virtual staining on BCI, with an uncertainty map that shows where the generated image is unreliable, and a check that the map really flags errors. The jury mostly judges the **demo**.

**Branches:**
- Work happens on `night-work`; `main` is behind and is never pushed to directly.
- `origin/night-work` was pushed on 2026-11-26 at 00:40 (Rayan authorized pushes to `night-work` for the overnight session). Identity checked before the push: git user Rayan, GitHub account Lawl1et-1. `main` is untouched.

## Per phase

| phase | status | where |
|---|---|---|
| 0. Exploration / plan | done | `PHASE0_REPORT.md` |
| 1. Data pipeline | done: index, leakage-safe splits, paired augmentations, misalignment analysis | `src/her2vs/data/`, `PHASE1_REPORT.md` |
| 1b. Light copy (Plan B) | done: `data/raw/BCI_light512.zip`, 1.27 GB, complete (4,873 + 4,873), 512 px JPEG q95 4:4:4. Loader falls back from `.png` to `.jpg` | `data/make_light_copy.py` |
| 2. Baseline Pyramid Pix2Pix | trained locally (GTX 1660 Ti, FP32, 256 crops, 100 epochs). Weak: GAN collapse from epoch ~32; generated images lose the HER2 level (classifier at chance) | `PHASE2_REPORT.md` |
| 3. ASP + dropout, MC Dropout uncertainty, ensemble flag (off) | code done and tested on CPU. **Kaggle run launched by Rayan on 2026-11-25 evening** (see "Kaggle ASP run" below) | `src/her2vs/train_asp.py`, `notebooks/03_train_asp.ipynb`, `KAGGLE_ASP.md` |
| 3b. Uncertainty analysis (oracle / random / predicted-DAB references, bootstrap CIs) | code done; run on the baseline at 50% overlap (final): TTA-only uncertainty does **not** predict error (pooled Spearman -0.02 [-0.07, 0.02], AURG 0.10 vs 0.14 for predicted DAB; image-level AUROC for misclassification 0.39) | `src/her2vs/eval/uncertainty_analysis.py` |
| 4. HER2 classifier | trained on real IHC (bal. acc 0.95 on real test). Baseline outputs score at chance. Report: confusion matrix, per-level recall/precision/F1, agreement with the score on the real pair, and the uncertainty link (AUROC of uncertainty for misclassified images, overall and per level, error rate by uncertainty tercile) | `src/her2vs/classifier.py` |
| 5. Demo (Streamlit) | works on the baseline's precomputed results: slider, uncertainty overlay with opacity, re-check boxes, HER2 score with confidence, banner, live upload mode. Jury polish done: a "how to read" panel, readable model names, automatic typical/best/worst case per HER2 level (only tissue-rich, well-corresponding pairs), a side-by-side model comparison, and a sidebar model card | `app/app.py`, `app/demo_utils.py`, `results/demo/test_tissue.csv` |
| 6. README + figures | README up to date for what is measured; figures for the baseline. ASP results pending | `README.md`, `results/figures/` |

## Kaggle ASP run (launched by Rayan, not by this session)

- Both private datasets are uploaded: `bci-light512` and `her2vs-code`. The code dataset was built before commit `dba852b`. That is fine for training; the demo changes made since then don't run on Kaggle.
- **Do not relaunch it.** This machine has no Kaggle CLI or credentials, so its status could not be checked overnight.
- **Morning checks** (the details are in `KAGGLE_ASP.md`, sections 3–5):
  1. Your Work → `03_train_asp` → the running or finished version → **Log**.
  2. Look for `code from attached dataset: commit …`, `data: … | image size 512 | light copy | 4873 H&E files`, and lines like `ep N it …/3506 … ETA y.y h`.
  3. Look at the val lines (`val epoch N: {… 'kid': …}` and `new best val kid … -> G_best_val.pt`). KID should go down over the first epochs. If it rises steadily from early on, or the log shows `non-finite loss`, see the troubleshooting table.
  4. If the version has finished: Output → `asp_results.zip`, then read `results/asp_light/kaggle_status.json` (also printed at the end of the log). Any `false` → resume (section 5: Add Input → this notebook's output, then Save & Run All).
  5. Status *Error* or *Cancelled* → open the log and search for `Traceback`.
  6. After download: `Expand-Archive -Force $HOME\Downloads\asp_results.zip -DestinationPath .` then `bash scripts/after_asp.sh`.

## Running now

Nothing runs locally. The baseline 50%-overlap rerun (`scripts/after_baseline.sh`, log `logs/after_baseline_ov50.log`) finished on 2026-11-26 at 00:20 with no error. Its results are in `PHASE2_REPORT.md`, and the local GPU is free.

## Next steps

1. ~~Rayan: upload both datasets and launch ASP on Kaggle~~ (done by Rayan on 2026-11-25). **Rayan, morning:** check the run (section "Kaggle ASP run" above). Resume it if `kaggle_status.json` has a `false`.
2. ~~After the baseline rerun: update the baseline tables~~ (done 2026-11-26 00:35).
3. **After the Kaggle run:** extract `asp_results.zip`, run `bash scripts/after_asp.sh`, then write the Phase 3/4 results for ASP, including negative ones. The demo picks up ASP automatically and lists it first.
4. **Demo with ASP:** the "how to read" panel, curated cases, comparison row and model card are done. What remains needs ASP's results: check the light-copy display, and the side-by-side baseline vs ASP on the typical cases.
5. **Only if ASP's MC Dropout uncertainty is weak:** the 3-model ensemble (`ensemble.enabled: true`, 2–3 more Kaggle sessions).
6. **Final README and figures,** then merge `night-work` into `main` once Rayan confirms.
7. Optional: `kaggle_upload/her2vs_code.zip` is already rebuilt locally from `a27f72c` (not uploaded). Upload it as a new version of `her2vs-code`. Needed only if a resume should also carry the newer evaluation code. Training is unaffected.

## Decisions log

| when | decision | why |
|---|---|---|
| 2026-11-25 night | Phase 4 and 5 were already built, so the overnight work filled gaps instead of rewriting them. | Rewriting tested code the night before the demo adds risk and gains nothing. |
| 2026-11-25 night | Per-level recall/precision/F1 are added to the classifier metrics. | A single balanced accuracy hides which HER2 level the generator destroys. The baseline mostly collapses to one level. |
| 2026-11-25 night | The uncertainty ↔ misclassification analysis is now a pure function, `uncertainty_link`, with unit tests. It adds the error rate per uncertainty tercile. | The analysis can be tested without data, and the terciles are a number the jury can read ("high-uncertainty images are wrong X% of the time vs Y%"). |
| 2026-11-25 night | **No fake placeholder uncertainty maps** in the demo. When a precomputed map is missing, the demo offers a sidebar button that computes the real map (MC Dropout × flip, 16 samples) if the weights are present. Otherwise it says why there is none. | Every baseline test image already has real maps (only the epoch-30 baseline has none). A made-up map shown as "uncertainty" in a medical demo would mislead. |
| 2026-11-25 night | Headless Streamlit smoke tests (`tests/test_app.py`) cover every model, case picker and slider. They are skipped when the precomputed results are absent. | The demo is what gets judged, so a crash on stage is the worst outcome. |
| 2026-11-25 night | `st.components.v1.html` (used for the slider) is kept even though Streamlit prints a deprecation warning. | It still works in the installed 1.67. Changing to `st.iframe` the night before risks breaking the slider. Revisit only when Streamlit is upgraded. |
| 2026-11-26 00:35 | The baseline's uncertainty is reported as a negative result, and the morning summary keeps it that way. | The 50% rerun confirms the 25% one. Errors are *lower* in high-uncertainty images (69% → 47% from low to high tercile) because the classifier reads brown images as 2+. Presenting the map as useful would be dishonest. |
| 2026-11-25 night | No local GPU job was started while the baseline rerun used the GPU. All new code was tested on CPU. | Rule: one GPU job at a time. |

## Rules

- **No AI-assistant names or attribution anywhere in the repo,** commit messages included.
- No data or weights in git.
- No Kaggle or GitHub upload, start or publish without Rayan's confirmation.
- No push to `main`.
- Local GPU: FP32 only (GTX 16xx), one GPU job at a time.
- Results go in the README only once measured, including negative ones.
- Choices are made on val and fixed before looking at test.
