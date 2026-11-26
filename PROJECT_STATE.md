# Project state

*Last updated: 2026-11-26 morning (local ASP training started). Keep this file current; it is the hand-over between sessions.*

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
| 3. ASP + dropout, MC Dropout uncertainty, ensemble flag (off) | code done and tested on CPU. **Main run now trains LOCALLY** on the GTX 1660 Ti (`configs/asp_local256.yaml`, run `asp256`, see "Running now"). The earlier Kaggle run (light copy) is no longer the plan | `src/her2vs/train_asp.py`, `notebooks/03_train_asp.ipynb`, `KAGGLE_ASP.md` |
| 3b. Uncertainty analysis (oracle / random / predicted-DAB references, bootstrap CIs) | code done; run on the baseline at 50% overlap (final): TTA-only uncertainty does **not** predict error (pooled Spearman -0.02 [-0.07, 0.02], AURG 0.10 vs 0.14 for predicted DAB; image-level AUROC for misclassification 0.39) | `src/her2vs/eval/uncertainty_analysis.py` |
| 4. HER2 classifier | trained on real IHC (bal. acc 0.95 on real test). Baseline outputs score at chance. Report: confusion matrix, per-level recall/precision/F1, agreement with the score on the real pair, and the uncertainty link (AUROC of uncertainty for misclassified images, overall and per level, error rate by uncertainty tercile) | `src/her2vs/classifier.py` |
| 5. Demo (Streamlit) | works on the baseline's precomputed results: slider, uncertainty overlay with opacity, re-check boxes, HER2 score with confidence, banner, live upload mode. Jury polish done: a "how to read" panel, readable model names, automatic typical/best/worst case per HER2 level (only tissue-rich, well-corresponding pairs), a side-by-side model comparison, and a sidebar model card | `app/app.py`, `app/demo_utils.py`, `results/demo/test_tissue.csv` |
| 6. README + figures | README up to date for what is measured; figures for the baseline. ASP results pending | `README.md`, `results/figures/` |

## Kaggle ASP run (launched by Rayan on 2026-11-25; superseded by the local run, kept for reference)

- Rayan chose local training on 2026-11-26. Its status was never checked from here (no Kaggle access). If it finished, `asp_light` is a second ASP result at half magnification.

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

**Local ASP training, run `asp256` (second attempt, 4-layer discriminator).** Restarted on 2026-11-26 at 12:55 after the first attempt collapsed (see below). Rayan asked to train locally instead of on Kaggle; nothing was uploaded to Kaggle.
- Command: `.venv/Scripts/python -m her2vs.train_asp --config configs/asp_local256.yaml`.
- Log: `logs/asp256_train.log`. Checkpoints: `checkpoints/asp256_seed42/` (`latest.pt` every 250 iterations; `G_epoch010/020/030.pt`; `G_best_val.pt` at the lowest val KID; `G_final.pt`).
- **Resume after a crash or reboot:** rerun the same command. It resumes from `latest.pt`.
- **Setup:**
  - full-resolution BCI (`data/raw/BCI_dataset`, 1024 px PNG), random 256 px crops, FP32, batch 1;
  - **discriminator with 4 layers**;
  - 40 epochs × 3,506 iterations, with ASP weighting in the decay phase (epochs 30–40);
  - ensemble off.
- **Measured speed:** 0.175 s/it, VRAM < 1 GB. 40 epochs = 6.9 h of training. Validation costs about 12 min each (measured on the first attempt: 5 epochs + val = 64 min, against 51.5 min of training), with 8 checks. **Expected end: around 21:30.**
- **Guards:**
  - `check_finite` stops the run before a NaN/inf loss updates the weights.
  - **New `eval.collapse_factor: 2.0`:** training stops if val KID rises above 2× its best. `G_final.pt` is then saved and the evaluation proceeds with `G_best_val.pt`.
  - A watcher wakes the session on every val line, COLLAPSE, Traceback or non-finite loss.
- **After training (automatic):** a background job starts `bash scripts/after_asp_local.sh` (log `logs/asp256_eval.log`) when training exits with code 0. It runs:
  - test metrics at 256 tiles and 50% overlap, for `G_best_val.pt` and for `G_final.pt` (as `asp256_final`);
  - uncertainty on all 977 test images (~7.5 h);
  - the Phase 3 analysis, the classifier, and the figures.
  **Expected end: about 06:30 on 27 Nov.** Then `PHASE3_REPORT.md`.

**Validation progress, second attempt (4-layer D):**

| epoch | val KID | block DAB error | PSNR | SSIM | D loss (epoch mean) | note |
|---|---|---|---|---|---|---|
| 5 | 0.090 ± 0.007 | 0.0200 | 16.49 | 0.432 | 0.10 (first attempt: 0.05) | new best (13:47). Better KID and SSIM than the first attempt at epoch 5 (0.136, 0.353); worse DAB error (0.0171) |
| 10 | **0.050 ± 0.005** | 0.0269 | 14.52 | 0.338 | 0.05–0.10 | new best KID (14:46), but the DAB error is the worst so far (baseline 0.0182). Samples: realistic IHC texture, but brown is put on stroma and fat, while 2+/3+ tumour is barely stained. A localization error, not a collapse: training continues |
| 15 | **0.039 ± 0.004** | **0.0170** | **16.88** | **0.468** | 0.07–0.13 (epochs 12–14) | new best KID (15:47). The DAB error recovered from 0.0269 to 0.0170, now better than the baseline (0.0182) and close to the first attempt's best (0.0165); PSNR and SSIM are the best of both attempts. D stays healthy (G_gan ~0.75, not stuck at 1.0) |
| 20 | **0.032 ± 0.004** | 0.0174 | **17.06** | **0.490** | 0.07–0.11 (epochs 17–19) | new best KID (16:50). The DAB error is stable (0.0174, still better than the baseline's 0.0182); PSNR and SSIM pass the baseline for the first time (16.64 / 0.484). Past the epoch where the first attempt collapsed; no sign of it (G_gan 0.68–0.76) |
| 25 | 0.036 ± 0.004 | 0.0193 | 16.75 | 0.470 | 0.06–0.10 (epochs 22–24) | not a new best (17:50); G_best_val.pt stays epoch 20. A small step back on every metric (KID within about one std of epoch 20; the DAB error is just above the baseline's 0.0182). Normal GAN oscillation at a constant learning rate, far below the collapse guard (2 × 0.032); the linear decay from epoch 30 should settle it |
| 30 | 0.035 ± 0.004 | 0.0189 | 16.67 | 0.442 | 0.08–0.10 (epochs 27–29) | not a new best (19:03); epoch 20 stays selected. Flat against epoch 25 (KID 0.036 → 0.035). The learning-rate decay starts now (epochs 30–40), and the last validations are at epochs 35 and 40 |
| 35 | 0.039 ± 0.005 | **0.0169** | **17.22** | **0.507** | 0.06–0.09 (epochs 32–34) | not a new best by KID (20:03); epoch 20 stays selected. But the DAB error, PSNR and SSIM are the best of the run: with the decaying learning rate the model trades a bit of realism for closer agreement with the real IHC. Selection is not changed (KID was fixed before training, and switching after seeing the numbers would be choosing on val by hand). The last epoch is evaluated on test anyway as `asp256_final`, so the report shows this trade-off |
| **40** | **0.030 ± 0.004** | **0.0166** | 17.22 | 0.498 | 0.05–0.09 | **new best KID and best DAB error of the run (21:03)**. The learning-rate decay settled the oscillation: realism and stain accuracy are both best at the end, so the epoch-35 trade-off disappeared. `G_best_val.pt` = `G_final.pt` (weights checked identical), so `asp256_final` on test is a duplicate of `asp256` (it costs ~1 h; left in place rather than editing the script while bash runs it, and it doubles as a determinism check). Training finished cleanly (`train exit 0`) at 21:03; the evaluation chain started automatically |

**First attempt `asp256d5` (5-layer discriminator): collapsed and stopped at epoch 20.** Checkpoints are kept in `checkpoints/asp256d5_seed42/`, the log in `logs/asp256d5_train.log`.

| epoch | val KID | block DAB error | PSNR | SSIM | D loss (epoch mean) |
|---|---|---|---|---|---|
| 5 | 0.136 ± 0.009 | 0.0171 | 16.42 | 0.353 | 0.054 |
| 10 | 0.099 ± 0.008 | 0.0171 | 16.41 | 0.376 | 0.029 |
| **15** | **0.075 ± 0.006** | **0.0165** | **16.73** | **0.397** | 0.005 |
| 20 | 0.276 ± 0.012 | 0.0168 | 14.83 | 0.249 | 0.0007 → 0.0001 |

For reference, the baseline's final checkpoint on val at 50% overlap: KID 0.139, block DAB error 0.0182, SSIM 0.484.
- **Symptom:** from epoch 15 the D loss fell to ~0.0001 and G_gan stuck at exactly 1.000 (LSGAN: D outputs 0 for every fake), so the adversarial signal vanished. The training samples at step 70k are pink/green, H&E-coloured images instead of IHC. The contrastive (NCE) loss alone pulls the output back towards the input's colours. Losses stayed finite, so the NaN guard could not catch it.
- **Cause:** the authors' 5-layer discriminator was built for 512 crops. Its receptive field is 286 px, larger than our 256 crop, so it judges the whole crop at once (a 6×6 output map of near-global views) and wins outright.
- **Fix:** `d_layers: 4`, a receptive field of 142 px with a 14×14 output map and 38% fewer parameters. This keeps the authors' receptive-field-to-crop ratio (142/256 ≈ 286/512). The collapse guard above stops any new collapse early.
- Its epoch-15 `G_best_val.pt` (val KID 0.075) is kept as a fallback and comparison. `after_asp_local.sh` also evaluates it on test as `asp256d5`.

**Smoke test** (80 iterations, 5-layer D; logs `logs/asp256_smoke_bs1.log` and `..._bs4.log`):

| batch | peak VRAM (nvidia-smi) | s/it | 40 epochs |
|---|---|---|---|
| 1 | 1.43 GB | 0.172 | 6.7 h |
| 4 | 4.52 GB | 0.59 | 5.7 h (4× fewer optimizer steps) |

No OOM, so neither a smaller batch nor gradient accumulation was needed. With 4 layers: 0.175 s/it, < 1 GB.

## Next steps

1. **Local ASP run `asp256`** (see "Running now"), then `bash scripts/after_asp_local.sh` and `PHASE3_REPORT.md`. The Kaggle light-copy run is optional now: if it finished, its `asp_light` results can still be compared with `after_asp.sh`.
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
| 2026-11-26 | ASP trains locally on the **full-resolution** BCI copy with **256 crops**, not on the 512 light copy. | It matches the baseline's data, crop size and test inference exactly (1024 px, 256 tiles, 50% overlap), so ASP vs baseline is a like-for-like comparison. Per-iteration cost depends on the crop size, not the image size, so the light copy would not be faster to train. Trade-off: a 256 crop at full magnification sees a 4× smaller field than the authors' 512 crops, which the report must state. |
| 2026-11-26 | Batch 1 (the authors' ASP setting), not batch 4. | Both fit in VRAM (1.4 vs 4.5 GB). Batch 4 saves only ~1 h and makes 4× fewer optimizer steps, a different regime from the published recipe. |
| 2026-11-26 | Test inference: 256 tiles with 50% overlap, fixed before training. No val choice between full-image and tiled inference. | It is the same mode as the baseline. Full-image inference at 1024 suffers from the instance-norm train/test size gap measured on the baseline. |
| 2026-11-26 12:50 | The ASP run `asp256d5` was stopped at epoch 20 after a GAN collapse (val KID 0.075 → 0.276, H&E-coloured outputs). Restarted from scratch with a 4-layer discriminator and a collapse guard. | Rayan's rule: stop on divergence, record the cause, fix it, then restart. The cause is a discriminator sized for 512 crops; see "Running now". A restart from scratch costs about 2 h more than resuming, but warm-starting G with a fresh D would mix two recipes. |
| 2026-11-26 14:50 | The second ASP run continues even though its val DAB error rose at epoch 10 (0.020 → 0.027) while KID improved (0.090 → 0.050). | It is not a divergence: losses are finite and D is balanced. The ASP-weighted decay phase (epochs 30–40) targets exactly this mismatch. The selection criterion (val KID) was fixed before training and is not changed after seeing the results. The report will show DAB error and the classifier next to KID, so a realistic-but-wrong model cannot pass as good. |
| 2026-11-26 | Uncertainty pass on **all 977 test images**, about 7.5 h, overnight 26→27 Nov (Rayan's choice). | It uses the same test set as the baseline's analysis, and a 300-image subset would widen the confidence intervals. The eval script starts by itself after training exits cleanly (log `logs/asp256_eval.log`). |
| 2026-11-26 | The reported model is `G_best_val.pt` (lowest val KID). `G_final.pt` is reported as a comparison. | Fixed before training. Phase 2 showed that block DAB error cannot select checkpoints. |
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
