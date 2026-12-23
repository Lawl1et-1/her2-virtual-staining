# Project state

*Last updated: 2026-12-23 (final check). Keep this file current; it is the hand-over between sessions.*

## Final status (2026-12-23)

**All planned phases (0 to 6) and Phase 3b are done,** and `night-work` was merged into `main` on 2026-12-23 with Rayan's go (fast-forward).

**What the project shows**
- **Works:** ASP generates realistic HER2 IHC from H&E (test KID 0.031, against 0.146 for the baseline).
- **Partly works:** the uncertainty map predicts error better than random, but not better than simply marking brown areas.
- **Doesn't work:** the generated stain does not carry the HER2 level (classifier balanced accuracy 0.29 on generated images, 0.95 on real IHC, chance 0.25). Two fixes were tried in Phase 3b, and both failed criteria fixed beforehand:

| | C1 brown rises with level | C2 classifier ≥ 0.45 | C3 KID ≤ 0.037 | C4 block DAB err ≤ 0.0171 | outcome |
|---|---|---|---|---|---|
| a: registration (`asp256reg`, epoch 35) | FAIL (ρ 0.137, gap 0.0018, not increasing) | FAIL (0.365) | PASS (0.022) | FAIL (0.0175) | no effect |
| b: DAB term (`asp256dab`, epoch 5, stopped at 15) | FAIL (ρ 0.040, gap 0.0002) | FAIL (0.292) | FAIL (0.088) | PASS (0.0165) | no effect |

**Final check (2026-12-23)**
- **Tests:** 41 of 41 pass.
- **Full demo on this PC:** `run_demo.bat` starts it on http://localhost:8501. Fixed: the browser used to open after a fixed 8 s, too early for a slow first start; it now opens once the app answers.
- **Website:** https://lawl1et-1.github.io/her2-virtual-staining/ (GitHub Pages from `docs/` on `night-work`). All 62 files load and match `docs/`, and the headline numbers match `results/`. Deleting `night-work` would take it down.
- **Public history:** no secrets, tokens, weights, dataset archives or personal paths in any pushed commit.

**Decisions that stand (Rayan, 2026-11-28)**
- The demo stays on the current ASP model; run a (`asp256reg`) is not used in it.
- The crop-level classifier run is not started. It stays a documented option (cost and risks under "Next steps").
- Streamlit stays pinned at 1.67.0.

**Still open**
1. **BCI example images are public** (60 on the website, plus the figures in `results/`). The licence allows non-commercial use with a citation but says nothing about redistributing images. If in doubt, ask the BCI authors (contacts are in the dataset's README).
2. **Backup:** the weights and precomputed outputs (`checkpoints/`, `results/precomputed/`) are kept out of git, so GitHub has no copy. Make sure there is one besides this PC.
3. **When presenting:** say plainly that the generated stain does not carry the HER2 level. The 3+ example is in `results/figures/examples_asp256.png`.

**Goal:** H&E → HER2 IHC virtual staining on BCI, with an uncertainty map that shows where the generated image is unreliable, and a check that the map really flags errors. The jury mostly judges the **demo**.

**Branches:**
- Work happens on `night-work`; `main` only moves by a merge that Rayan has approved (last one: 2026-12-23). Keep `night-work`: the website is served from its `docs/` folder.
- `origin/night-work` was pushed on 2026-11-26 at 00:40 (Rayan authorized pushes to `night-work` for the overnight session). Identity checked before the push: git user Rayan, GitHub account Lawl1et-1. `main` is untouched. Pushed again on 2026-11-27 ~06:30 with the Phase 3 results (same identity check; the first try failed with "remote end hung up" and went through with a larger `http.postBuffer`).

## Per phase

| phase | status | where |
|---|---|---|
| 0. Exploration / plan | done | `PHASE0_REPORT.md` |
| 1. Data pipeline | done: index, leakage-safe splits, paired augmentations, misalignment analysis | `src/her2vs/data/`, `PHASE1_REPORT.md` |
| 1b. Light copy (Plan B) | done: `data/raw/BCI_light512.zip`, 1.27 GB, complete (4,873 + 4,873), 512 px JPEG q95 4:4:4. Loader falls back from `.png` to `.jpg` | `data/make_light_copy.py` |
| 2. Baseline Pyramid Pix2Pix | trained locally (GTX 1660 Ti, FP32, 256 crops, 100 epochs). Weak: GAN collapse from epoch ~32; generated images lose the HER2 level (classifier at chance) | `PHASE2_REPORT.md` |
| 3. ASP + dropout, MC Dropout uncertainty, ensemble flag (off) | **done**: trained locally (`asp256`, 40 epochs, 4-layer D), selected epoch 40 by val KID. Test: KID 0.031 (baseline 0.146), block DAB error 0.0168 (0.0190), but the brown amount is flat across HER2 levels | `PHASE3_REPORT.md`, `configs/asp_local256.yaml` |
| 3b. Uncertainty analysis (oracle / random / predicted-DAB references, bootstrap CIs) | done for both. Baseline (TTA only): does **not** predict error. ASP (MC Dropout × flip, 977 images): within-image ρ 0.18 [0.15, 0.21], but mostly tracks predicted brown (ρ 0.66; AURG 0.095 vs 0.157 trivial); image-level AUROC for misread HER2 0.45 | `src/her2vs/eval/uncertainty_analysis.py`, `PHASE3_REPORT.md` |
| 4. HER2 classifier | trained on real IHC (bal. acc 0.95 on real test). Generated images of both models score at chance (ASP bal. acc 0.29, κ 0.01; baseline 0.25). Report: confusion matrix, per-level recall/precision/F1, agreement with the score on the real pair, and the uncertainty link (AUROC of uncertainty for misclassified images, overall and per level, error rate by uncertainty tercile) | `src/her2vs/classifier.py` |
| 5. Demo (Streamlit) | works on the precomputed results of ASP (default) and the baseline: slider, uncertainty overlay with opacity, re-check boxes, HER2 score with confidence, banner, live upload mode. Jury polish done: a "how to read" panel, readable model names, automatic typical/best/worst case per HER2 level (only tissue-rich, well-corresponding pairs), a side-by-side model comparison, and a sidebar model card | `app/app.py`, `app/demo_utils.py`, `results/demo/test_tissue.csv` |
| 6. README + figures | README has the measured results of both models (incl. negative ones); figures for ASP and the baseline | `README.md`, `results/figures/` |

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

## Phase 3b run a `asp256reg` (registration): started 2026-11-27 16:43 with Rayan's go, finished 2026-11-28 00:45

- Command: `.venv/Scripts/python -m her2vs.train_asp --config configs/asp_reg256.yaml >> logs/asp256reg_train.log 2>&1`. It runs as a detached Windows process; checkpoints are in `checkpoints/asp256reg_seed42/`.
- **If the PC shuts down:** rerun the same command from the repo root. It resumes from `latest.pt`, which is saved every 250 iterations.
- Only change vs `asp256`: 818 pairs are warped onto their H&E, 1,241 are used as they are, and 2,814 get no paired losses. The GAN and unpaired PatchNCE still see every pair. Same seed, 40 epochs, val-KID selection and collapse guard.
- Measured: 0.17 s/it. **Expected end: about 00:45 on 28 Nov** (6.5 h training + 8 val passes).
| val (200 img, in-training) | KID | block DAB err | gen. DAB 0 / 1+ / 2+ / 3+ | ρ(level, gen. DAB) | `asp256` / run b at same epoch (KID) |
|---|---|---|---|---|---|
| epoch 5 (17:42) | 0.072 | 0.0181 | 0.017 / 0.017 / 0.017 / 0.018 | 0.04 | 0.090 / 0.085 |
| epoch 10 | 0.060 | 0.0192 | 0.014 / 0.014 / 0.014 / 0.015 | 0.08 | 0.050 / 0.090 |
| epoch 15 | 0.061 | 0.0170 | 0.018 / 0.019 / 0.019 / 0.019 | 0.10 | 0.039 / 0.109 |
| epoch 20 (20:55) | 0.034 | 0.0170 | 0.019 / 0.020 / 0.020 / 0.021 | 0.21 | 0.032 / stopped |
| epoch 25 (21:45) | 0.044 | 0.0167 | 0.019 / 0.020 / 0.020 / 0.021 | 0.15 | 0.036 / stopped |
| epoch 30 | 0.041 | 0.0165 | 0.020 / 0.021 / 0.021 / 0.022 | 0.20 | 0.035 / stopped |
| epoch 35 | **0.018** | 0.0175 | 0.024 / 0.026 / 0.026 / 0.027 | 0.18 | 0.040 / stopped |
| epoch 40 | 0.025 | 0.0167 | 0.020 / 0.022 / 0.022 / 0.022 | 0.18 | 0.030 / stopped |

- **Formal val decision (390 images, the same protocol) for the best checkpoint (epoch 35): NO EFFECT on the HER2 level, plus a realism gain and a small loss elsewhere.**
  - C1 fails: generated DAB per level is 0.025 / 0.026 / 0.026 / 0.027, not strictly increasing; ρ is 0.137 [0.033, 0.233] against 0.105 for the current model; the 3+ − 0 gap is 0.0018 (bar ≥ 0.011).
  - C2 fails: classifier balanced accuracy is 0.365 [0.307, 0.419], against 0.362 for the current model.
  - C3 passes: KID is **0.022 ± 0.004**, against 0.032 for the current model; FID is 81.4 against 89.3.
  - C4 fails narrowly: block DAB error is 0.0175 (bar ≤ 0.0171); the current model has 0.0166.
  - Also worse: PSNR 15.95 against 17.45, and SSIM 0.351 against 0.506. Fewer pairs get paired losses, so pixel fidelity drops.
  - Test is not run, as the plan says. Files: `results/asp256reg/summary_val.json`, `per_image_val.csv` and `results/classifier/pred_asp256reg_val.csv`.

- Epochs 10–20: no divergence. KID keeps improving, unlike run b, and is level with `asp256` at epoch 20. D loss stays low (about 0.005–0.01) but steady. For the first time, ρ(level, gen. DAB) has moved, from 0.04 to 0.21. The 3+ − 0 gap is still small (0.0015; C1 needs 0.011). The final decision uses the full val run after epoch 40.

- Epoch 5: the best realism of the three runs at this point. Generated DAB is flat and paler than in `asp256`. Median D loss in epochs 2–4 was about 0.02, lower than `asp256` (0.07–0.11) and similar to run b, so it is watched at epoch 10.
- Same watch as run b: stop on a sustained KID rise with D close to 0 or pink-tinted samples. After training: full val evaluation, classifier on val (`--ckpt checkpoints/her2_classifier/best.pt`), then the C1–C4 decision. Test only if it passes.

## Phase 3b run b `asp256dab` (DAB term): started 2026-11-27 10:50 with Rayan's go, STOPPED 16:02 at epoch 15

- Command: `.venv/Scripts/python -m her2vs.train_asp --config configs/asp_her2dab256.yaml`; log `logs/asp256dab_train.log`; checkpoints `checkpoints/asp256dab_seed42/`. **If the PC shuts down:** `latest.pt` is saved every 250 iterations (about 50 s), so at most about a minute of training is lost. Rerun the same command from the repo root and it resumes from `latest.pt` (append to the log with `>>` so the earlier lines are kept). Nothing else needs redoing.
- Only change vs `asp256`: `lambda_her2: 50` × |mean DAB(generated crop) − mean DAB(real crop)|. Same seed, 40 epochs, val-KID selection, collapse guard.
- Measured: 0.19 s/it, < 1 GB VRAM; weighted HER2 term 0.15–1.7 in the first 200 iterations. **Expected end of training: about 20:00 on 27 Nov** (7.5 h + 8 val passes).
- Each val line now also logs the generated mean DAB per level (`dab_fake_L0..3`) and its Spearman ρ with the level, to follow criterion C1 during training. The decision itself uses the full 390-image val evaluation after training (`PHASE3B_PLAN.md`, section 3).
- After training: `evaluate_translation --split val` + classifier on val, then the C1–C4 decision. Test only if it passes.

| val (200 img, in-training) | KID | block DAB err | gen. DAB 0 / 1+ / 2+ / 3+ | ρ(level, gen. DAB) | `asp256` at same epoch (KID, DAB err) |
|---|---|---|---|---|---|
| epoch 5 (12:00) | 0.085 | 0.0165 | 0.023 / 0.023 / 0.023 / 0.023 | 0.04 | 0.090, 0.020 |
| epoch 10 (14:43) | 0.090 | 0.0170 | 0.021 / 0.021 / 0.021 / 0.022 | 0.07 | 0.050, 0.027 |
| epoch 15 (16:00) | 0.109 | 0.0167 | 0.022 / 0.023 / 0.023 / 0.024 | 0.09 | 0.039, 0.017 |

- **Stopped at 16:02 (epoch 15, step 52,800) as a slow divergence,** under Rayan's rule. Nothing was deleted: `latest.pt`, `G_epoch010.pt` and `G_best_val.pt` (epoch 5) are kept, and the run can be resumed. The evidence:
  - val KID got worse at every check (0.085 → 0.090 → 0.109), while `asp256` improved over the same epochs (0.090 → 0.050 → 0.039);
  - SSIM fell from 0.39 to 0.30;
  - median D loss fell to 0.0005 in epoch 15, against about 0.01–0.025 for `asp256`;
  - the step-52000 samples take on an H&E-pink tint, the same first sign as the `asp256d5` collapse.
- The level signal it was meant to create did not appear: ρ(level, generated DAB) was 0.04 → 0.07 → 0.09, still below the current model's 0.105, and the 3+ − 0 gap was 0.002 (C1 needs ≥ 0.011).
- **Likely cause.** The recipe is identical to `asp256` apart from the DAB term, and D started winning from epoch 4. The per-crop target is the mean DAB of a real crop that, for about 70% of pairs, shows different tissue (registration check). It therefore tells G to shift the colour of the whole crop up or down more or less at random. A global colour drift is easy for D to spot, while it carries no level information. That fits both the weaker realism and the absence of a level signal.
- **Formal val decision (390 images, the same protocol as the reference) for the epoch-5 best checkpoint: NO EFFECT.**
  - C1 fails: generated DAB per level is 0.023 / 0.023 / 0.023 / 0.023; the 3+ − 0 gap is 0.0002; ρ is 0.04 [−0.06, 0.13], against 0.105 for the current model.
  - C2 fails: classifier balanced accuracy is 0.29 [0.23, 0.34], against 0.36 for the current model; it predicts 0 for 62% of images.
  - C3 fails: KID is 0.088 ± 0.009 (bar ≤ 0.037); FID is 131.7.
  - C4 passes: block DAB error is 0.0165 (bar ≤ 0.0171).
  - Files: `results/asp256dab/summary_val.json`, `per_image_val.csv` and `results/classifier/pred_asp256dab_val.csv`. Test is not run, as the plan says.

- Epoch 10: KID did not improve (`asp256` had dropped to 0.050 by this point). This is not a collapse: the guard trips at 0.17, losses are finite, and the step-34000 samples look like plausible IHC, close to `asp256`'s. The run continues to 40 epochs as planned; checkpoint selection is by val KID, so a weaker realism shows up directly in C3. Generated DAB is still flat across levels.

- **12:43: the run stopped** when the shell session that launched it closed. There was no training error and no traceback. Between about 12:15 and 12:43 it had also slowed from 0.20 to 0.62 s/it, cause unknown. **Resumed at 13:57** from `latest.pt` (step 24,500, epoch 7) as a detached Windows process, so it no longer depends on the session. It runs at 0.22 s/it, and the new expected end of training is **about 22:00 on 27 Nov**.
- Epoch 5: realism on track with `asp256`, no level signal yet (flat DAB). Mean D loss in epoch 4 was 0.042, lower than `asp256` (0.10); watched as a possible early sign of the D overpowering G (the collapse guard is the hard stop).

## ASP run `asp256` (finished 2026-11-26 21:03; evaluation finished 2026-11-27 06:00)

**Local ASP training, run `asp256` (second attempt, 4-layer discriminator).** Started 2026-11-26 12:55 after the first attempt collapsed (see below). Rayan asked to train locally instead of on Kaggle; nothing was uploaded to Kaggle.
- Command: `.venv/Scripts/python -m her2vs.train_asp --config configs/asp_local256.yaml`; log `logs/asp256_train.log`; checkpoints `checkpoints/asp256_seed42/`.
- Setup: full-resolution BCI, random 256 px crops, FP32, batch 1, 4-layer discriminator, 40 epochs × 3,506 iterations, ensemble off, collapse guard at 2× best val KID (never triggered).
- Measured: 0.175 s/it, VRAM < 1 GB, 8 h 08 min wall time including 8 val passes. No NaN, no collapse.
- Evaluation: `bash scripts/after_asp_local.sh` started automatically and finished at 06:00 (log `logs/asp256_eval.log`, exit 0). Results and their reading: **`PHASE3_REPORT.md`**.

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

1. Merge `night-work` into `main`: done on 2026-12-23.
2. **Demo rehearsal with ASP:** check the typical cases per HER2 level and the side-by-side baseline vs ASP. Say plainly that the generated stain does not carry the HER2 level, and that two fixes were tried and failed (Phase 3b; the note is in the demo's "How to read" panel and in the README).
3. **Next option, not started (Rayan decided on 2026-11-28 not to run it for now; kept as a documented option): a crop-level HER2 classifier used as a frozen loss term** (`her2_term: classifier` already exists in `src/her2vs/models/her2_term.py`).
   - **Cost:** about 1 h to train a separate crop-level classifier on real IHC 256 px crops (it must be a different model from the evaluation classifier). Then about 8 h of GPU for a 40-epoch ASP run, plus 30 min for the val decision. Roughly one night.
   - **Why it may not work:**
     - Labels are per slide. Many 256 px crops of a 3+ slide show stroma or negative tumour, so the crop classifier learns noisy targets, and so would the generator.
     - A classifier gradient is easy to satisfy with texture or colour artefacts that fool it but don't look like membrane staining (adversarial-style shortcuts). That can raise the C2 score without real staining, which is why C2 would have to be read with a *different* classifier.
     - Run b showed that a global push on colour makes the discriminator win and realism degrade. A classifier term could do the same.
     - Phase 3b points to a deeper cause: misalignment at cell level and slide-level labels. A loss term on a crop does not fix either.
   - Other options, also not started: training on larger fields; the 3-model ensemble for whole-image uncertainty.
4. Optional: the Kaggle light-copy run (`asp_light`), if it finished, can still be compared with `scripts/after_asp.sh`.

## Decisions log

| when | decision | why |
|---|---|---|
| 2026-12-23 | Rayan approved merging `night-work` into `main`; done as a fast-forward. GitHub Pages stays on `night-work`. | The repo is public and `main` is its default branch, but it still showed the old README with results pending. |
| 2026-12-23 | Final check: `run_demo.bat` waits until the app answers before it opens the browser. The top of this file is now the final status; the 2026-11-28 morning report it replaces is in the git history. | A first start took about 48 s, and the browser opened after 8 s, so it would have shown a connection error on demo day. |
| 2026-11-28 | Rayan: the demo stays on the current ASP model (run a is not used); the crop-level classifier run is not started and stays a documented option; Streamlit stays pinned at 1.67.0. | Rayan's call after the morning report. |
| 2026-11-29 | The separate demo repo was deleted and the main repo made public (both by Rayan, not in this session). Rayan chose to serve the website from the main repo: GitHub Pages from `docs/` on `night-work`. Image file names no longer contain `+` (Rayan reported that best/worst didn't work; `+` in URLs is a known server pitfall), and the page shows loading and error states when switching cases. | Pages is free on a public repo. `night-work` keeps the rule that only `night-work` is pushed. This puts ~12 MB of downscaled BCI images (60 files, non-commercial, cited) into the code repo's history, accepted by Rayan's choice. |
| 2026-11-28 | Rayan asked for the website to be deployed on GitHub. It is published as a static GitHub Pages site in a **separate public repo**, `Lawl1et-1/her2-virtual-staining-demo`, with 12 test cases, BCI images downscaled to 640 px, and the BCI citation and non-commercial note on the page. | GitHub Pages can't run Streamlit. Pages on the private code repo needs a paid plan. A separate repo keeps the code, the weights and the full dataset private, and keeps data out of the code repo's history. The BCI licence allows non-commercial use with a citation. |
| 2026-11-28 | Rayan: deploy by running the demo on this PC, not on a public host. Added `run_demo.bat`: headless Streamlit, so the first-run e-mail prompt can't block it, with the browser opened by the script; if port 8501 is already in use it opens the running demo instead of starting a second one. | Nothing gets published. It's the setup already checked end to end. |
| 2026-11-28 | Deployment to a public host is not done without Rayan's explicit go on what may be published. | The demo needs BCI images (H&E and real IHC), precomputed outputs (`results/precomputed/`) and the classifier weights. All are kept out of git by the project rules, and a hosted demo would publish them. |
| 2026-11-27 | Rayan reviewed the Phase 3b success criteria and kept all of them as written in `PHASE3B_PLAN.md` (noise margins for KID / block DAB error, classifier ≥ 0.45, all three DAB-vs-level parts). | Fixed before any run. |
| 2026-11-27 | Phase 3b success bar for the classifier is set against the current model on val (≥ 0.45), not against chance (0.25). | The current ASP already scores 0.36 [0.30, 0.43] on val (0.29 on test): val shares slides with train, so "beats 0.25" would pass an unchanged model. |
| 2026-11-27 | Candidate a warps a pair only if it beats the registered mismatched control AND raises 8 px NCC by > 0.02. | Registration also lifts random pairs (control median NCC at 32 px: -0.01 -> 0.32), and some large shifts pass at tissue scale while cell-scale NCC drops. |
| 2026-11-27 | Candidate b uses a DAB-amount term against the real crop, not the evaluation classifier as a loss. | A loss from the judge would train the generator to please it; the DAB term needs no extra model and tolerates misalignment inside the crop. |
| 2026-11-27 06:10 | ASP is reported as: realism works, block DAB error partly, HER2 level **does not**. The headline is not KID. | Mean brown of ASP outputs is flat across levels (0.027 → 0.030 for 0 → 3+, real IHC 0.015 → 0.050) and the classifier reads generated images at chance (κ 0.01). Leading with the 4.7× KID gain would oversell a model that does not predict HER2. |
| 2026-11-27 06:10 | The uncertainty map is reported as "partly works": better than the baseline's, but mostly a brown-area detector. | Within-image ρ 0.18 with a CI excluding 0, but the partial correlation given predicted brown is 0.02–0.04 and predicted brown beats it on all pairs (AURG 0.157 vs 0.095). The slight lead on well-corresponding pairs (0.064 vs 0.053) has no CI and is not claimed. |
| 2026-11-26 21:05 | `asp256_final` was left in the eval script although it equals `asp256` (weights checked identical). | Editing a bash script while bash is running it can corrupt the run. The cost was ~1 h of an overnight job, and identical outputs confirm the evaluation is deterministic. |
| 2026-11-26 20:05 | Epoch 35 (best DAB error, PSNR, SSIM at the time, worse KID) was not switched in as the reported model. | The selection rule was fixed before training; switching after seeing val numbers is selecting by hand. In the end epoch 40 was best on both. |
| 2026-11-25 night | Phase 4 and 5 were already built, so the overnight work filled gaps instead of rewriting them. | Rewriting tested code the night before the demo adds risk and gains nothing. |
| 2026-11-25 night | Per-level recall/precision/F1 are added to the classifier metrics. | A single balanced accuracy hides which HER2 level the generator destroys. The baseline mostly collapses to one level. |
| 2026-11-25 night | The uncertainty ↔ misclassification analysis is now a pure function, `uncertainty_link`, with unit tests. It adds the error rate per uncertainty tercile. | The analysis can be tested without data, and the terciles are a number the jury can read ("high-uncertainty images are wrong X% of the time vs Y%"). |
| 2026-11-25 night | **No fake placeholder uncertainty maps** in the demo. When a precomputed map is missing, the demo offers a sidebar button that computes the real map (MC Dropout × flip, 16 samples) if the weights are present. Otherwise it says why there is none. | Every baseline test image already has real maps (only the epoch-30 baseline has none). A made-up map shown as "uncertainty" in a medical demo would mislead. |
| 2026-11-25 night | Headless Streamlit smoke tests (`tests/test_app.py`) cover every model, case picker and slider. They are skipped when the precomputed results are absent. | The demo is what gets judged, so a crash on stage is the worst outcome. |
| 2026-11-25 night | `st.components.v1.html` (used for the slider) is kept even though Streamlit prints a deprecation warning. | It still works in the installed 1.67. Changing to `st.iframe` the night before risks breaking the slider. Revisit only when Streamlit is upgraded. |
| 2026-11-26 | ASP trains locally on the **full-resolution** BCI copy with **256 crops**, not on the 512 light copy. | It matches the baseline's data, crop size and test inference exactly (1024 px, 256 tiles, 50% overlap), so ASP vs baseline is a like-for-like comparison. Per-iteration cost depends on the crop size, not the image size, so the light copy would not be faster to train. Trade-off: a 256 crop at full magnification sees a 4× smaller field than the authors' 512 crops, which the report must state. |
| 2026-11-26 | Batch 1 (the authors' ASP setting), not batch 4. | Both fit in VRAM (1.4 vs 4.5 GB). Batch 4 saves only ~1 h and makes 4× fewer optimizer steps, a different regime from the published recipe. |
| 2026-11-26 | Test inference: 256 tiles with 50% overlap, fixed before training. No val choice between full-image and tiled inference. | It is the same mode as the baseline. Full-image inference at 1024 suffers from the instance-norm train/test size gap measured on the baseline. |
| 2026-11-28 ~02:00 | Pinned `streamlit==1.67.0` in `requirements.txt`. | The demo slider uses `st.components.v1.html`, which Streamlit warns "will be removed after 2026-06-01". 1.67.0 is the version the demo was checked with tonight, and an unpinned reinstall could break the slider in front of the jury. |
| 2026-11-28 ~02:00 | Added a headless test for the "Compute the uncertainty map" button. | It is the only demo path that runs the generator on demand, and no test covered it. Checked tonight: 22 s, 26 boxes, no exception. |
| 2026-11-28 ~02:00 | The Phase 3b note in the demo sits inside the "How to read this demo" panel, not as a new banner. | The jury sees one banner (research prototype). A second warning block would dilute it, and the panel is where readers look for what the model can and cannot do. |
| 2026-11-28 ~02:00 | The crop-level classifier run was not started. It is recorded as the next option with its cost and risks. | Rayan's instruction. The same reasons that made a and b fail (slide-level labels, cell-level misalignment) apply to it as well. |
| 2026-11-28 ~01:40 | Rayan's brief said the "run b verdict" was due around 01:15. The verdict due then was run a's (`asp256reg`); run b's was already in. Both are written up criterion by criterion. | Rayan said not to wait for answers, and covering both satisfies the instruction under either reading. |
| 2026-11-28 01:20 | Phase 3b run a is reported as no effect on the HER2 level (C1 and C2 fail). Its better KID is reported as a side result, not as a success. The current ASP model stays the reported model and stays in the demo. | These are the criteria fixed before the runs. a+b was planned only if both passed, so it is not run. Switching the demo to `asp256reg` would trade pixel fidelity and DAB error for realism, without the level gain. That is Rayan's call. |
| 2026-11-27 16:02 | Phase 3b run b (`asp256dab`) was stopped at epoch 15 instead of being run to 40 epochs. It is not restarted with a fix until Rayan says so. | Rule: stop on divergence. Val KID got worse at three checks in a row while the same recipe without the term improved, D was close to 0, and the samples took on a pink tint. C1 had not started to move (ρ 0.09). Even at its best epoch the run is far from C3 (0.085 vs ≤ 0.037), so the remaining 5.5 h of GPU would not change the verdict. Any fix, such as a smaller λ or the term only on registered pairs, changes the plan, and Rayan decides. |
| 2026-11-26 12:50 | The ASP run `asp256d5` was stopped at epoch 20 after a GAN collapse (val KID 0.075 → 0.276, H&E-coloured outputs). Restarted from scratch with a 4-layer discriminator and a collapse guard. | Rayan's rule: stop on divergence, record the cause, fix it, then restart. The cause is a discriminator sized for 512 crops; see "Running now". A restart from scratch costs about 2 h more than resuming, but warm-starting G with a fresh D would mix two recipes. |
| 2026-11-26 14:50 | The second ASP run continues even though its val DAB error rose at epoch 10 (0.020 → 0.027) while KID improved (0.090 → 0.050). | It is not a divergence: losses are finite and D is balanced. The ASP-weighted decay phase (epochs 30–40) targets exactly this mismatch. The selection criterion (val KID) was fixed before training and is not changed after seeing the results. The report will show DAB error and the classifier next to KID, so a realistic-but-wrong model cannot pass as good. |
| 2026-11-26 | Uncertainty pass on **all 977 test images**, about 7.5 h, overnight 26→27 Nov (Rayan's choice). | It uses the same test set as the baseline's analysis, and a 300-image subset would widen the confidence intervals. The eval script starts by itself after training exits cleanly (log `logs/asp256_eval.log`). |
| 2026-11-26 | The reported model is `G_best_val.pt` (lowest val KID). `G_final.pt` is reported as a comparison. | Fixed before training. Phase 2 showed that block DAB error cannot select checkpoints. |
| 2026-11-26 00:35 | The baseline's uncertainty is reported as a negative result, and the morning summary keeps it that way. | The 50% rerun confirms the 25% one. Errors are *lower* in high-uncertainty images (69% → 47% from low to high tercile) because the classifier reads brown images as 2+. Presenting the map as useful would be dishonest. |
| 2026-11-25 night | No local GPU job was started while the baseline rerun used the GPU. All new code was tested on CPU. | Rule: one GPU job at a time. |

## Rules

- **No AI-assistant names or attribution anywhere in the repo,** commit messages included.
- No data or weights in git. Only exception, by Rayan's choice: the website's 60 downscaled example images in `docs/img/`.
- No Kaggle or GitHub upload, start or publish without Rayan's confirmation.
- No push to `main` without Rayan's go.
- Local GPU: FP32 only (GTX 16xx), one GPU job at a time.
- Results go in the README only once measured, including negative ones.
- Choices are made on val and fixed before looking at test.
