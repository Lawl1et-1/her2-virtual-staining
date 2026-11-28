# Phase 3 report: ASP + MC Dropout (main model), trained locally

> Research prototype, not a diagnostic tool. Nothing below is clinically validated.

## Setup

**Model and training**
- ASP (Adaptive Supervised PatchNCE, Li et al. MICCAI 2023) with dropout 0.5 in the generator. The dropout is kept on at test time for MC Dropout.
- Trained on the local GTX 1660 Ti: FP32, batch 1, random 256 px crops of the full-resolution BCI images, 40 epochs. The learning rate decays linearly from epoch 30, and the ASP weighting schedule follows the paper. Config: `configs/asp_local256.yaml`.
- Discriminator: 4-layer PatchGAN with a 142 px receptive field. That is roughly the authors' receptive-field-to-crop ratio (286 px on 512 crops).

**Model selection**
- The test checkpoint is the epoch with the lowest val KID (200 val images, every 5 epochs). This rule was fixed before training.
- It picked **epoch 40**, which is also the last epoch: `G_best_val.pt` and `G_final.pt` have identical weights. So `results/asp256_final` duplicates `results/asp256` (same numbers, which doubles as a determinism check).

**Evaluation**
- Same test set and inference as the baseline: 977 full-resolution test pairs, 256 px tiles with 50% Hann overlap, and the same metrics, classifier and uncertainty analysis. The numbers are directly comparable with `PHASE2_REPORT.md`.
- Uncertainty: 8 MC Dropout passes × {identity, horizontal flip} = 16 samples per image, all 977 test images. The uncertainty is the per-pixel std of the DAB (brown) channel.

### First attempt: collapsed

The first attempt (`asp256d5`) used a 5-layer discriminator. Its receptive field was 286 px, so it saw the whole 256 crop.

- It collapsed at epoch ~17: val KID went from 0.075 to 0.276, the outputs became H&E-coloured, D loss reached 0.0001 and G_gan stuck at 1.0.
- It was stopped, and its val-selected epoch 15 was kept for comparison.
- **Fix:** the second run uses the 4-layer discriminator and a collapse guard, which stops training if val KID exceeds 2 × its best. The guard never triggered. Details are in `PROJECT_STATE.md`.

## Results on the test split

| model | block DAB error ↓ | DAB mean corr ↑ | PSNR | SSIM | KID ↓ | FID ↓ |
|---|---|---|---|---|---|---|
| **ASP, epoch 40 (val-KID selected)** | **0.0168** | 0.28 | **17.78** | **0.511** | **0.031 ± 0.005** | **67.8** |
| ASP first attempt, epoch 15 (5-layer D) | 0.0173 | 0.15 | 16.56 | 0.404 | 0.078 ± 0.008 | 110.7 |
| baseline Pyramid Pix2Pix, final (epoch 100) | 0.0190 | **0.36** | 16.35 | 0.490 | 0.146 ± 0.009 | 179.4 |
| baseline, epoch 30 (before its collapse) | 0.0168 | 0.37 | 16.86 | 0.478 | 0.100 ± 0.007 | 137.6 |
| control: real IHC of another pair, same HER2 level | 0.0239 | 0.20 | 15.26 | 0.411 | – | – |
| well-corresponding pairs only: ASP / baseline final | 0.0143 / 0.0160 | 0.25 / 0.26 | 18.10 / 16.67 | 0.556 / 0.543 | | |

**Per HER2 level: block DAB error and mean brown (DAB) intensity per image**

| level (n) | DAB error, ASP | DAB error, baseline | mean DAB, ASP | mean DAB, baseline | mean DAB, real IHC |
|---|---|---|---|---|---|
| 0 (38) | 0.0137 | **0.0062** | 0.027 | 0.013 | 0.015 |
| 1+ (235) | 0.0122 | **0.0101** | 0.029 | 0.014 | 0.021 |
| 2+ (446) | **0.0128** | 0.0150 | 0.030 | 0.013 | 0.026 |
| 3+ (258) | **0.0283** | 0.0358 | 0.030 | 0.015 | 0.050 |

Files:
- per-image values: `results/asp256/per_image_test.csv`;
- example grids: `results/asp256/grid_{best,worst}_test.jpg`;
- typical case per level: `results/figures/examples_asp256.png`;
- summary bars: `results/figures/metrics_summary.png`.

## HER2 classifier on the generated images (Phase 4)

The classifier is trained on real IHC only. On the real test IHC it reaches 95% accuracy (balanced 0.95, quadratic kappa 0.94), so it can read the HER2 level when the stain carries it.

| images scored | accuracy | balanced acc. | macro F1 | quadratic κ | within ±1 level | recall 0 / 1+ / 2+ / 3+ | same level as on the real pair |
|---|---|---|---|---|---|---|---|
| real IHC | 0.95 | 0.95 | 0.95 | 0.94 | 0.99 | 0.97 / 0.91 / 0.98 / 0.95 | – |
| **ASP, epoch 40** | 0.29 | **0.29** | **0.25** | 0.01 | 0.76 | 0.16 / 0.47 / 0.18 / 0.33 | 29% |
| ASP first attempt, epoch 15 | 0.25 | 0.32 | 0.23 | 0.11 | 0.68 | 0.50 / 0.18 / 0.16 / 0.43 | 25% |
| baseline, final | 0.42 | 0.25 | 0.17 | -0.02 | 0.88 | 0.11 / 0.00 / 0.90 / 0.00 | 44% |
| baseline, epoch 30 | 0.31 | 0.26 | 0.20 | 0.04 | 0.81 | 0.03 / 0.75 / 0.26 / 0.02 | 32% |

Chance balanced accuracy is 0.25. On ASP images the classifier's mean confidence is 0.83 but its accuracy is 0.29, so calibration error (ECE) is 0.54.

Files: `results/classifier/report_asp256_test.json` and `confusion_asp256_test.png`. The other rows are computed from the `pred_*_test.csv` files with `her2vs.classifier.metrics`.

## Does the uncertainty map flag the errors?

Same analysis as for the baseline: 968 test images with tissue, about 200k blocks of 64 px, and bootstrap CIs over images.

| subset | Spearman, pooled blocks [95% CI] | within-image median [95% CI] | partial ρ given predicted DAB | AURG: uncertainty | AURG: predicted DAB (trivial) |
|---|---|---|---|---|---|
| ASP, all | 0.073 [0.037, 0.104] | 0.177 [0.150, 0.208] | 0.018 | 0.095 | **0.157** |
| ASP, well-corresponding | 0.015 [-0.038, 0.077] | 0.234 [0.192, 0.259] | 0.041 | **0.064** | 0.053 |
| baseline, all | -0.024 [-0.066, 0.024] | -0.022 | -0.051 | 0.10 | 0.14 |
| baseline, well-corresponding | -0.074 [-0.143, 0.003] | 0.017 | -0.087 | 0.01 | 0.08 |

The correlation between uncertainty and predicted brown intensity is 0.66 for ASP (0.18 for the baseline).

**Image level**
- Uncertainty does not flag images whose HER2 score is misread: the AUROC is 0.45, at or below chance.
- The classifier's own low confidence does not flag them either: AUROC 0.51.
- Error rate by uncertainty tercile: 74% (low), 73% (mid), 65% (high).

Figures: `results/figures/uncertainty_asp256.png`, `results/asp256/uncertainty_test/`.

## What works, what partly works, what doesn't

**Works**
- **Realism.**
  - The generated images are far closer to the distribution of real IHC than the baseline's: KID is 0.031 vs 0.146 (4.7× lower) and FID 68 vs 179.
  - PSNR and SSIM are also the best of all runs.
  - The samples look like IHC: haematoxylin counterstain, brown chromogen, no tile seams.
- **Training is stable once the discriminator matches the crop.**
  - After the fix, 40 epochs ran with no collapse and no NaN.
  - The decaying learning rate brought realism and stain error to their best at the same epoch.
  - The val-KID selection rule and the collapse guard worked as designed.
- **The evaluation catches what the headline metric hides.** KID alone would call ASP a large success. The DAB per level, the classifier and the same-level control show below that it is not.

**Partly works**
- **Block DAB error.**
  - It is the best of all runs (0.0168; the baseline's is 0.0190) and well below the same-level control (0.0239).
  - It improves on 2+ and 3+ tissue, but is worse than the baseline on 0 and 1+.
  - ASP puts a light brown wash everywhere, which costs on negative tissue. The baseline put almost no brown anywhere, which happened to suit negative tissue.
- **The uncertainty map is no longer useless, but adds little.**
  - Unlike the baseline's flip-only spread, ASP's MC Dropout uncertainty correlates positively with error within images (median ρ 0.18, CI excluding 0) and beats random ordering.
  - But most of this is "brown areas are risky". The uncertainty is strongly tied to predicted brown (ρ 0.66). Once that is accounted for, the partial correlation is about 0.02–0.04, and on all pairs ranking blocks by predicted brown beats ranking by uncertainty (AURG 0.157 vs 0.095).
  - On the well-corresponding subset, uncertainty is slightly ahead (0.064 vs 0.053). That gap is small and has no CI, so it is not a finding.
- **HER2 score.**
  - The classifier on ASP images is no longer locked on one level: balanced accuracy is 0.29 and macro F1 0.25, against 0.25 and 0.17 for the baseline, which read almost everything as 2+.
  - It is still at chance level, with quadratic kappa 0.01.

**Doesn't work yet**
- **The generated stain does not carry the HER2 level.** This is the central negative result.
  - Mean brown intensity of ASP outputs is flat across levels: 0.027, 0.029, 0.030 and 0.030 for 0, 1+, 2+ and 3+. Real IHC rises from 0.015 to 0.050.
  - The baseline's is flat too, at about 0.014. Neither model has learnt to predict HER2 expression from H&E morphology.
  - ASP has learnt what IHC looks like in general: a diffuse, moderate DAB background. It has not learnt *where* and *how much* the membrane stain should be.
  - In the typical 3+ example (`results/figures/examples_asp256.png`, last row), the real IHC shows strong membrane staining on tumour nests, and the generated image shows only a uniform pale beige.
- **A HER2 score cannot be read from the generated image.**
  - It agrees with the score read from the real pair on only 29% of images.
  - The classifier's confidence on generated images is badly miscalibrated (ECE 0.54). The demo says so next to every score.
- **The uncertainty map cannot warn that a whole image is wrong.** At image level it does not separate misread from correctly read images (AUROC 0.45). MC Dropout measures disagreement between samples of the same model, and the model is consistently wrong about the HER2 level.

## Why, and what could help (not done)

- **Two facts from Phase 1 put a ceiling on all of this:**
  - H&E and IHC are adjacent sections that don't line up at cell level (about 60% of pairs are no better aligned than a random pair);
  - the labels are per slide.

  A pixel-level loss can't teach "this tumour cell is 3+" when the target cell is not at the same place.
- **The 256 px crop is about a quarter of the 1024 px field.** That keeps more global context than the 512 light copy, but the model never sees a whole field.
- **Possible next steps** (each needs a new training run, so none is claimed here; the DAB target and the registration step were tried in Phase 3b, see below, and neither worked):
  - a slide-level or image-level HER2 loss, for example a frozen classifier on the generated image, or a DAB-intensity target per level;
  - training on larger fields;
  - a registration step before the pixel losses;
  - a deep ensemble (3 models) to test whether between-model disagreement flags whole-image errors better than MC Dropout.

## Phase 3b: two attempts to make the stain carry the HER2 level (done; neither worked)

Two of the next steps above were then tried, each in its own 40-epoch run against success criteria fixed on val beforehand (`PHASE3B_PLAN.md`):
- **a:** a registration step before the pixel losses;
- **b:** a per-crop DAB-intensity target.

Test was not used, because neither passed on val.

| criterion (val, 390 images) | threshold | current ASP | b: DAB term | a: registration |
|---|---|---|---|---|
| C1 generated DAB rises with level: strictly increasing, ρ ≥ 0.25, gap 3+ − 0 ≥ 0.011 | all three | ρ 0.105, gap 0.0021 | **FAIL** (ρ 0.040, gap 0.0002, not increasing) | **FAIL** (ρ 0.137, gap 0.0018, not increasing) |
| C2 classifier balanced accuracy | ≥ 0.45 | 0.362 | **FAIL** (0.292) | **FAIL** (0.365) |
| C3 KID | ≤ 0.037 | 0.032 | **FAIL** (0.088) | **PASS** (0.022) |
| C4 block DAB error | ≤ 0.0171 | 0.0166 | **PASS** (0.0165) | **FAIL** (0.0175) |
| outcome | | | no effect | no effect |

- **b** was stopped at epoch 15: realism got worse at every check, and the samples drifted toward H&E colours.
- **a** trained cleanly. It gives the best realism of any model (KID 0.022), at the cost of pixel fidelity (SSIM 0.35 against 0.51) and a slightly higher DAB error.
- In both runs, the generated stain stays almost flat across HER2 levels.

The current ASP model remains the reported and demo model. Details and likely causes are in `PHASE3B_PLAN.md`.

## Files

| what | where |
|---|---|
| config, training log | `configs/asp_local256.yaml`, `logs/asp256_train.log` (not in git) |
| evaluation log | `logs/asp256_eval.log` (not in git) |
| test metrics | `results/asp256/summary_test.json`, `results/asp256d5/summary_test.json` |
| uncertainty maps (demo) | `results/precomputed/asp256/test_uncertainty/` |
| uncertainty analysis | `results/asp256/uncertainty_test/summary.json` |
| classifier | `results/classifier/report_asp256_test.json`, `pred_asp256*_test.csv` |
| weights (not in git) | `checkpoints/asp256_seed42/G_best_val.pt` |
