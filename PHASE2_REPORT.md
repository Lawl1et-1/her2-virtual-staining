# Phase 2 report: Pyramid Pix2Pix baseline (local GTX 1660 Ti)

Run `pyramidp2p_local_seed42` (`configs/pyramidp2p_local.yaml`):
- 256 px random crops of the 1024 images, batch 8, FP32, seed 42.
- 100 epochs (43,800 iterations), at 0.86 s/it on AC power.
- The run was interrupted once by an app restart and resumed from `latest.pt`.
- No NaNs.

Evaluation:
- Test split: 977 pairs, never used for any choice.
- Inference mode chosen on **val**: full image (tile 0) gave val block DAB error 0.0192, 256 px tiles gave 0.0181. So the test runs use tiles.

## Results on the test split

| model | block DAB error ↓ | DAB mean corr ↑ | PSNR | SSIM | KID ↓ | FID ↓ |
|---|---|---|---|---|---|---|
| final (epoch 100), 50% tile overlap | 0.0190 | 0.36 | 16.35 | 0.490 | 0.146 ± 0.009 | 179.4 |
| final (epoch 100), 25% tile overlap | 0.0190 | 0.37 | 16.26 | 0.479 | 0.195 ± 0.011 | 217.7 |
| epoch 30 (before collapse), 50% overlap | **0.0168** | 0.37 | 16.86 | 0.478 | **0.100 ± 0.007** | **137.6** |
| epoch 30 (before collapse), 25% overlap | 0.0169 | 0.37 | 16.76 | 0.472 | 0.105 ± 0.007 | 143.0 |
| control: real IHC of another pair, same HER2 level | 0.0239 | 0.20 | 15.26 | 0.411 | – | – |
| well-corresponding pairs only, 50% overlap (final / epoch 30) | 0.0160 / 0.0141 | 0.26 / 0.30 | | | | |

The 50%-overlap rows are the current default (overlap chosen on val, see *Inference tiling*); the 25% rows are kept for reference. Overlap barely changes the DAB error. It removes the tile seams and lowers KID: from 0.195 to 0.146 for the final checkpoint, and from 0.105 to 0.100 for epoch 30.

Per-image values are in `results/<name>/per_image_test.csv`. Per-level errors and the well-corresponding threshold are in `summary_test.json`.

## What this means

**Works**
- The pipeline runs end to end: train, resume, val-based inference choice, test evaluation with a control, and distribution metrics.
- Both checkpoints have a lower block DAB error than the same-level control. So the output carries *some* tissue-specific DAB information beyond "an IHC-looking image of the right level".

**Partially works**
- The margin over the control is small, about 0.005–0.007 in optical density.
- Generated images contain little DAB, even for HER2 3+. A low, flat DAB prediction is rewarded by an error metric against a misaligned target. So the control comparison is necessary but not sufficient. The Phase 4 classifier test (does a generated 3+ still read as 3+?) is the real check.

**Does not work**
- **GAN collapse from about epoch 32.** The discriminator overpowered the generator (median per 10 epochs):

  | epochs | D loss | G adversarial loss | G pyramid L1 |
  |---|---|---|---|
  | 0–9 | 0.38 | 1.8 | 0.92 |
  | 20–29 | 0.41 | 1.7 | 0.68 |
  | 30–39 | 0.14 | 3.8 | 0.69 |
  | 50–59 | 0.02 | 6.0 | 0.67 |
  | 90–99 | 0.005 | 6.8 | 0.59 |

  After this point the generator is driven mostly by the L1 pyramid loss. It produces near-blank outputs with stripe artefacts at tile borders.
- **The final checkpoint is worse than epoch 30 on every distribution metric:** KID 0.146 vs 0.100 with 50% overlap (0.195 vs 0.105 with 25%).
- The epoch-30 checkpoint was picked after seeing the collapse in the training logs, not on test. It is still a post-hoc choice, so it is reported as a comparison, not as "the" baseline.
- Val block DAB error was flat over training: 0.016–0.022, with the best value at epoch 5, a near-blank output. **This metric alone cannot select checkpoints.**

## HER2 classifier on baseline outputs (Phase 4 pipeline, run on the baseline)

The classifier is a ResNet18 trained on **real** IHC only: 12 epochs, best at epoch 11 by val balanced accuracy, temperature 0.82. It is then applied unchanged to real and generated test images.

| test images | accuracy | balanced acc. | quadratic kappa | within one level | ECE |
|---|---|---|---|---|---|
| real IHC | 0.953 | 0.952 | 0.940 | 0.990 | 0.012 |
| generated, final checkpoint (50% overlap) | 0.418 | 0.253 | -0.019 | 0.878 | 0.485 |
| generated, epoch 30 (50% overlap) | 0.306 | 0.264 | 0.035 | 0.811 | 0.485 |
| generated, final checkpoint (25% overlap) | 0.382 | 0.249 | 0.055 | 0.814 | 0.524 |

Chance balanced accuracy for 4 classes is 0.25.
- **The baseline's images lose the HER2 information.** The classifier reads real IHC almost perfectly, but on generated images it performs at chance. The final model's outputs are read mostly as 2+; the epoch-30 outputs mostly as 1+. This holds whatever the pixel metrics say.
- **Caveat on the real-IHC score:** 95% is far higher than the overlap of DAB intensities between 1+ and 2+ (Phase 1) would suggest. BCI patches are labelled per slide, and the release gives no slide or patient grouping. The classifier may therefore recognise slide appearance (stain batch, scanner, tissue type) as well as the membrane staining. It is a valid instrument for asking "does a generated image look like real IHC of the same level". It is not evidence of patch-level HER2 scoring ability.
- Files: `results/classifier/` (predictions, confusion matrix image, report JSON).

## Uncertainty on the baseline (Phase 3 pipeline, run on the baseline)

The baseline has no dropout, so its uncertainty is the spread over 8 flipped and rotated copies of each test image (test-time augmentation only). Results are in `results/pyramidp2p/uncertainty_test/` (968 test images with tissue, 200k blocks).

| subset | Spearman, pooled blocks [95% CI] | within-image median | AURG: uncertainty | AURG: predicted DAB (trivial) |
|---|---|---|---|---|
| all | -0.024 [-0.066, 0.024] | -0.022 | 0.10 | 0.14 |
| well-corresponding | -0.074 [-0.143, 0.003] | 0.017 | 0.01 | 0.08 |

Tile overlap 50%, final checkpoint. The 25% run gave the same picture: pooled -0.002 [-0.042, 0.045], AURG 0.11 vs 0.14.

AURG is the area between the random and the uncertainty sparsification curves: higher is better, 0 means no better than random.
- **Verdict: this uncertainty does NOT predict the baseline's errors.** The correlation with block error is zero within its confidence interval. Ranking blocks by predicted brown intensity does better than ranking them by uncertainty.
- **At image level, uncertainty does not flag misclassified HER2 scores either.** The AUROC is 0.39, below chance: wrong images have *lower* spread. The classifier's own low confidence does better (AUROC 0.68).
  - By uncertainty tercile, the error rate is 69% (low), 59% (mid) and 47% (high): the opposite of what a useful map would show.
  - The cause: the classifier reads 90% of generated 2+ images as 2+ and almost nothing else correctly (recall 0: 0.11, 1+: 0.00, 2+: 0.90, 3+: 0.00). Brown images have more spread under flips and are also the ones read as 2+, so "right" means "brown" here.
  - Within single levels the AUROC is 0.62 (0), 0.31 (1+) and 0.30 (2+). The classifier gives the same level on the generated image and on its real pair for 44% of images.
- This is what one would expect from flip-only uncertainty on a collapsed model, which gives near-blank outputs consistently under every flip. It does not tell us how MC Dropout on ASP will behave. It does show that the analysis catches a useless map instead of reporting it as a success.

## Inference tiling
Tiled inference was chosen on val for block DAB error, but the example figures show visible tile seams. Each tile is normalised on its own, and the 25% Hann-blended overlap is too narrow to hide brightness differences between tiles. On val (final checkpoint, 256 tiles), 50% overlap compared with 25%:

| overlap | block DAB error | PSNR | SSIM | KID | FID |
|---|---|---|---|---|---|
| 25% | 0.0181 | 16.54 | 0.474 | 0.189 | 229.7 |
| 50% | 0.0182 | 16.64 | 0.484 | **0.139** | **190.4** |

The DAB error is the same, while realism is clearly better and the square seams disappear visually. 50% is now the default for the baseline, ASP and the demo.

The test evaluation and classifier tables above now include the 50%-overlap rerun. The 25% outputs are kept in `results/*_ov25/` and `results/classifier/ov25_*`. The uncertainty table above is also the 50% rerun (finished 2026-11-26 00:20).

## Consequences for the main model (ASP, Phase 3)
- ASP uses contrastive and supervised PatchNCE losses, which are less dependent on a fragile GAN balance.
- KID on val should be logged during training to pick checkpoints, because block DAB error does not discriminate between them.
- If ASP also stops producing DAB, the report has to say so. The uncertainty map cannot rescue a model that never predicts the stain.
