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
| final (epoch 100) | 0.0190 | 0.37 | 16.26 | 0.479 | 0.195 ± 0.011 | 217.7 |
| epoch 30 (before collapse) | **0.0169** | 0.37 | 16.76 | 0.472 | **0.105 ± 0.007** | **143.0** |
| control: real IHC of another pair, same HER2 level | 0.0239 | 0.20 | 15.26 | 0.411 | – | – |
| well-corresponding pairs only (final / epoch 30) | 0.0160 / 0.0142 | 0.27 / 0.30 | | | | |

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
- **The final checkpoint is worse than epoch 30 on every distribution metric:** KID 0.195 vs 0.105.
- The epoch-30 checkpoint was picked after seeing the collapse in the training logs, not on test. It is still a post-hoc choice, so it is reported as a comparison, not as "the" baseline.
- Val block DAB error was flat over training: 0.016–0.022, with the best value at epoch 5, a near-blank output. **This metric alone cannot select checkpoints.**

## Consequences for the main model (ASP, Phase 3)
- ASP uses contrastive and supervised PatchNCE losses, which are less dependent on a fragile GAN balance.
- KID on val should be logged during training to pick checkpoints, because block DAB error does not discriminate between them.
- If ASP also stops producing DAB, the report has to say so. The uncertainty map cannot rescue a model that never predicts the stain.
