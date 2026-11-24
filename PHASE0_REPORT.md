# Phase 0 report: H&E to HER2 IHC virtual staining with uncertainty

Status: plan only. No data downloaded, no code written, no git repo yet.

## 1. Datasets: license and access

| | BCI (main) | MIST HER2 (optional) |
|---|---|---|
| Source | github.com/bupt-ai-cz/BCI, Liu et al. CVPRW 2022 | github.com/lifangda01/AdaptiveSupervisedPatchNCE, Li et al. MICCAI 2023 |
| Size | 4,870 pairs, 1024x1024, from 51 WSIs | 4,642 train + 1,000 test pairs, 1024x1024, 20x (0.466 um/px), from 64 WSIs |
| Dataset license | Custom "Term of Use": free for **non-commercial** use (research, teaching, publications, personal experimentation); must cite BCI; no commercial use of data or derivatives | **Not stated** in the README. Treat as research-only until checked in the Drive folder or with the author |
| Code license | BSD-3-Clause | BSD-style; bundled StyleGAN2 parts are NVIDIA Source Code License-NC (non-commercial) |
| Download | Direct Google Drive / Baidu links in `download_dataset.md`. The project homepage also has a form (name, email, institution, country) where you agree to the license | Direct Google Drive / Baidu links, no form |
| Access request needed? | **No formal request**, but the homepage asks you to agree to the terms first. You should fill that form yourself | No |
| HER2 labels | In the filename suffix, e.g. `00001_train_3+.png` (levels 0, 1+, 2+, 3+) | **Not documented** in the README. Probably not available |
| Pretrained weights | Pyramid Pix2Pix trained on BCI (GitHub release) | ASP trained on BCI and on MIST (Google Drive) |

The size on disk is not stated anywhere. My estimate is 10 to 20 GB for BCI. The local D: drive has 75 GB free.

A non-commercial academic jury project fits both licenses.

## 2. What the data exploration still needs

These numbers can only be computed after download, so they are not reported yet:
- pairs per split and per HER2 level. The paper only gives this in a figure. I recall an official split of about 3,896 train / 977 test, but no page I read states it, so treat it as unverified
- visual examples per level
- extent of misalignment, measured as optimal shift from phase correlation per patch and residual error after local alignment

What the paper says about alignment: pairs were registered at WSI level (manual projective transform, then elastix non-rigid per block), and badly aligned areas were filtered out. So BCI pairs are **coarsely registered but not cell-aligned**. Tissue structure lines up roughly, individual cells do not, because they are adjacent sections. This matters for every metric below.

## 3. Problems with the original plan, and fixes

1. **Per-pixel "actual error" is a noisy target.** The error between the generated and real IHC mixes model error with misalignment between sections. A per-pixel correlation between uncertainty and error will be low even for a perfect uncertainty map.
   *Fix:* measure error per region (64x64 px blocks on a 1024 image, after a light blur) and in the **DAB channel** (color deconvolution of the brown HER2 stain). Membrane DAB intensity is what drives the HER2 score, so this error is also the clinically relevant one. Pixel-level RGB numbers will still be reported, as a secondary result.
2. **HER2 label granularity.** The label is very likely the WSI-level score copied to every patch. A 1024 px patch from a 2+ slide can look like 1+. This puts a ceiling on any patch classifier, including one trained on real IHC. I will report the classifier on real test IHC as the upper bound.
3. **Missing control for the HER2 score.** If a classifier trained directly on H&E predicts HER2 as well as "virtual stain, then classify", the virtual stain adds interpretability but not accuracy. That is worth knowing and saying. *Fix:* add a direct H&E to HER2 classifier as a control (about 1 GPU hour).
4. **Leakage in the official split.** Filenames carry no patient or WSI ID, so I cannot verify that the official BCI split is patient-disjoint. I will respect it as asked, and report this as a limitation.
5. **FID on about 1,000 histology images** is unstable and uses ImageNet features. I will report **KID** as the main distribution metric (unbiased for small N), FID for comparison with the literature, and PSNR/SSIM only for comparison with published BCI numbers.
6. **Diffusion is not realistic here** (see option C).
7. **Training at 1024 is too slow for Kaggle.** The BCI paper trained at 1024, batch 2, 100 epochs on a T4. *Fix:* train on random 512 crops and run inference on full 1024 images. Both generators are fully convolutional.
8. **Clinical note for the README:** HER2 2+ needs ISH confirmation in practice, and 0 vs 1+ (HER2-low) now affects treatment. Errors between 0 and 1+ are not minor.

## 4. Method options

GPU times are **estimates for a T4 at 512 crops, batch 2**, to be measured in the first epoch.

| Option | What it is | Est. cost (1 model) | Handles misalignment | Verdict |
|---|---|---|---|---|
| A. Pyramid Pix2Pix | BCI paper method: pix2pix (ResNet-9 generator, PatchGAN) + multi-scale Gaussian-blurred L1 | ~10-12 h for ~50 epochs | Partly (losses on blurred scales) | **Baseline.** Official BCI weights also exist to check the eval pipeline |
| B. ASP | CUT-style generator + Supervised PatchNCE with adaptive weighting, which down-weights noisy pairs over training | ~1.3-1.5x option A, ~14-18 h | Yes, designed for this exact problem on BCI/MIST | **Main model** |
| C. Conditional diffusion (e.g. latent / Brownian-bridge) | Stochastic, gives sample variance for free | Days of training on a T4; 20-50 denoising steps per 1024 tile at inference | Depends | **Rejected:** does not fit 12 h sessions, 30 h/week Kaggle quota or live demo latency |

## 5. Uncertainty method

Recommendation: **train ASP members with dropout on, and build three estimators from the same weights**:
- **Deep ensemble, K=3** (main estimator). To save compute, use branched training: one shared run of about 60% of the schedule, then 3 branches with different seeds and data order. Branches are less diverse than fully independent members; I will measure that.
- **MC Dropout** (T=8 passes on one member). No extra training.
- **Test-time augmentation over the 8 dihedral transforms** (flips and 90 degree rotations; histology has no preferred orientation). No extra training.

Uncertainty value: per-pixel variance across samples, in DAB optical density (main) and RGB (secondary), then averaged per block.

Why this choice: ensembles are usually the best-calibrated cheap option. MC Dropout alone is known to underestimate uncertainty. TTA alone measures input sensitivity, not model uncertainty. Getting all three from one training budget turns the uncertainty question into a real comparison: which signal predicts error, and is it better than random?

Inference cost: an ensemble with full TTA is 24 generator passes per 1024 image. That is fine for precomputing the test set but slow live. The live demo would use a reduced setting (for example 3 members x 2 TTA) on GPU, and I will say what is precomputed.

## 6. Validation plan for uncertainty (Phase 3)

- Spearman correlation between block uncertainty and block error, per image and pooled
- Sparsification curves: remove the most uncertain blocks first and plot the remaining mean error; compare against the **oracle** curve (sorted by true error) and a **random** curve; report AUSE
- Image-level check: mean uncertainty vs image error, and vs HER2 misclassification (Phase 4)
- Expected ceiling: misalignment noise limits all correlations. If uncertainty does no better than random, the report will say so.

## 7. HER2 classifier (Phase 4)

- ImageNet-pretrained ResNet-18 or EfficientNet-B0 at 512 px, trained on real train IHC, with a held-out slice of train for early stopping and temperature scaling
- Evaluated on: real test IHC (upper bound), generated test IHC (the actual question), and the direct H&E classifier (control)
- Metrics: per-level confusion matrix, accuracy, macro-F1, **quadratic weighted kappa** (the scores are ordinal)
- Confidence: calibrated softmax, combined with generator uncertainty; then check whether misclassified cases have higher uncertainty

## 8. Compute budget (estimate)

| Item | GPU hours |
|---|---|
| Baseline (option A) | ~10-12 |
| ASP shared trunk + 3 branches | ~25-30 |
| Classifiers (IHC + H&E control) | ~2-3 |
| Precompute test-set ensemble + TTA | ~2-3 |
| **Total** | **~40-50 h**, about 2 weeks of Kaggle quota, or less if Colab is used in parallel |

All training scripts will checkpoint every N iterations and resume automatically.

Local machine: GTX 1660 Ti, 6 GB, no PyTorch installed yet. Good for data exploration, debugging at small scale and running the demo. Not for training.
