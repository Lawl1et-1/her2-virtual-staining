# Phase 1 report: data pipeline and dataset exploration

Figures and numbers: `results/phase1/`. Reproduce with:

```
python data/download_bci.py --zip path/to/BCI_dataset.zip
python data/prepare_index.py --config configs/data.yaml
python data/explore.py --config configs/data.yaml --n-align 450
python data/visualize_pairs.py --split test --n 6
python data/visualize_pairs.py --split train --n 6 --augmented
```

## 1. Dataset facts (measured on the downloaded release)

- 4,873 pairs (9,746 PNG images, 1024x1024 RGB): **3,896 train / 977 test**, as the release README states. Every H&E has its IHC partner; no unpaired files.
- The release README says: *the HER2 level is the category of the WSI the patch came from, not of the patch itself.* So the labels are slide-level and noisy at patch level. Example: test patch 00201 is labelled 3+ but shows almost no DAB.
- The IDs are shuffled: the HER2 level changes between consecutive IDs about as often as it would at random (2,612 runs over 3,896 train pairs). No slide or patient grouping can be recovered.

### Pairs per split and HER2 level

| split | 0 | 1+ | 2+ | 3+ | total |
|---|---|---|---|---|---|
| train | 182 | 827 | 1,527 | 970 | 3,506 |
| val (10% of official train, stratified) | 20 | 92 | 170 | 108 | 390 |
| test (official, untouched) | 38 | 235 | 446 | 258 | 977 |

The data is strongly imbalanced: **HER2 0 is only 4% of the data** (38 test pairs), so any per-level metric for class 0 will have wide error bars.

### DAB (brown, HER2 stain) intensity in real IHC, by label (150 pairs per split)

Median mean-DAB optical density in tissue: 0 = 0.016, 1+ = 0.022, 2+ = 0.025, 3+ = 0.034. 3+ separates; **1+ and 2+ overlap almost completely**, and 0 overlaps with both. Expect a HER2 classifier to confuse 1+/2+ even on *real* IHC.

## 2. Misalignment: how much do the pairs correspond?

Measured on the haematoxylin channel (shared by both stains), 450 pairs.

| blur scale | matched pairs, median NCC | mismatched control, median NCC | matched pairs not above the control's 95th percentile |
|---|---|---|---|
| 2 px (nuclei) | 0.053 | -0.001 | 55% |
| 8 px (cell clusters) | 0.103 | -0.003 | 63% |
| 32 px (tissue layout) | 0.229 | -0.010 | 64% |

Per 256 px tile, phase correlation finds no consistent translation. The median "best shift" is 96 px, which is about what unrelated images give. So the offset is not a simple shift that could be corrected by translating the image.

Interpretation:
- Pairs correspond **weakly, and more at the tissue-layout scale than at the nuclear scale**. Individual cells do not match, as expected for adjacent sections.
- For **more than half the pairs**, this crude measure cannot tell them apart from random pairs. It understates the real correspondence, because the haematoxylin counterstain looks different in H&E and in IHC. But it does mean the real IHC is a poor per-pixel reference for many pairs.

### Consequences for later phases (proposed changes)
1. **Phase 2/3 metrics:** PSNR/SSIM at pixel level will mostly measure misalignment. I will report them for comparison with the literature, and put KID/FID and block-level DAB error first.
2. **Phase 3 uncertainty validation:** I will run every analysis twice: on all test pairs, and on the subset of *well-corresponding* pairs (NCC at 32 px above the mismatched 95th percentile, about 36% of pairs). Only on that subset is "error vs real IHC" a clean target. If uncertainty predicts error only there, or nowhere, the report will say so.
3. **Phase 4:** the HER2 classifier works on patch images but has slide-level labels, so its accuracy ceiling is limited even on real IHC. I'll also report slide-free metrics (QWK) and the 1+/2+ confusion explicitly.

## 3. What works / partially works / does not work yet

**Works (tested)**
- Index building with pairing checks; train/val/test split with leakage checks (test = official test, val disjoint from train); reproducible from the seed. 7 unit tests on synthetic data pass.
- Training loader: random 512 crop on tissue (same window in H&E and IHC), 8 dihedral transforms applied to both, stain jitter on H&E only. A test checks that the IHC target pixels are never changed, only flipped or rotated.
- Misalignment measurement: recovers a known synthetic shift exactly; the matched-vs-mismatched control is in place.
- Pair visualisation (raw and augmented), with a haematoxylin overlay that shows misalignment.

**Partially works**
- Tissue mask: saturation-based, correct on the cases checked (grey background down to 0.68 brightness excluded). It is designed for H&E; on IHC it is unreliable because the counterstain is pale, so the H&E mask is used for both.
- Validation split: stratified and reproducible, but **not slide-disjoint** (impossible without slide IDs), so validation scores will be optimistic. The same uncertainty applies to the official test split.

**Does not work / not done**
- No patient- or slide-level split is possible with this release.
- The Kaggle notebook is written but not run on Kaggle yet (needs the repo URL after the first push and BCI uploaded as a private Kaggle dataset).

## 4. Bugs found and fixed during this phase
- Stain jitter: the additive HED term (σ = 0.01) was far too large for this data (median OD ≈ 0.015) and tinted the background green or purple. It is now σ = 0.002, and the result was checked visually.
- Tissue mask: the brightness criterion treated BCI's grey background as tissue, so a patch that was mostly empty scored as 100% tissue. It is now saturation-only.
- Validation split: contiguous ID blocks were meant as a proxy for slides, but IDs are shuffled and the blocks of 50 took 26% of class 0. It is now a plain stratified random split.
