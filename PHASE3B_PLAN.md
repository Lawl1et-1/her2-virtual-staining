# Phase 3b plan: making the generated stain carry the HER2 level

> **Result for candidate b (run `asp256dab`): no effect, and realism got worse.** Stopped at epoch 15 of 40 as a slow divergence: val KID went 0.085 → 0.090 → 0.109, D loss was close to 0, and samples turned pink. Its best checkpoint (epoch 5) on the full val split:
>
> | | candidate b | current ASP | criterion |
> |---|---|---|---|
> | generated DAB for 0 / 1+ / 2+ / 3+ | 0.023 / 0.023 / 0.023 / 0.023 | 0.027 / 0.029 / 0.029 / 0.029 | C1: rising, ρ ≥ 0.25, gap ≥ 0.011 — **fails** |
> | ρ(level, generated DAB) | 0.04 [−0.06, 0.13] | 0.105 [0.00, 0.20] | |
> | classifier balanced accuracy | 0.29 [0.23, 0.34] | 0.36 [0.30, 0.43] | C2: ≥ 0.45 — **fails** |
> | KID | 0.088 ± 0.009 | 0.032 ± 0.005 | C3: ≤ 0.037 — **fails** |
> | block DAB error | 0.0165 | 0.0166 | C4: ≤ 0.0171 — passes |
>
> **Likely cause.** For about 70% of pairs, the real crop shows different tissue, so its mean DAB is mostly noise relative to the input. The term then pushes whole-crop colour shifts that the discriminator spots easily, and these carry no level information. Details are in `PROJECT_STATE.md`. Test was not run.
>
> **Result for candidate a (run `asp256reg`, best epoch 35): no effect on the HER2 level, with better realism.** On the full val split:
>
> | | candidate a | current ASP | criterion |
> |---|---|---|---|
> | generated DAB for 0 / 1+ / 2+ / 3+ | 0.025 / 0.026 / 0.026 / 0.027 | 0.027 / 0.029 / 0.029 / 0.029 | C1 — **fails** (not strictly rising; gap 0.0018) |
> | ρ(level, generated DAB) | 0.137 [0.033, 0.233] | 0.105 [0.00, 0.20] | C1: ≥ 0.25 — **fails** |
> | classifier balanced accuracy | 0.365 [0.307, 0.419] | 0.362 [0.30, 0.43] | C2: ≥ 0.45 — **fails** |
> | KID | **0.022 ± 0.004** | 0.032 ± 0.005 | C3: ≤ 0.037 — passes |
> | block DAB error | 0.0175 | 0.0166 | C4: ≤ 0.0171 — **fails narrowly** |
> | PSNR / SSIM | 15.95 / 0.351 | 17.45 / 0.506 | (not a criterion) |
>
> Aligning the 30% of pairs that can be aligned, and dropping the paired losses on the rest, makes the images more realistic. It does not make the amount of stain follow the HER2 level. Test was not run, and the combined a+b run is not run because neither passed.
>
> The plan below is unchanged from before the run.

**Problem (`PHASE3_REPORT.md`).** ASP's mean DAB is flat across HER2 levels (0.027 → 0.030 for 0 → 3+), while real IHC goes from 0.015 to 0.050. Two causes are likely:
- the pixel losses compare against an IHC section that does not line up with the input;
- nothing in the loss asks for the right *amount* of stain.

There is one candidate change for each cause, and each is tested on its own.

## 1. Registration check (done)

**Method.** `python -m her2vs.data.registration`, run on all 4,873 pairs in 56 min on CPU:
- one affine transform per pair, fitted on the haematoxylin channel that both stains share: phase-correlation translation, then OpenCV ECC affine refinement;
- implausible fits are rejected (scale off by more than 15% or shear above 0.15) and the translation is kept;
- correspondence is scored as NCC at 2 / 8 / 32 px blur (nuclei / cell clusters / tissue layout), before and after the transform.

**Control.** The same procedure runs on 1,000 *mismatched* pairs. Registration also raises the NCC of unrelated images (median at 32 px goes from -0.01 to 0.32), so a pair counts as aligned only if it beats the 95th percentile of the control *at the same stage*.

Results are in `results/registration/` (`summary.json`, `pairs.csv`, `examples.png`).

| | share of pairs above the control's 95th percentile |
|---|---|
| unregistered, tissue scale (32 px) | 37.6% |
| registered, tissue scale (32 px) | 28.8% |
| registered, cell-cluster scale (8 px) | 27.5% |
| registered, nuclear scale (2 px) | 26.1% |

**Findings**
- **About 30% of pairs are well aligned; the other ~60–70% can't be lined up.** A global affine doesn't make the other pairs comparable. After registration they correlate no better than random pairs that went through the same registration.
- **For the pairs that pass, registration helps.**
  - Median NCC at 8 px goes from 0.41 to 0.49, and at 2 px from 0.20 to 0.24.
  - The gain is concentrated in pairs offset by more than 100 px (52% of the passing pairs): at 8 px, NCC rises from 0.27 to 0.46.
  - 79% of passing pairs then beat the control even at nuclear scale.
  - The fits are mostly translations (median shift 106 px, rotation median 0°), and the ECC affine was plausible for only about a third of the passing pairs.
- **Some large shifts are spurious.** One example in `examples.png` (row 3) passes at tissue scale while its 8 px NCC drops slightly (0.44 → 0.43). So a warp is used only when it also raises the 8 px NCC.
- **Is the report's "well-corresponding" filter right?** For evaluation, yes.
  - It is unregistered NCC at 32 px above 0.378 (34% of pairs).
  - It agrees with the registered filter on 85% of pairs: 23% pass both and 61% fail both.
  - At test time nothing is warped, so an unregistered filter is the right one there.
  - For *training* with warped targets, the filter must be measured after the warp, which is what candidate a uses.
- **Bias to keep in mind:** the pass rate depends on the HER2 level. 46% of level 0 pairs pass, but only 23% of 2+. Paired losses restricted to passing pairs will see relatively fewer 2+ examples.

## 2. Two candidate changes (implemented behind flags, smoke-tested)

Both start from the current recipe (`configs/asp_local256.yaml`): same seed, 40 epochs, 256 crops, 4-layer discriminator, and checkpoint selection by val KID. Each config changes only one thing. The flags are off by default, so earlier configs train exactly as before.

**a. Registration before the pixel losses** (`configs/asp_reg256.yaml`)
- **The rule**, fixed now:
  - warp a pair's IHC onto its H&E when it beats the *registered* control AND the warp raises its 8 px NCC by more than 0.02 (818 pairs);
  - otherwise use it as it is, if it beats the *unregistered* control (1,241 pairs);
  - otherwise give it no paired losses (2,814 pairs).
- On the train split, 43% of pairs get paired losses.
- The paired losses (ASP PatchNCE and Gaussian-pyramid L1) apply only to those pairs. The GAN and the unpaired PatchNCE still see every pair, so realism is trained on the same data as before.
- Crops of warped pairs must lie inside the warped IHC (at least 98% valid).
- Code: `src/her2vs/data/dataset.py` (`registration`) and `train_asp.py` (`paired_losses_only_registered`).

**b. Image-level DAB term** (`configs/asp_her2dab256.yaml`)
- The term is `lambda_her2 × |mean DAB(generated crop) − mean DAB(real crop)|`, with both means taken over the H&E tissue mask.
- **Why this form:**
  - a mean over a whole 256 px crop tolerates misalignment inside the crop;
  - it pushes the *amount* of stain toward that pair's real level without saying where to put it;
  - it needs no extra model.
- **Weight: λ = 50.** From the smoke test, the weighted term is 0.7–1.7, which is 1–2% of the generator loss (about 80) and about the size of the pyramid L1 term. It is logged every 50 iterations as `her2 … (x50 = …)`, so a term that starts to dominate is visible.
- The torch DAB conversion matches skimage's to 1e-7 and is unit-tested.
- **Not chosen first: the frozen-classifier term.** `her2_term: classifier` exists in the code, but it would need a separate crop-level classifier. Using the evaluation classifier as a loss would train the generator to please the judge. I'd keep it as a fallback if b fails.

**Smoke tests** (200 iterations each, same machine, CPU otherwise idle):

| config | s/it | losses | notes |
|---|---|---|---|
| current ASP | 0.168 | finite | reference |
| a: registration | 0.171 | finite | paired 0/1 logged per step |
| b: DAB term | 0.172 | finite | her2 term 0.015–0.035 raw |

GPU memory stays under 1 GB. Neither change slows training noticeably.

## 3. Success criteria (fixed before any run)

All decisions use the full **val** split: 390 images, the same 256-tile / 50%-overlap inference as test, and 95% bootstrap CIs over images. Test is used once, at the end, only for a candidate that passes on val.

**Reference: the current ASP model on the same 390 val images.** Computed today; files `results/asp256/summary_val.json` and `results/classifier/pred_asp256_val.csv`.

| | current ASP (val) | real IHC (val) |
|---|---|---|
| mean DAB 0 / 1+ / 2+ / 3+ | 0.027 / 0.029 / 0.029 / 0.029 | 0.016 / 0.020 / 0.025 / 0.048 |
| Spearman ρ (level, image mean DAB) | 0.105 [0.006, 0.199] | 0.442 [0.363, 0.515] |
| classifier balanced accuracy | **0.362 [0.299, 0.429]** | 0.96 |
| KID, block DAB error | 0.032 ± 0.0045, 0.0166 | – |

**Correction to the brief:** on val, the current model's classifier score already beats 0.25 (0.36), even though it is at chance on test (0.29). Val shares slides with train (no slide IDs in BCI), so val is optimistic. "Clearly beats 0.25" would therefore pass a model that changed nothing, and the classifier bar below is set against the current model instead.

| # | criterion (val) | threshold |
|---|---|---|
| C1 | **Generated stain rises with the HER2 level** | (i) mean DAB strictly increasing 0 < 1+ < 2+ < 3+; (ii) Spearman ρ ≥ 0.25 with the CI lower bound above 0.105, the current point estimate; (iii) gap 3+ − 0 at least a third of the real gap (≥ 0.011; currently 0.002) |
| C2 | **HER2 level readable from the generated image** | classifier balanced accuracy ≥ 0.45, above the upper end of the current CI (0.43) |
| C3 | **Realism not worse** | val KID ≤ 0.037 (current 0.032 + one KID std) |
| C4 | **Stain error not worse** | val block DAB error ≤ 0.0171 (current 0.0166 + 0.0005) |

**Confirmation on test**, only for a candidate that passes C1–C4 on val:
- the same four criteria, with the margins applied to the test numbers (KID ≤ 0.036 against 0.031, block DAB error ≤ 0.0173 against 0.0168);
- balanced accuracy ≥ 0.35 against the current 0.29.

**Reading the outcome**
- **Pass:** C1, C2, C3 and C4 all hold.
- **Trade-off:** C1 or C2 holds, but C3 or C4 fails, or the reverse. It is reported as a trade-off with all four numbers, not as a success.
- **No effect:** neither C1 nor C2 holds.
- The margins in C3 and C4 are the size of the measurement noise. A stricter "no worse at all" can be used instead if you prefer; say so before the first run.
- The val-KID checkpoint selection stays as it is, so the result can be compared with the current model.

## 4. Cost (measured: 0.17 s/it, plus about 12 min per val pass)

| step | GPU time | status |
|---|---|---|
| registration check | 0 (56 min CPU) | done |
| smoke tests a and b | about 10 min | done |
| val reference for the current model | about 30 min | done |
| **run b (DAB term), 40 epochs** | **about 8.2 h** (6.6 h training + 8 val passes) | waiting for your go |
| **run a (registration), 40 epochs** | **about 8.2 h** | waiting for your go |
| val decision per run (390 images + classifier) | about 30 min | after each run |
| test confirmation, metrics + classifier (passing run only) | about 1.2 h | after the val decision |
| uncertainty pass on 977 test images (passing run only, optional) | about 7.5 h | optional |
| a + b combined (only if both pass on their own) | about 8.2 h + 30 min | later |

**Proposed order:** b first, because it targets the flat DAB directly and is the cheaper change to understand. Then a. Each is a separate overnight run. Before each long run, a 200-iteration smoke test checks the exact config again; this is already done for both.
