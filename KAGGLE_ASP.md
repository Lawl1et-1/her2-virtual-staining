# Launching the ASP run on Kaggle

This guide trains the main model (ASP with dropout) on a free Kaggle T4. You need neither a GitHub token nor a push: the code goes up as a private Kaggle dataset.

Two files are uploaded, both private:

| file | size | what it is |
|---|---|---|
| `data/raw/BCI_light512.zip` | 1.27 GB | BCI at 512 px, JPEG 4:4:4 (`data/make_light_copy.py`). Checked: 4,873 H&E + 4,873 IHC. |
| `kaggle_upload/her2vs_code.zip` | ~10 MB | `git archive` of the committed code (`scripts/make_kaggle_code.py`). No data, no weights. |

## 0. Before you start (local, once)

```powershell
.venv\Scripts\python scripts/make_kaggle_code.py
```

This rebuilds `kaggle_upload/her2vs_code.zip` from the current commit. It refuses to run if `src/`, `configs/` or `notebooks/` have uncommitted changes, because those changes would not be in the zip.

## 1. Upload the two datasets (kaggle.com → Create → New Dataset)

1. **Data**: drag `data/raw/BCI_light512.zip`.
   - Title: `bci-light512`. Visibility: **Private**. Click **Create**.
   - Kaggle extracts the zip itself. The upload takes a while: keep the tab open until it says the dataset is ready.
   - Licence note: BCI is for non-commercial use and its licence does not grant redistribution, so keep the dataset private.
2. **Code**: drag `kaggle_upload/her2vs_code.zip`.
   - Title: `her2vs-code`, **Private**, **Create**.
   - If you change the code later, open this dataset → **New Version** → upload the new zip.

## 2. Create the notebook

1. Open the `03_train_asp` notebook already in your account (Your Work → Code → Edit) → File → **Import Notebook** → choose the new `notebooks/03_train_asp.ipynb`. This replaces the old version, which cloned `main` and picked checkpoints by DAB error. With no existing notebook: Create → New Notebook, then the same import.
2. Right panel → **Add Input** → Your Datasets → add **bci-light512** and **her2vs-code**.
3. Right panel → Session options:
   - **Accelerator: GPU T4 x1** (P100 also works; T4 has fp16 tensor cores);
   - **Internet: On** (pip packages and the Inception weights used for KID; it requires a phone-verified account);
   - leave the rest at the defaults.
4. Top right: **Save Version** → **Save & Run All (Commit)** → **Save**.

That's it. The run continues in the background, so you can close the tab.

## 3. Check that it runs (after ~15 min)

Open **View Active Events** or Your Work → the running version → **Log**. Look for:
- `code from attached dataset: commit …`;
- `data: … | image size 512 | light copy | 4873 H&E files`;
- `training images: 512 px (light copy)`;
- `ep 0 it 50/3506 … 0.xxx s/it ETA y.y h`. The ETA is measured on the GPU; it does not include validation (about 1 min every 2 epochs).

| ETA in the log | what happens |
|---|---|
| ≲ 8 h | Training and evaluation fit in one session (11 h budget). |
| 8–10.5 h | Training finishes. Evaluation steps that don't fit are skipped, so do **one resume** (step 5). |
| > 10.5 h | Training stops cleanly with a checkpoint at the budget. Resume once or twice (step 5). |

GPU quota: 30 h/week. One full session uses 11 h of it.

## 4. When the version finishes

Open the version → **Output** → download **`asp_results.zip`**. It contains only this run's files: metrics, best/worst grids, generated test images, uncertainty maps, `G_best_val.pt` / `G_final.pt`, the training and val logs, and `results/asp_light/kaggle_status.json`.

Look at `kaggle_status.json` (it is also printed at the end of the log). If something is `false`, resume as in step 5.

## 5. Resume (only if training or evaluation is not finished)

1. Open the notebook (Edit).
2. **Add Input** → **Your Work** → Notebooks → this notebook (its latest version's output).
3. **Save Version → Save & Run All (Commit)**.

Checkpoints and finished evaluation steps are restored, and only the rest runs.

## 6. Back on the local machine

Wait until no other GPU job is running locally (`scripts/after_baseline.sh`). Then:

```powershell
Expand-Archive -Force $HOME\Downloads\asp_results.zip -DestinationPath .
```

```powershell
bash scripts/after_asp.sh
```

```powershell
.venv\Scripts\streamlit run app/app.py
```

`after_asp.sh` runs these steps:
- the Phase 3 analysis: does the uncertainty map flag the errors, compared with an oracle, a random ordering and predicted brown intensity;
- the Phase 4 classifier on generated and on real **light-copy** IHC (`real_light512`, the fair reference for a 512 px model);
- the figures.

## What is fixed before training (so the test set never chooses anything)

- **Model reported on test:** `G_best_val.pt`, the epoch with the lowest **val KID** (200 val images, same tiled inference as the test evaluation, checked every 2 epochs). Phase 2 showed block DAB error cannot select checkpoints. `G_final.pt` (epoch 40) is evaluated as `asp_light_final` for comparison only.
- **Inference mode:** full image vs 256 px tiles with 50% overlap, chosen by **val KID**.
- **Uncertainty:** MC Dropout (8 samples) × {identity, horizontal flip} = 16 samples per image.

## If something goes wrong

| symptom | cause / fix |
|---|---|
| `Attach the BCI dataset` | The data dataset is not attached, or is still processing. |
| `incomplete dataset upload` | The upload was cut. Delete the dataset and upload the zip again. |
| `KeyError: GITHUB_TOKEN` | The code dataset is not attached. The notebook then falls back to cloning with a token: attach `her2vs-code` instead. |
| `pip` or download errors | Internet is off in Session options. |
| `non-finite loss` | The fp16 NaN guard stopped training. Set `amp: false` in `configs/asp_kaggle_light.yaml`, rebuild the code zip, upload it as a new version, and resume. |
| run killed at 12 h | Shouldn't happen: everything is budgeted to 11 h. Resume as in step 5. |
