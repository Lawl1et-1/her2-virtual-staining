"""Phase 3: does the uncertainty map flag the errors?

Unit of analysis: 64x64 px tissue blocks (16x16 grid per 1024 image), the same
blocks as the block DAB error. For each block we have
    err  = |DAB(generated) - DAB(real IHC)|  (blurred, see eval.metrics)
    unc  = std of DAB across MC Dropout x TTA samples (her2vs.uncertainty)
    mag  = predicted DAB of the mean sample (a trivial "uncertainty")

Checks (all reported, whatever they show):
1. Spearman correlation unc vs err: pooled over blocks, within images
   (median of per-image rho, so it is not driven by between-image
   differences only), and at image level (mean unc vs mean err).
   95% CIs by bootstrap over images (blocks of one image are not independent).
2. Sparsification: drop the most uncertain blocks first and track the mean
   error of the rest. Compared with
     - oracle (drop the largest errors first: best possible),
     - random uncertainty (random order: flat curve, the control),
     - predicted DAB magnitude (does the map add anything over "brown = risky"?).
   AUSE = area between the curve and the oracle (lower is better).
   AURG = area between random and the curve (higher is better, 0 = useless).
3. The same on the well-corresponding subset (pairs whose real IHC lines up
   with the H&E at coarse scale, Phase 1 threshold), because on the other
   pairs part of the "error" is misalignment between adjacent sections, which
   no uncertainty can predict from the H&E alone.

Usage:
    python -m her2vs.eval.uncertainty_analysis --name asp --split test
Needs results/precomputed/<name>/<split>/*.png (evaluate_translation),
results/precomputed/<name>/<split>_uncertainty/*.npz (uncertainty) and
results/<name>/per_image_<split>.csv.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tqdm import tqdm

from her2vs.data.dataset import load_rgb
from her2vs.eval.metrics import block_dab_error, block_reduce_mean
from her2vs.utils import PROJECT_ROOT, load_config, resolve

FRACS = np.linspace(0, 0.95, 39)


def sparsification(err: np.ndarray, score: np.ndarray, fracs=FRACS) -> np.ndarray:
    """Mean error of the blocks kept after removing the fraction f with the highest score."""
    order = np.argsort(-score, kind="stable")
    e = err[order]
    n = len(e)
    # mean of e[k:] for each k, via reversed cumulative sums
    tail = np.cumsum(e[::-1])[::-1] / np.arange(n, 0, -1)
    return np.array([tail[min(int(round(f * n)), n - 1)] for f in fracs])


def curves(err: np.ndarray, unc: np.ndarray, mag: np.ndarray, seed: int = 0, n_random: int = 20) -> dict:
    rng = np.random.default_rng(seed)
    oracle = sparsification(err, err)
    rand = np.mean([sparsification(err, rng.random(len(err))) for _ in range(n_random)], 0)
    out = {"fracs": FRACS, "oracle": oracle, "random": rand,
           "uncertainty": sparsification(err, unc), "dab_magnitude": sparsification(err, mag)}
    area = lambda y: float(np.trapezoid(y, FRACS) / (FRACS[-1] - FRACS[0]))
    norm = float(err.mean())  # areas relative to the mean error, comparable across subsets
    out["scores"] = {k: {"AUSE": (area(out[k]) - area(oracle)) / norm, "AURG": (area(rand) - area(out[k])) / norm}
                     for k in ("uncertainty", "dab_magnitude", "random")}
    return out


def collect(name: str, split: str, root, per_image: pd.DataFrame) -> pd.DataFrame:
    gen_dir = PROJECT_ROOT / "results" / "precomputed" / name / split
    unc_dir = PROJECT_ROOT / "results" / "precomputed" / name / f"{split}_uncertainty"
    rows = []
    for r in tqdm(per_image.itertuples(), total=len(per_image), desc="blocks", mininterval=10):
        npz = unc_dir / (r.name.rsplit(".", 1)[0] + ".npz")
        if not npz.exists():
            continue
        u = np.load(npz)
        fake, real, he = load_rgb(gen_dir / r.name), load_rgb(root / r.ihc_path), load_rgb(root / r.he_path)
        err = block_dab_error(fake, real, he)["block_err"]
        unc = u["unc_dab_block"]
        mag = block_reduce_mean(u["mean_dab_256"].astype(np.float32), 16)
        ok = ~np.isnan(err)
        for (by, bx) in zip(*np.nonzero(ok)):
            rows.append((r.name, r.her2, by, bx, err[by, bx], unc[by, bx], mag[by, bx], float(u["unc_rgb_block"][by, bx])))
    return pd.DataFrame(rows, columns=["name", "her2", "by", "bx", "err", "unc", "mag", "unc_rgb"])


def boot_ci(blocks: pd.DataFrame, stat, n_boot: int = 500, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    groups = {n: g for n, g in blocks.groupby("name")}
    names = np.array(list(groups))
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(names, len(names), replace=True)
        vals.append(stat(pd.concat([groups[n] for n in pick])))
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def correlations(blocks: pd.DataFrame, n_boot: int) -> dict:
    pooled = lambda b: spearmanr(b["unc"], b["err"]).statistic
    def within(b):
        rhos = [spearmanr(g["unc"], g["err"]).statistic for _, g in b.groupby("name") if len(g) >= 10]
        return float(np.nanmedian(rhos)) if rhos else float("nan")
    def image_level(b):
        m = b.groupby("name")[["unc", "err"]].mean()
        return spearmanr(m["unc"], m["err"]).statistic
    out = {}
    for k, f in (("pooled_blocks", pooled), ("within_image_median", within), ("image_level", image_level)):
        out[k] = {"rho": float(f(blocks)), "ci95": boot_ci(blocks, f, n_boot)}
    # control: is uncertainty more than predicted brown intensity?
    out["pooled_blocks_mag_vs_err"] = float(spearmanr(blocks["mag"], blocks["err"]).statistic)
    out["pooled_blocks_unc_vs_mag"] = float(spearmanr(blocks["unc"], blocks["mag"]).statistic)
    # partial Spearman (rank residuals after regressing out mag)
    r = lambda x: pd.Series(x).rank().to_numpy()
    def resid(y, x):
        A = np.c_[np.ones_like(x), x]
        return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    ru, re_, rm = r(blocks["unc"]), r(blocks["err"]), r(blocks["mag"])
    out["pooled_blocks_partial_given_mag"] = float(np.corrcoef(resid(ru, rm), resid(re_, rm))[0, 1])
    return out


def plot_curves(c: dict, title: str, path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4))
    style = {"oracle": ("k", "--"), "random": ("grey", ":"), "uncertainty": ("C3", "-"), "dab_magnitude": ("C0", "-.")}
    labels = {"oracle": "oracle (true error)", "random": "random (control)", "uncertainty": "MC Dropout + TTA std",
              "dab_magnitude": "predicted DAB (trivial)"}
    for k, (col, ls) in style.items():
        ax.plot(c["fracs"] * 100, c[k], color=col, ls=ls, lw=2, label=labels[k])
    ax.set_xlabel("% most uncertain blocks removed")
    ax.set_ylabel("mean DAB error of remaining blocks")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scatter(blocks: pd.DataFrame, path, seed: int = 0) -> None:
    b = blocks.sample(min(20000, len(blocks)), random_state=seed)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hexbin(b["unc"], b["err"], gridsize=50, bins="log", cmap="viridis", mincnt=1)
    # binned means (deciles of uncertainty)
    q = pd.qcut(blocks["unc"], 10, duplicates="drop")
    m = blocks.groupby(q, observed=True)[["unc", "err"]].mean()
    ax.plot(m["unc"], m["err"], "o-", color="w", mec="k", label="decile means")
    ax.set_xlabel("uncertainty (DAB std)")
    ax.set_ylabel("DAB error |gen - real|")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--data-config", default="configs/data.yaml")
    args = ap.parse_args()

    dcfg = load_config(args.data_config)
    root = resolve(dcfg["paths"]["raw_root"])
    res = PROJECT_ROOT / "results" / args.name
    per_image = pd.read_csv(res / f"per_image_{args.split}.csv", dtype={"her2": str})
    summ = json.loads((res / f"summary_{args.split}.json").read_text())
    thr = summ.get("well_corresponding_threshold_ncc_s32")
    out_dir = res / f"uncertainty_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    blocks = collect(args.name, args.split, root, per_image)
    if blocks.empty:
        raise SystemExit("No uncertainty files found: run her2vs.uncertainty first.")
    blocks.to_csv(out_dir / "blocks.csv.gz", index=False)
    subsets = {"all": blocks}
    if thr is not None and "ncc_s32" in per_image:
        good = set(per_image.loc[per_image["ncc_s32"] > thr, "name"])
        subsets["well_corresponding"] = blocks[blocks["name"].isin(good)]

    report = {"name": args.name, "split": args.split, "n_images": int(blocks["name"].nunique()),
              "well_corresponding_threshold_ncc_s32": thr, "subsets": {}}
    for k, b in subsets.items():
        if b["name"].nunique() < 5:
            continue
        c = curves(b["err"].to_numpy(), b["unc"].to_numpy(), b["mag"].to_numpy())
        plot_curves(c, f"{args.name} {args.split}, {k} ({b['name'].nunique()} images, {len(b)} blocks)",
                    out_dir / f"sparsification_{k}.png")
        report["subsets"][k] = {"n_images": int(b["name"].nunique()), "n_blocks": int(len(b)),
                                "correlation": correlations(b, args.n_boot), "sparsification": c["scores"],
                                "per_level_rho": {lvl: float(spearmanr(g["unc"], g["err"]).statistic)
                                                  for lvl, g in b.groupby("her2") if len(g) > 50}}
        pd.DataFrame({k2: v for k2, v in c.items() if k2 != "scores"}).to_csv(out_dir / f"sparsification_{k}.csv", index=False)
    plot_scatter(blocks, out_dir / "scatter_all.png")

    # plain-language verdict, deliberately strict
    a = report["subsets"]["all"]
    rho = a["correlation"]["within_image_median"]
    gain = a["sparsification"]["uncertainty"]["AURG"]
    gain_mag = a["sparsification"]["dab_magnitude"]["AURG"]
    if rho["ci95"][0] <= 0 or gain <= 0:
        verdict = "Uncertainty does NOT reliably predict error (CI includes 0 or no gain over random)."
    elif gain <= gain_mag:
        verdict = ("Uncertainty predicts error better than random, but NOT better than the trivial predicted-DAB "
                   "baseline: it mostly says 'brown areas are risky'.")
    else:
        verdict = "Uncertainty predicts error better than random and better than predicted DAB magnitude."
    report["verdict"] = verdict
    with open(out_dir / "summary.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
