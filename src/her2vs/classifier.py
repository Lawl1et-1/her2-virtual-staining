"""Phase 4: HER2 score (0 / 1+ / 2+ / 3+) from an IHC image, with confidence.

The classifier is trained on REAL IHC only (train split), model selection and
temperature scaling on the val split. It is then applied, unchanged, to
  - the real test IHC (how well the label can be read at all: the BCI labels
    are slide-level, so a 1024 px field may not show the slide's score), and
  - the generated test IHC (what the demo shows).
Comparing the two separates "the classifier cannot read this" from "the
generated image lost the HER2 information".

Confidence = max softmax probability after temperature scaling (fitted on val
real IHC). It is NOT a calibrated probability on generated images, which are
out of distribution for this classifier; calibration is measured on both.

Usage:
    python -m her2vs.classifier train   --config configs/classifier.yaml
    python -m her2vs.classifier predict --ckpt checkpoints/her2_classifier/best.pt --split test --source real
    python -m her2vs.classifier predict --ckpt ... --split test --source asp      # results/precomputed/asp/test/*.png
    python -m her2vs.classifier report  --gen asp --split test
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from her2vs.data.bci import HER2_LEVELS
from her2vs.data.dataset import dihedral, load_rgb
from her2vs.utils import PROJECT_ROOT, load_config, resolve, seed_everything

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class IHCDataset(Dataset):
    """Real IHC (paths from the index) or generated IHC (a directory of PNGs with the same names)."""

    def __init__(self, df: pd.DataFrame, root, size: int, train: bool, jitter=None, gen_dir=None, seed: int = 0):
        self.df, self.root, self.size, self.train = df.reset_index(drop=True), root, size, train
        self.gen_dir, self.seed, self.epoch = gen_dir, seed, 0
        self.jitter = None
        if train and jitter:
            from torchvision.transforms import ColorJitter
            self.jitter = ColorJitter(*jitter)

    def set_epoch(self, e: int) -> None:
        self.epoch = e

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        path = (self.gen_dir / r["name"]) if self.gen_dir is not None else (self.root / r["ihc_path"])
        img = load_rgb(path)
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            img = dihedral(img, int(rng.integers(0, 8)))
        x = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float() / 255.0
        x = F.interpolate(x[None], size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)[0]
        if self.jitter is not None:
            torch.manual_seed(self.seed * 100003 + self.epoch * 7919 + i)
            x = self.jitter(x)
        x = (x - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)
        return {"x": x, "y": int(r["label"]), "name": r["name"]}


def build_model(mcfg: dict) -> nn.Module:
    import torchvision
    weights = "IMAGENET1K_V1" if mcfg.get("pretrained", True) else None
    m = getattr(torchvision.models, mcfg["arch"])(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, len(HER2_LEVELS))
    return m


def tta(x: torch.Tensor, k: int) -> torch.Tensor:
    x = torch.rot90(x, k % 4, dims=(-2, -1))
    return torch.flip(x, dims=(-1,)) if k >= 4 else x


@torch.no_grad()
def logits_of(model, loader, device, views=(0,), amp=False) -> tuple[np.ndarray, np.ndarray, list]:
    model.eval()
    L, Y, N = [], [], []
    for b in loader:
        x = b["x"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            # average log-probabilities over views (keeps a logit scale for temperature scaling)
            lg = torch.stack([F.log_softmax(model(tta(x, k)).float(), 1) for k in views]).mean(0)
        L.append(lg.cpu().numpy()); Y += b["y"].tolist(); N += list(b["name"])
    return np.concatenate(L), np.array(Y), N


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    lg, yt = torch.tensor(logits), torch.tensor(y)
    best = min(np.exp(np.linspace(np.log(0.2), np.log(5), 200)),
               key=lambda t: F.cross_entropy(lg / t, yt).item())
    return float(best)


def metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                                 precision_recall_fscore_support)
    pred = prob.argmax(1)
    pr, rc, f1s, sup = precision_recall_fscore_support(y, pred, labels=range(len(HER2_LEVELS)), zero_division=0)
    per_level = {l: {"n": int(sup[i]), "recall": float(rc[i]), "precision": float(pr[i]), "f1": float(f1s[i])}
                 for i, l in enumerate(HER2_LEVELS)}
    conf = prob.max(1)
    # expected calibration error, 10 equal-width bins
    bins = np.linspace(0, 1, 11)
    ece = sum(abs((pred[m] == y[m]).mean() - conf[m].mean()) * m.mean()
              for lo, hi in zip(bins[:-1], bins[1:]) if (m := (conf > lo) & (conf <= hi)).any())
    return {"n": int(len(y)), "accuracy": float((pred == y).mean()), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "quadratic_kappa": float(cohen_kappa_score(y, pred, weights="quadratic")),
            "within_one_level": float((abs(pred - y) <= 1).mean()), "ece": float(ece),
            "mean_confidence": float(conf.mean()), "per_level": per_level,
            "confusion": confusion_matrix(y, pred, labels=range(len(HER2_LEVELS))).tolist()}


def _setup(cfg_path: str):
    cfg = load_config(cfg_path)
    dcfg = load_config(cfg["data_config"])
    seed_everything(cfg["seed"])
    device = torch.device(os.environ.get("HER2VS_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    index = pd.read_csv(resolve(dcfg["paths"]["index_csv"]), dtype={"her2": str})
    return cfg, dcfg, device, index, resolve(dcfg["paths"]["raw_root"])


def train(args) -> None:
    from her2vs.train_pix2pix import atomic_save, use_amp
    cfg, dcfg, device, index, root = _setup(args.config)
    tcfg, mcfg = cfg["train"], cfg["model"]
    amp = use_amp(tcfg["amp"], device)
    run_dir = resolve(os.environ.get("HER2VS_OUTPUT_ROOT") or cfg["output_root"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    tr = index[index.split == "train"]
    va = index[index.split == "val"]
    train_ds = IHCDataset(tr, root, mcfg["input_size"], True, tcfg["color_jitter"], seed=cfg["seed"])
    val_dl = DataLoader(IHCDataset(va, root, mcfg["input_size"], False), batch_size=tcfg["batch_size"],
                        num_workers=tcfg["num_workers"])
    freq = np.bincount(tr["label"], minlength=len(HER2_LEVELS)) / len(tr)
    w = (1.0 / freq) ** tcfg["class_weight_power"]
    w = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    print(f"device {device}, amp={amp}, class freq {np.round(freq, 3).tolist()}, weights {w.cpu().numpy().round(2).tolist()}")

    model = build_model(mcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tcfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best = 0, -1.0
    latest = run_dir / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); start, best = ck["epoch"], ck["best"]
        print(f"Resumed after epoch {start}")
    log = open(run_dir / "log.jsonl", "a")
    for epoch in range(start, tcfg["epochs"]):
        model.train()
        train_ds.set_epoch(epoch)
        g = torch.Generator().manual_seed(cfg["seed"] * 1000 + epoch)
        dl = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True, generator=g, drop_last=True,
                        num_workers=tcfg["num_workers"], pin_memory=True)
        t0, tot, n = time.time(), 0.0, 0
        for b in dl:
            x, y = b["x"].to(device, non_blocking=True), b["y"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(x).float(), y, weight=w)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        lg, yv, _ = logits_of(model, val_dl, device, amp=amp)
        m = metrics(yv, np.exp(lg))
        rec = {"epoch": epoch + 1, "train_loss": tot / n, "val_balanced_accuracy": m["balanced_accuracy"],
               "val_kappa": m["quadratic_kappa"], "val_acc": m["accuracy"], "min": round((time.time() - t0) / 60, 2)}
        print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        score = m["balanced_accuracy"]
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch + 1, "val": m}, run_dir / "best.pt")
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "scaler": scaler.state_dict(), "epoch": epoch + 1, "best": best}, latest)
    # temperature on val (real IHC), stored in best.pt
    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    lg, yv, _ = logits_of(model, val_dl, device, cfg["eval"]["tta"], amp)
    ck["temperature"] = fit_temperature(lg, yv)
    torch.save(ck, run_dir / "best.pt")
    print(f"best epoch {ck['epoch']}, val balanced acc {best:.3f}, temperature {ck['temperature']:.3f}")


def predict(args) -> None:
    from her2vs.train_pix2pix import use_amp
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    dcfg = load_config(cfg["data_config"])
    device = torch.device(os.environ.get("HER2VS_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = use_amp(cfg["train"]["amp"], device)
    index = pd.read_csv(resolve(dcfg["paths"]["index_csv"]), dtype={"her2": str})
    df = index[index.split == args.split]
    gen_dir = None if args.source == "real" else PROJECT_ROOT / "results" / "precomputed" / args.source / args.split
    if gen_dir is not None:
        df = df[df["name"].map(lambda n: (gen_dir / n).exists())]
    model = build_model({**cfg["model"], "pretrained": False}).to(device)
    model.load_state_dict(ck["model"])
    dl = DataLoader(IHCDataset(df, resolve(dcfg["paths"]["raw_root"]), cfg["model"]["input_size"], False, gen_dir=gen_dir),
                    batch_size=16, num_workers=cfg["train"]["num_workers"])
    lg, y, names = logits_of(model, dl, device, cfg["eval"]["tta"], amp)
    prob = torch.softmax(torch.tensor(lg) / ck.get("temperature", 1.0), 1).numpy()
    out = pd.DataFrame(prob, columns=[f"p_{l}" for l in HER2_LEVELS])
    out.insert(0, "name", names); out.insert(1, "label", y)
    out["pred"] = prob.argmax(1); out["pred_her2"] = [HER2_LEVELS[i] for i in out["pred"]]; out["confidence"] = prob.max(1)
    res = PROJECT_ROOT / "results" / "classifier"
    res.mkdir(parents=True, exist_ok=True)
    out.to_csv(res / f"pred_{args.tag or args.source}_{args.split}.csv", index=False)
    print(json.dumps(metrics(y, prob), indent=2))


def image_uncertainty(gen: str, split: str, names) -> pd.Series:
    """Mean block DAB uncertainty over tissue blocks (Phase 3 blocks file), else over all blocks."""
    bf = PROJECT_ROOT / "results" / gen / f"uncertainty_{split}" / "blocks.csv.gz"
    if bf.exists():
        return pd.read_csv(bf).groupby("name")["unc"].mean()
    d = PROJECT_ROOT / "results" / "precomputed" / gen / f"{split}_uncertainty"
    vals = {n: float(np.load(p)["unc_dab_block"].mean()) for n in names if (p := d / (n.rsplit(".", 1)[0] + ".npz")).exists()}
    return pd.Series(vals)


def uncertainty_link(q: pd.DataFrame) -> dict | None:
    """Does image-level uncertainty flag misclassified generated images?

    q has columns label, pred, confidence and unc (mean DAB uncertainty), one row per image.
    AUROC 0.5 means the uncertainty ranks wrong and right images no better than chance.
    """
    from scipy.stats import mannwhitneyu
    from sklearn.metrics import roc_auc_score
    q = q.assign(wrong=q["pred"] != q["label"])
    if not (q["wrong"].any() and (~q["wrong"]).any()):
        return None
    u = mannwhitneyu(q.loc[q.wrong, "unc"], q.loc[~q.wrong, "unc"], alternative="greater")
    return {
        "n_wrong": int(q.wrong.sum()), "n_right": int((~q.wrong).sum()),
        "median_unc_wrong": float(q.loc[q.wrong, "unc"].median()), "median_unc_right": float(q.loc[~q.wrong, "unc"].median()),
        "auroc_unc_detects_wrong": float(roc_auc_score(q.wrong, q.unc)),
        "auroc_low_confidence_detects_wrong": float(roc_auc_score(q.wrong, -q.confidence)),
        "mannwhitney_p_one_sided": float(u.pvalue),
        # within each true level, since uncertainty differs by level (3+ is browner)
        "auroc_unc_per_level": {HER2_LEVELS[l]: float(roc_auc_score(g.wrong, g.unc))
                                for l, g in q.groupby("label") if g.wrong.nunique() == 2},
        "error_rate_by_uncertainty_tercile": {
            t: float(g.wrong.mean()) for t, g in q.groupby(pd.qcut(q.unc.rank(method="first"), 3,
                                                                   labels=["low", "mid", "high"]), observed=True)}}


def report(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = PROJECT_ROOT / "results" / "classifier"
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, src in zip(axes, (args.real, args.gen)):
        p = pd.read_csv(res / f"pred_{src}_{args.split}.csv")
        prob = p[[f"p_{l}" for l in HER2_LEVELS]].to_numpy()
        m = metrics(p["label"].to_numpy(), prob)
        out["real" if src == args.real else src] = m
        if src == args.real:
            out["real_source"] = src
        cm = np.array(m["confusion"])
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="w" if cmn[i, j] > 0.5 else "k")
        ax.set_xticks(range(4), HER2_LEVELS); ax.set_yticks(range(4), HER2_LEVELS)
        ax.set_xlabel("predicted"); ax.set_ylabel("slide-level label")
        ax.set_title(f"{'real IHC (' + src + ')' if src == args.real else 'generated IHC (' + src + ')'}\n"
                     f"bal. acc {m['balanced_accuracy']:.2f}, kappa {m['quadratic_kappa']:.2f}", fontsize=9)
    fig.tight_layout(); fig.savefig(res / f"confusion_{args.gen}_{args.split}.png", dpi=150); plt.close(fig)

    # are misclassified generated images more uncertain?
    p = pd.read_csv(res / f"pred_{args.gen}_{args.split}.csv")
    p["wrong"] = p["pred"] != p["label"]
    unc = image_uncertainty(args.gen, args.split, p["name"])
    p["unc"] = p["name"].map(unc)
    q = p.dropna(subset=["unc"])
    link = uncertainty_link(q)
    if link is not None:
        out["misclassified_vs_uncertainty"] = link
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        ax.boxplot([q.loc[~q.wrong, "unc"], q.loc[q.wrong, "unc"]], tick_labels=["correct", "misclassified"])
        ax.set_ylabel("mean DAB uncertainty"); ax.set_title(f"HER2 score on generated IHC ({args.gen})", fontsize=9)
        fig.tight_layout(); fig.savefig(res / f"unc_vs_misclassified_{args.gen}_{args.split}.png", dpi=150); plt.close(fig)
    # agreement between score on generated and on real IHC of the same pair
    r = pd.read_csv(res / f"pred_{args.real}_{args.split}.csv").set_index("name")
    p = p.set_index("name").join(r[["pred"]].rename(columns={"pred": "pred_real"}), how="inner")
    out["agreement_generated_vs_real_prediction"] = float((p["pred"] == p["pred_real"]).mean())
    with open(res / f"report_{args.gen}_{args.split}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--config", default="configs/classifier.yaml")
    p = sub.add_parser("predict"); p.add_argument("--ckpt", required=True); p.add_argument("--split", default="test")
    p.add_argument("--source", default="real", help="'real' or a generator name under results/precomputed/")
    p.add_argument("--tag", default=None, help="output name instead of the source, e.g. real_light512 for real IHC "
                                               "read from the light copy (set HER2VS_RAW_ROOT)")
    r = sub.add_parser("report"); r.add_argument("--gen", required=True); r.add_argument("--split", default="test")
    r.add_argument("--real", default="real", help="reference predictions on real IHC (real_light512 for light-copy models)")
    args = ap.parse_args()
    {"train": train, "predict": predict, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
