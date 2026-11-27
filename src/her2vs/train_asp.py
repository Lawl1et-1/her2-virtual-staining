"""Train the ASP model (main model), resumable, same checkpoint layout as the baseline.

Usage:
    python -m her2vs.train_asp --config configs/asp_kaggle.yaml            # seed from config
    python -m her2vs.train_asp --config configs/asp_kaggle.yaml --seed 43  # extra ensemble member
Rerunning the same command resumes from <output_root>/<run_name>/latest.pt.
G_final.pt / G_best_val.pt hold {"G", "config"} exactly like the baseline, so
her2vs.evaluate_translation and her2vs.uncertainty work unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from her2vs.data.dataset import PairedBCIDataset, load_rgb, to_image
from her2vs.eval.metrics import DistributionMetrics, block_dab_error, psnr, ssim
from her2vs.inference import predict_tiled
from her2vs.models.asp import (GaussPyramidL1, PatchNCELoss, PatchSampleF, UnconditionalD, asp_weight_p, encode,
                               feature_channels, nce_layer_ids, nce_loss)
from her2vs.models.losses import GANLoss
from her2vs.models.networks import init_weights
from her2vs.train_pix2pix import (ETA_EPOCHS, atomic_save, build_generator, check_finite, eta_h, lr_factor,
                                  save_samples, use_amp)
from her2vs.utils import deep_update, load_config, resolve, seed_everything


@torch.no_grad()
def validate_asp(G, val_ds, device, n: int, amp: bool, tile: int | None, overlap: float = 0.5,
                 kid: bool = True) -> dict:
    """Val metrics for checkpoint selection, with the same tiled inference as the test evaluation.

    Phase 2 showed that block DAB error is flat over training (its best value was a
    near-blank epoch-5 output), so it cannot select checkpoints; KID is used instead.
    Images are spread evenly over the val split so every HER2 level is represented.
    """
    G.eval()
    idx = np.unique(np.linspace(0, len(val_ds) - 1, min(n, len(val_ds))).round().astype(int))
    dist = DistributionMetrics(device=str(device), fid=False) if kid else None
    rows, fb, rb = [], [], []
    for i in idx:
        item = val_ds[int(i)]
        fake_t = predict_tiled(G, item["he"][None].to(device), tile or None, overlap=overlap, amp=amp)[0]
        f, r, h = to_image(fake_t), to_image(item["ihc"]), to_image(item["he"])
        bd = block_dab_error(f, r, h)
        rows.append({"psnr": psnr(f, r), "ssim": ssim(f, r), "dab_block_mae": bd["dab_block_mae"],
                     "dab_mean_fake": bd["dab_mean_fake"], "dab_mean_real": bd["dab_mean_real"], "label": item.get("label", -1)})
        if dist is not None:
            fb.append(f); rb.append(r)
            if len(fb) == 16:
                dist.update(fb, rb); fb, rb = [], []
    df = pd.DataFrame(rows)
    out = df[["psnr", "ssim", "dab_block_mae"]].mean().to_dict()
    # Phase 3b success criterion: does the generated stain rise with the HER2 level? (logged, not used for selection)
    by = df.groupby("label")[["dab_mean_fake", "dab_mean_real"]].mean()
    for lab, rr in by.iterrows():
        out[f"dab_fake_L{lab}"] = round(float(rr.dab_mean_fake), 5)
        out[f"dab_real_L{lab}"] = round(float(rr.dab_mean_real), 5)
    from scipy.stats import spearmanr
    out["dab_fake_level_rho"] = float(spearmanr(df.label, df.dab_mean_fake).statistic)
    out["dab_real_level_rho"] = float(spearmanr(df.label, df.dab_mean_real).statistic)
    if dist is not None:
        if fb:
            dist.update(fb, rb)
        out.update(dist.compute())
    out["n_val"] = int(len(idx))
    G.train()
    return out


def collapsed(value: float, best: float, factor: float | None) -> bool:
    """GAN collapse guard: the val criterion (lower is better) jumped to more than factor x its best.

    The 256 px ASP run with a 5-layer discriminator went from val KID 0.075 to 0.275 in 5 epochs
    once the discriminator won (D loss ~0): continuing only burns GPU time."""
    return bool(factor) and np.isfinite(best) and value > factor * best


def is_better(val: dict, best: float, criterion: str) -> tuple[bool, float]:
    """Lower is better for both criteria ('kid' or 'dab_block_mae')."""
    v = float(val[criterion])
    return v < best, v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/asp_kaggle.yaml")
    ap.add_argument("--seed", type=int, default=None, help="override seed (ensemble members); appended to run_name")
    ap.add_argument("--max-iters", type=int, default=None, help="debug: stop after N iterations")
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--max-hours", type=float, default=None, help="override train.max_hours (shared session budget)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg["run_name"] = f"{cfg['run_name']}_seed{cfg['seed']}"
    dcfg = deep_update(load_config(cfg["data_config"]), cfg.get("data_overrides"))
    if os.environ.get("HER2VS_RAW_ROOT"):
        dcfg["paths"]["raw_root"] = os.environ["HER2VS_RAW_ROOT"]
    tcfg, mcfg, lcfg = cfg["train"], cfg["model"], cfg["loss"]
    ETA_EPOCHS[0] = tcfg["epochs"]
    if args.max_hours is not None:
        tcfg["max_hours"] = args.max_hours
    seed_everything(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    device = torch.device(os.environ.get("HER2VS_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = use_amp(tcfg["amp"], device)
    print(f"device {device} ({torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'}), amp={amp}, run {cfg['run_name']}")

    run_dir = resolve(args.output_root or os.environ.get("HER2VS_OUTPUT_ROOT") or cfg["output_root"]) / cfg["run_name"]
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump({"train": cfg, "data": dcfg}, f, indent=2)

    index = pd.read_csv(resolve(dcfg["paths"]["index_csv"]), dtype={"her2": str})
    root = resolve(dcfg["paths"]["raw_root"])
    train_ds = PairedBCIDataset(index, root, "train", dcfg, train=True, seed=cfg["seed"])
    val_ds = PairedBCIDataset(index, root, "val", dcfg, train=False)
    # stored in every checkpoint: 512 = light copy (half magnification); the demo rescales uploads to match
    cfg["data_image_size"] = int(load_rgb(root / train_ds.df.iloc[0]["he_path"]).shape[0])
    print(f"training images: {cfg['data_image_size']} px ({'light copy' if cfg['data_image_size'] < 1024 else 'full size'})")

    G = build_generator(mcfg).to(device)
    init_weights(G)
    layer_ids = nce_layer_ids(G)
    Fnet = PatchSampleF(feature_channels(G, layer_ids, device), nc=lcfg["netF_nc"]).to(device)
    D = UnconditionalD(ndf=mcfg["ndf"], n_layers=mcfg["d_layers"]).to(device)
    init_weights(D)
    betas = tuple(tcfg["betas"])
    optG = torch.optim.Adam(list(G.parameters()) + list(Fnet.parameters()), lr=tcfg["lr"], betas=betas)
    optD = torch.optim.Adam(D.parameters(), lr=tcfg["lr"], betas=betas)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gan_loss = GANLoss(lcfg["gan_mode"]).to(device)
    nce_crit = PatchNCELoss(lcfg["nce_T"])
    gp_loss = GaussPyramidL1(lcfg["gp_weights"]).to(device)
    # Phase 3b candidates (both off by default, so earlier configs train exactly as before):
    # a) paired losses (ASP PatchNCE + Gaussian-pyramid L1) only on pairs that pass the registration check
    paired_only_ok = bool((dcfg.get("registration") or {}).get("enabled")) and lcfg.get("paired_losses_only_registered", True)
    # b) image-level HER2 term, small weight, logged on its own
    lam_her2 = float(lcfg.get("lambda_her2", 0.0))
    her2_term = None
    if lam_her2 > 0:
        from her2vs.models.her2_term import ClassifierTerm, DABLevelTerm
        kind = lcfg.get("her2_term", "dab")
        her2_term = DABLevelTerm() if kind == "dab" else ClassifierTerm(lcfg["her2_classifier_ckpt"], device,
                                                                         lcfg.get("her2_classifier_size"))
        print(f"HER2 term: {kind}, lambda {lam_her2}", flush=True)
    n_const, n_decay = tcfg["decay_from_epoch"], tcfg["epochs"] - tcfg["decay_from_epoch"]
    ecfg = cfg["eval"]
    criterion = ecfg.get("select", "kid")  # checkpoint-selection metric, fixed before training
    val_tile = ecfg.get("tile", dcfg["patch"]["train_size"])  # 0 = full image; default = training crop size

    start_epoch, start_iter, step, best_val = 0, 0, 0, float("inf")
    latest = run_dir / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"]); Fnet.load_state_dict(ck["F"])
        optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, start_iter, step, best_val = ck["epoch"], ck["iter_in_epoch"], ck["step"], ck["best_val"]
        print(f"Resumed from epoch {start_epoch}, iter {start_iter}, step {step}")

    def checkpoint(epoch: int, it: int) -> None:
        atomic_save({"G": G.state_dict(), "D": D.state_dict(), "F": Fnet.state_dict(), "optG": optG.state_dict(),
                     "optD": optD.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "iter_in_epoch": it,
                     "step": step, "best_val": best_val, "config": cfg}, latest)

    log_path = run_dir / "train_log.csv"
    log_f = open(log_path, "a", newline="")
    logger = csv.writer(log_f)
    if log_path.stat().st_size == 0:
        logger.writerow(["step", "epoch", "lr", "asp_p", "loss_D", "loss_G_gan", "loss_nce", "loss_asp", "loss_gp", "sec_per_iter",
                         "loss_her2", "paired_ok_frac", "dab_fake", "dab_real"])

    t0 = time.time()
    bs = tcfg["batch_size"]
    pos = (start_epoch, start_iter)

    def train_loop() -> bool:
        nonlocal step, best_val, pos
        for epoch in range(start_epoch, tcfg["epochs"]):
            for opt in (optG, optD):
                for g in opt.param_groups:
                    g["lr"] = tcfg["lr"] * lr_factor(epoch, tcfg)
            p_uni = asp_weight_p(epoch + 1, n_const, n_decay)  # authors use 1-indexed epochs
            train_ds.set_epoch(epoch)
            perm = np.random.default_rng([cfg["seed"], epoch]).permutation(len(train_ds))
            n_batches = len(perm) // bs
            skip = start_iter if epoch == start_epoch else 0
            loader = DataLoader(Subset(train_ds, perm[skip * bs : n_batches * bs].tolist()), batch_size=bs,
                                shuffle=False, num_workers=tcfg["num_workers"], pin_memory=True, drop_last=True)
            t_it = time.time()
            for it, batch in enumerate(loader, start=skip):
                he, real = batch["he"].to(device, non_blocking=True), batch["ihc"].to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    fake = G(he)
                    loss_D = 0.5 * (gan_loss(D(real), True) + gan_loss(D(fake.detach()), False))
                check_finite(loss_D, "D", step, amp)
                optD.zero_grad(set_to_none=True)
                scaler.scale(loss_D).backward()
                scaler.step(optD)

                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    l_gan = gan_loss(D(fake), True)
                    feat_fake = encode(G, fake, layer_ids)  # shared by both contrastive losses
                    l_nce = nce_loss(G, Fnet, nce_crit, he, fake, layer_ids, lcfg["num_patches"], feat_q=feat_fake)
                    l_asp = nce_loss(G, Fnet, nce_crit, real, fake, layer_ids, lcfg["num_patches"], p_uni, feat_q=feat_fake)
                    l_gp = gp_loss(fake.float(), real.float())
                    # batch size 1 (the setting used): the factor is exactly 0 or 1 for the pair
                    w_pair = batch["paired_ok"].float().mean().to(device) if paired_only_ok else torch.ones((), device=device)
                    loss_G = (lcfg["lambda_gan"] * l_gan + lcfg["lambda_nce"] * l_nce
                              + w_pair * (lcfg["lambda_asp"] * l_asp + lcfg["lambda_gp"] * l_gp))
                    l_her2, her2_info = torch.zeros((), device=device), {}
                    if her2_term is not None:
                        if isinstance(her2_term, DABLevelTerm):
                            l_her2, her2_info = her2_term(fake, real, he)
                        else:
                            l_her2, her2_info = her2_term(fake, batch["label"].to(device))
                        loss_G = loss_G + lam_her2 * l_her2
                check_finite(loss_G, "G", step, amp)
                optG.zero_grad(set_to_none=True)
                scaler.scale(loss_G).backward()
                scaler.step(optG)
                scaler.update()
                step += 1
                pos = (epoch, it + 1)

                if step % tcfg["log_every"] == 0:
                    spi = (time.time() - t_it) / tcfg["log_every"]
                    t_it = time.time()
                    vals = [float(x) for x in (loss_D, l_gan, l_nce, l_asp, l_gp)]
                    logger.writerow([step, epoch, optG.param_groups[0]["lr"], round(p_uni, 3), *vals, round(spi, 4),
                                     float(l_her2), float(w_pair), her2_info.get("dab_fake", ""), her2_info.get("dab_real", "")])
                    log_f.flush()
                    print(f"ep {epoch} it {it + 1}/{n_batches} step {step} D {vals[0]:.3f} G_gan {vals[1]:.3f} "
                          f"nce {vals[2]:.3f} asp {vals[3]:.3f} gp {vals[4]:.4f} "
                          + (f"her2 {float(l_her2):.4f} (x{lam_her2:g} = {lam_her2 * float(l_her2):.3f}) " if her2_term is not None else "")
                          + (f"paired {float(w_pair):.0f} " if paired_only_ok else "")
                          + f"p {p_uni:.2f} {spi:.3f}s/it ETA {eta_h(spi, epoch, it, n_batches):.1f} h", flush=True)
                if step % tcfg["sample_every"] == 0:
                    save_samples(G, val_ds, device, run_dir / "samples" / f"step{step:07d}.jpg", amp)
                if step % tcfg["ckpt_every"] == 0:
                    checkpoint(epoch, it + 1)
                hours = (time.time() - t0) / 3600
                if hours > tcfg["max_hours"] or (args.max_iters and step >= args.max_iters):
                    checkpoint(epoch, it + 1)
                    print(f"Stopping at step {step} ({hours:.2f} h). Rerun the same command to resume.")
                    return True

            if (epoch + 1) % tcfg["keep_every_epochs"] == 0:
                torch.save({"G": G.state_dict(), "epoch": epoch + 1, "config": cfg}, run_dir / f"G_epoch{epoch + 1:03d}.pt")
            if (epoch + 1) % cfg["eval"]["every_epochs"] == 0:
                val = validate_asp(G, val_ds, device, ecfg["n_val_images"], amp, val_tile, ecfg.get("overlap", 0.5),
                                   kid=criterion == "kid" or ecfg.get("kid", True))
                val.update(epoch=epoch + 1, step=step, criterion=criterion)
                with open(run_dir / "val_log.jsonl", "a") as f:
                    f.write(json.dumps(val) + "\n")
                print(f"val epoch {epoch + 1}: {val}", flush=True)
                better, v = is_better(val, best_val, criterion)
                if better:
                    best_val = v
                    torch.save({"G": G.state_dict(), "epoch": epoch + 1, "val": val, "config": cfg}, run_dir / "G_best_val.pt")
                    print(f"new best val {criterion} {v:.4f} at epoch {epoch + 1} -> G_best_val.pt", flush=True)
                elif collapsed(v, best_val, ecfg.get("collapse_factor")):
                    checkpoint(epoch + 1, 0)
                    print(f"COLLAPSE: val {criterion} {v:.4f} > {ecfg['collapse_factor']} x best {best_val:.4f}. "
                          "Training stopped; G_best_val.pt is the model to report.", flush=True)
                    return False
            checkpoint(epoch + 1, 0)
            pos = (epoch + 1, 0)
        return False

    try:
        stopped = train_loop()
    except KeyboardInterrupt:
        checkpoint(*pos)
        print(f"Interrupted: checkpoint saved at epoch {pos[0]}, iteration {pos[1]}. Rerun the same command to resume.")
        log_f.close()
        return
    if not stopped:
        torch.save({"G": G.state_dict(), "epoch": tcfg["epochs"], "config": cfg}, run_dir / "G_final.pt")
        print("Training finished.")
    log_f.close()


if __name__ == "__main__":
    main()
