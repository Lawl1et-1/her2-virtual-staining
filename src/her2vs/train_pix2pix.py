"""Train the Pyramid Pix2Pix baseline, resumable across Kaggle/Colab sessions.

Usage:
    python -m her2vs.train_pix2pix --config configs/pyramidp2p.yaml
Rerunning the same command resumes from <output_root>/<run_name>/latest.pt,
including the position inside the current epoch.

Resume design:
- latest.pt is written every `ckpt_every` iterations, atomically (tmp + rename),
  with G, D, optimisers, AMP scaler, epoch, iteration-in-epoch.
- The sample order of an epoch is a permutation drawn from (seed, epoch), so a
  resumed epoch skips exactly the batches already seen.
- Augmentation randomness depends on (seed, epoch, index), so it is identical
  after resume.
- `max_hours` stops training cleanly (checkpoint saved) before the session ends.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from her2vs.data.dataset import PairedBCIDataset, to_image
from her2vs.eval.metrics import block_dab_error, psnr, ssim
from her2vs.models.losses import GANLoss, PyramidL1
from her2vs.models.networks import PatchDiscriminator, ResnetGenerator, init_weights
from her2vs.utils import deep_update, load_config, resolve, seed_everything


def build_generator(mcfg: dict) -> ResnetGenerator:
    return ResnetGenerator(ngf=mcfg["ngf"], n_blocks=mcfg["n_blocks"], dropout=mcfg["dropout"])


def eta_h(spi: float, epoch: int, it: int, n_batches: int, epochs: int | None = None) -> float:
    """Hours left at the current speed (validation passes not included)."""
    epochs = epochs if epochs is not None else ETA_EPOCHS[0]
    return spi * ((epochs - epoch) * n_batches - (it + 1)) / 3600


ETA_EPOCHS = [0]


def use_amp(setting, device: torch.device) -> bool:
    """'auto' enables fp16 only on GPUs with tensor cores (T4, P100 excluded).

    Measured on a GTX 1660 Ti (no tensor cores): fp16 was 4x SLOWER than fp32.
    P100 (sm_60) has fast fp16 but no tensor cores; auto keeps fp32 there.
    """
    if device.type != "cuda" or setting is False:
        return False
    if setting is True:
        return True
    major, _ = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name()
    return major >= 7 and "GTX 16" not in name


def check_finite(loss: torch.Tensor, which: str, step: int, amp: bool) -> None:
    """Stop BEFORE a non-finite loss updates the weights; latest.pt stays the last good state.

    With fp32 a NaN/inf loss means divergence. With AMP, GradScaler would skip
    the step, but a NaN in the forward pass is still treated as a failure here.
    """
    if not torch.isfinite(loss):
        raise FloatingPointError(
            f"Non-finite {which} loss at step {step} (amp={amp}). Weights were not updated; "
            "latest.pt is the last good checkpoint. " + ("Set amp: false." if amp else "Lower lr or check data."))


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lr_factor(epoch: int, tcfg: dict) -> float:
    d, n = tcfg["decay_from_epoch"], tcfg["epochs"]
    return 1.0 if epoch < d else max(0.0, 1.0 - (epoch - d + 1) / (n - d + 1))


@torch.no_grad()
def validate(G, val_ds, device, n: int, amp: bool) -> dict:
    G.eval()
    rows = []
    for i in range(min(n, len(val_ds))):
        item = val_ds[i]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            fake = G(item["he"][None].to(device))[0].float()
        f, r, h = to_image(fake), to_image(item["ihc"]), to_image(item["he"])
        rows.append({"psnr": psnr(f, r), "ssim": ssim(f, r), "dab_block_mae": block_dab_error(f, r, h)["dab_block_mae"]})
    G.train()
    return pd.DataFrame(rows).mean().to_dict()


@torch.no_grad()
def save_samples(G, val_ds, device, path: Path, amp: bool, n: int = 4) -> None:
    G.eval()
    rows = []
    for i in range(min(n, len(val_ds))):
        item = val_ds[i]
        he = item["he"][None].to(device)
        # sample on the centre crop (half the side) to keep files small
        H = he.shape[-1]; a, b = H // 4, 3 * H // 4
        he = he[..., a:b, a:b]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            fake = G(he)[0].float()
        rows.append(np.concatenate([to_image(he[0]), to_image(fake), to_image(item["ihc"][:, a:b, a:b])], 1))
    Image.fromarray(np.concatenate(rows, 0)).resize((768, 256 * len(rows))).save(path, quality=85)
    G.train()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pyramidp2p.yaml")
    ap.add_argument("--max-iters", type=int, default=None, help="debug: stop after N iterations")
    ap.add_argument("--output-root", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    # data_overrides lets a training config change e.g. the crop size or the
    # dataset location without editing the shared data.yaml
    dcfg = deep_update(load_config(cfg["data_config"]), cfg.get("data_overrides"))
    if os.environ.get("HER2VS_RAW_ROOT"):
        dcfg["paths"]["raw_root"] = os.environ["HER2VS_RAW_ROOT"]
    tcfg, mcfg, lcfg = cfg["train"], cfg["model"], cfg["loss"]
    ETA_EPOCHS[0] = tcfg["epochs"]
    seed_everything(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    device = torch.device(os.environ.get("HER2VS_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = use_amp(tcfg["amp"], device)
    print(f"device {device} ({torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'}), amp={amp}")

    run_dir = resolve(args.output_root or os.environ.get("HER2VS_OUTPUT_ROOT") or cfg["output_root"]) / cfg["run_name"]
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump({"train": cfg, "data": dcfg}, f, indent=2)

    index = pd.read_csv(resolve(dcfg["paths"]["index_csv"]), dtype={"her2": str})
    root = resolve(dcfg["paths"]["raw_root"])
    train_ds = PairedBCIDataset(index, root, "train", dcfg, train=True, seed=cfg["seed"])
    val_ds = PairedBCIDataset(index, root, "val", dcfg, train=False)

    G = build_generator(mcfg).to(device)
    D = PatchDiscriminator(ndf=mcfg["ndf"], n_layers=mcfg["d_layers"]).to(device)
    init_weights(G)
    init_weights(D)
    optG = torch.optim.Adam(G.parameters(), lr=tcfg["lr"], betas=tuple(tcfg["betas"]))
    optD = torch.optim.Adam(D.parameters(), lr=tcfg["lr"], betas=tuple(tcfg["betas"]))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gan_loss = GANLoss(lcfg["gan_mode"]).to(device)
    pyr_loss = PyramidL1(lcfg["pyramid_scales"]).to(device)

    start_epoch, start_iter, step, best_val = 0, 0, 0, float("inf")
    latest = run_dir / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, start_iter, step, best_val = ck["epoch"], ck["iter_in_epoch"], ck["step"], ck["best_val"]
        print(f"Resumed from epoch {start_epoch}, iter {start_iter}, step {step}")

    def checkpoint(epoch: int, it: int) -> None:
        atomic_save({"G": G.state_dict(), "D": D.state_dict(), "optG": optG.state_dict(), "optD": optD.state_dict(),
                     "scaler": scaler.state_dict(), "epoch": epoch, "iter_in_epoch": it, "step": step,
                     "best_val": best_val, "config": cfg}, latest)

    log_path = run_dir / "train_log.csv"
    log_f = open(log_path, "a", newline="")
    logger = csv.writer(log_f)
    if log_path.stat().st_size == 0:
        logger.writerow(["step", "epoch", "lr", "loss_D", "loss_G_gan", "loss_G_pyr", "sec_per_iter"])

    def train_loop() -> bool:
        nonlocal step, best_val, pos
        stop = False
        for epoch in range(start_epoch, tcfg["epochs"]):
            for opt in (optG, optD):
                for g in opt.param_groups:
                    g["lr"] = tcfg["lr"] * lr_factor(epoch, tcfg)
            train_ds.set_epoch(epoch)
            perm = np.random.default_rng([cfg["seed"], epoch]).permutation(len(train_ds))
            n_batches = len(perm) // bs
            skip = start_iter if epoch == start_epoch else 0
            loader = DataLoader(Subset(train_ds, perm[skip * bs : n_batches * bs].tolist()), batch_size=bs, shuffle=False,
                                num_workers=tcfg["num_workers"], pin_memory=True, drop_last=True,
                                persistent_workers=False)
            t_it = time.time()
            for it, batch in enumerate(loader, start=skip):
                he, real = batch["he"].to(device, non_blocking=True), batch["ihc"].to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    fake = G(he)
                    # D step
                    pred_real = D(torch.cat([he, real], 1))
                    pred_fake = D(torch.cat([he, fake.detach()], 1))
                    loss_D = 0.5 * (gan_loss(pred_real, True) + gan_loss(pred_fake, False))
                check_finite(loss_D, "D", step, amp)
                optD.zero_grad(set_to_none=True)
                scaler.scale(loss_D).backward()
                scaler.step(optD)
                # G step
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    loss_gan = gan_loss(D(torch.cat([he, fake], 1)), True)
                    loss_pyr, _ = pyr_loss(fake.float(), real.float())
                    loss_G = lcfg["lambda_gan"] * loss_gan + lcfg["lambda_pyramid"] * loss_pyr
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
                    logger.writerow([step, epoch, optG.param_groups[0]["lr"], float(loss_D), float(loss_gan), float(loss_pyr), round(spi, 4)])
                    log_f.flush()
                    print(f"ep {epoch} it {it + 1}/{n_batches} step {step} D {float(loss_D):.3f} "
                          f"G_gan {float(loss_gan):.3f} G_pyr {float(loss_pyr):.4f} {spi:.3f}s/it ETA {eta_h(spi, epoch, it, n_batches):.1f} h", flush=True)
                if step % tcfg["sample_every"] == 0:
                    save_samples(G, val_ds, device, run_dir / "samples" / f"step{step:07d}.jpg", amp)
                if step % tcfg["ckpt_every"] == 0:
                    checkpoint(epoch, it + 1)
                hours = (time.time() - t0) / 3600
                if hours > tcfg["max_hours"] or (args.max_iters and step >= args.max_iters):
                    checkpoint(epoch, it + 1)
                    print(f"Stopping at step {step} ({hours:.2f} h). Rerun the same command to resume.")
                    stop = True
                    break
            if stop:
                break

            # end of epoch
            if (epoch + 1) % tcfg["keep_every_epochs"] == 0:
                torch.save({"G": G.state_dict(), "epoch": epoch + 1, "config": cfg}, run_dir / f"G_epoch{epoch + 1:03d}.pt")
            if (epoch + 1) % cfg["eval"]["every_epochs"] == 0:
                val = validate(G, val_ds, device, cfg["eval"]["n_val_images"], amp)
                val.update(epoch=epoch + 1, step=step)
                with open(run_dir / "val_log.jsonl", "a") as f:
                    f.write(json.dumps(val) + "\n")
                print(f"val epoch {epoch + 1}: {val}", flush=True)
                if val["dab_block_mae"] < best_val:
                    best_val = val["dab_block_mae"]
                    torch.save({"G": G.state_dict(), "epoch": epoch + 1, "val": val, "config": cfg}, run_dir / "G_best_val.pt")
            checkpoint(epoch + 1, 0)
            pos = (epoch + 1, 0)

        return stop

    t0 = time.time()
    bs = tcfg["batch_size"]
    stop = False
    pos = (start_epoch, start_iter)  # last completed (epoch, iteration), for Ctrl+C
    try:
        stop = train_loop()
    except KeyboardInterrupt:
        checkpoint(*pos)
        print(f"Interrupted: checkpoint saved at epoch {pos[0]}, iteration {pos[1]}. Rerun the same command to resume.")
        log_f.close()
        return
    if not stop:
        torch.save({"G": G.state_dict(), "epoch": tcfg["epochs"], "config": cfg}, run_dir / "G_final.pt")
        print("Training finished.")
    log_f.close()


if __name__ == "__main__":
    main()
