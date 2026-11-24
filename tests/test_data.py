"""Data pipeline tests on a synthetic BCI-like folder (no real data needed)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from her2vs.data.alignment import pair_alignment
from her2vs.data.bci import add_val_split, build_index, check_no_leakage
from her2vs.data.dataset import PairedBCIDataset, dihedral, to_image
from her2vs.data.stain import tissue_mask

CFG = {
    "patch": {"train_size": 128, "eval_size": 256, "min_tissue_fraction": 0.5, "max_crop_tries": 10},
    "augment": {"dihedral": True, "he_stain_jitter": {"enabled": True, "sigma_scale": 0.05, "sigma_shift": 0.01},
                "he_brightness": 0.05},
    "normalize": {"mean": [0.5] * 3, "std": [0.5] * 3},
}
LEVELS = ["0", "1+", "2+", "3+"]


def fake_tissue(rng, size=256):
    """Pinkish tissue with dark-purple 'nuclei' blobs on white background."""
    img = np.full((size, size, 3), 240, np.uint8)
    img[size // 8 :, :] = (200, 120, 170)
    for _ in range(80):
        y, x = rng.integers(0, size - 6, 2)
        img[y : y + 6, x : x + 6] = (70, 40, 120)
    return img


@pytest.fixture()
def bci_root(tmp_path):
    rng = np.random.default_rng(0)
    pid = 0
    for split, n in (("train", 40), ("test", 12)):
        for mod in ("HE", "IHC"):
            (tmp_path / mod / split).mkdir(parents=True)
        for i in range(n):
            name = f"{pid:05d}_{split}_{LEVELS[i % 4]}.png"
            img = fake_tissue(rng)
            Image.fromarray(img).save(tmp_path / "HE" / split / name)
            Image.fromarray(img[..., ::-1]).save(tmp_path / "IHC" / split / name)
            pid += 1
    return tmp_path


def test_index_and_splits(bci_root):
    df = build_index(bci_root)
    assert len(df) == 52
    assert set(df["her2"]) == set(LEVELS)
    df = add_val_split(df, 0.25, block_size=2, seed=1)
    check_no_leakage(df)
    assert (df["split"] == "val").sum() > 0
    assert (df["split"] == "test").sum() == 12
    # same seed -> same split
    df2 = add_val_split(build_index(bci_root), 0.25, block_size=2, seed=1)
    assert (df["split"] == df2["split"]).all()


def test_unpaired_file_detected(bci_root):
    (bci_root / "IHC" / "train" / "00000_train_0.png").unlink()
    with pytest.raises(ValueError, match="unpaired"):
        build_index(bci_root)


def test_dataset_shapes_and_reproducibility(bci_root):
    df = add_val_split(build_index(bci_root), 0.25, 2, 1)
    ds = PairedBCIDataset(df, bci_root, "train", CFG, train=True, seed=3)
    a, b = ds[0], ds[0]
    assert a["he"].shape == (3, 128, 128) and a["ihc"].shape == (3, 128, 128)
    assert torch.equal(a["he"], b["he"])
    assert a["he"].min() >= -1 and a["he"].max() <= 1
    ev = PairedBCIDataset(df, bci_root, "test", CFG, train=False)
    assert ev[0]["he"].shape == (3, 256, 256)


def test_ihc_target_not_colour_jittered(bci_root):
    """Augmentation must keep IHC pixel values (only geometric transforms)."""
    df = add_val_split(build_index(bci_root), 0.25, 2, 1)
    cfg = {**CFG, "patch": {**CFG["patch"], "train_size": 256}}
    ds = PairedBCIDataset(df, bci_root, "train", cfg, train=True, seed=0)
    item = ds[0]
    raw = np.asarray(Image.open(bci_root / ds.df.iloc[0]["ihc_path"]).convert("RGB"))
    got = to_image(item["ihc"])
    assert any(np.array_equal(got, dihedral(raw, k)) for k in range(8))


def test_dihedral_group():
    x = np.arange(2 * 3 * 3).reshape(2, 3, 3)
    outs = {dihedral(x, k).tobytes() for k in range(8)}
    assert len(outs) == 8


def test_alignment_recovers_known_shift():
    rng = np.random.default_rng(0)
    img = fake_tissue(rng, 512)
    shifted = np.roll(img, (5, -7), axis=(0, 1))
    tiles = pair_alignment(shifted, img, tile=256, min_tissue=0.3)
    inner = [t for t in tiles if t["y"] >= 256]
    assert inner and all((t["dy"], t["dx"]) == (5, -7) for t in inner)
    assert all(t["ncc_shifted"] > 0.99 for t in inner)


def test_tissue_mask():
    # grey background as dark as real BCI slides (~0.68) must not count as tissue
    img = np.full((100, 100, 3), 175, np.uint8)
    img[:50] = (200, 100, 150)
    m = tissue_mask(img)
    assert m[:40].all() and not m[60:].any()


def test_light_copy_fallback_and_scaled_metrics(tmp_path):
    """The .png index works on the .jpg light copy, and metrics keep the same physical scale at 512 px."""
    from PIL import Image
    from her2vs.data.alignment import multiscale_ncc
    from her2vs.data.dataset import load_rgb
    from her2vs.eval.metrics import block_dab_error
    rng = np.random.default_rng(0)
    img = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    Image.fromarray(img).save(tmp_path / "a.jpg", quality=95, subsampling=0)
    assert load_rgb(tmp_path / "a.png").shape == (64, 64, 3)
    # a smooth synthetic pair: the 512 version is the 1024 version downsampled by 2
    yy, xx = np.mgrid[0:1024, 0:1024]
    he = np.stack([150 + 60 * np.sin(xx / 90.0), 90 + 40 * np.cos(yy / 70.0), 170 + 0 * xx], -1).astype(np.uint8)
    ihc = np.roll(he, 8, axis=1)
    he5, ihc5 = he[::2, ::2], ihc[::2, ::2]
    full, half = block_dab_error(ihc, he, he), block_dab_error(ihc5, he5, he5)
    assert full["block_err"].shape == half["block_err"].shape == (16, 16)
    n_full, n_half = multiscale_ncc(he, ihc), multiscale_ncc(he5, ihc5)
    for k in n_full:
        assert abs(n_full[k] - n_half[k]) < 0.05, (k, n_full[k], n_half[k])
