"""ASP model, loss and uncertainty tests (CPU, small inputs)."""
import numpy as np
import pytest
import torch

from her2vs.models.asp import (GaussPyramidL1, PatchNCELoss, PatchSampleF, UnconditionalD, asp_weight_p, encode,
                               feature_channels, nce_layer_ids, nce_loss)
from her2vs.models.networks import ResnetGenerator
from her2vs.uncertainty import sample_outputs, set_mc_dropout, tta_apply, tta_invert, uncertainty_maps


def small_G(dropout=0.5):
    return ResnetGenerator(ngf=8, n_blocks=6, dropout=dropout)


def test_layer_taps_match_authors_layout():
    G = small_G()
    ids = nce_layer_ids(G)
    assert len(ids) == 5 and ids[0] == 0 and ids == sorted(ids)
    chans = feature_channels(G, ids, "cpu")
    assert chans == [3, 16, 32, 32, 32]  # RGB, down1, down2, block1, block5 (ngf=8)
    feats = encode(G, torch.zeros(1, 3, 64, 64), ids)
    assert [f.shape[-1] for f in feats] == [70, 32, 16, 16, 16]  # first tap is the reflection-padded input


def test_asp_schedule_matches_authors():
    # authors' launcher: 30 + 10 epochs -> p = 1 up to epoch 31, then 4 - 4t
    assert asp_weight_p(1, 30, 10) == 1.0
    assert asp_weight_p(31, 30, 10) == 1.0
    assert asp_weight_p(32, 30, 10) == pytest.approx(0.9)
    assert asp_weight_p(40, 30, 10) == pytest.approx(0.1)


def test_patchnce_prefers_correct_positives():
    crit = PatchNCELoss(0.07)
    k = torch.nn.functional.normalize(torch.randn(2, 64, 16), dim=-1)
    good = crit(k.clone(), k)
    bad = crit(k[:, torch.randperm(64)], k)
    assert good < bad
    # adaptive weights keep the loss finite and change it
    assert torch.isfinite(crit(k.clone(), k, p_uniform=0.1))


def test_full_asp_objective_backward():
    G = small_G()
    ids = nce_layer_ids(G)
    Fnet = PatchSampleF(feature_channels(G, ids, "cpu"), nc=32)
    D = UnconditionalD(ndf=8, n_layers=3)
    he, real = torch.rand(2, 3, 64, 64) * 2 - 1, torch.rand(2, 3, 64, 64) * 2 - 1
    fake = G(he)
    crit = PatchNCELoss()
    loss = (D(fake).mean() + nce_loss(G, Fnet, crit, he, fake, ids, 32)
            + nce_loss(G, Fnet, crit, real, fake, ids, 32, 0.5) + GaussPyramidL1()(fake, real))
    loss.backward()
    assert all(p.grad is not None for p in Fnet.parameters())
    assert G.model[1].weight.grad is not None


def test_tta_roundtrip():
    x = torch.randn(1, 3, 8, 8)
    for k in range(8):
        assert torch.equal(tta_invert(tta_apply(x, k), k), x)


def test_mc_dropout_sampling_and_maps():
    G = small_G(dropout=0.5)
    he = torch.rand(1, 3, 128, 128) * 2 - 1
    s = sample_outputs([G], he, tta=[0, 4], mc_samples=3, amp=False)
    assert s.shape == (6, 3, 128, 128)
    assert s.std(0).mean() > 0  # dropout makes samples differ
    assert not any(m.training for m in G.modules())  # dropout switched off afterwards
    maps = uncertainty_maps(s)
    # pooling follows physical size: 16x16 block grid for any full image, 256x256 map capped at the input size
    assert maps["unc_dab_256"].shape == (128, 128) and maps["unc_dab_block"].shape == (16, 16)
    # no dropout and identity TTA only -> zero uncertainty
    G0 = small_G(dropout=0.0)
    s0 = sample_outputs([G0], he, tta=[0], mc_samples=4, amp=False)
    assert s0.shape[0] == 1
    assert set_mc_dropout(G0, True) == 0
    assert np.allclose(uncertainty_maps(torch.cat([s0, s0])) ["unc_rgb_block"], 0)


def test_tiled_inference_matches_full_for_pointwise_model():
    from her2vs.inference import predict_tiled
    G = torch.nn.Conv2d(3, 3, 1)  # pointwise: tiling must give exactly the full-image result
    x = torch.randn(2, 3, 100, 100)
    with torch.no_grad():
        assert torch.allclose(predict_tiled(G, x, 32), G(x), atol=1e-5)
        assert torch.allclose(predict_tiled(G, x, None), G(x))


class _TinyVal(torch.utils.data.Dataset):
    """Stands in for PairedBCIDataset(train=False): tensors in [-1, 1]."""
    def __init__(self, n=5, size=64):
        g = torch.Generator().manual_seed(0)
        self.items = [{"he": torch.rand(3, size, size, generator=g) * 2 - 1,
                       "ihc": torch.rand(3, size, size, generator=g) * 2 - 1, "name": f"{i}.png"} for i in range(n)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def test_validate_asp_tiled_and_selection():
    from her2vs.train_asp import is_better, validate_asp
    G = small_G()
    G.train()
    out = validate_asp(G, _TinyVal(), "cpu", n=3, amp=False, tile=32, overlap=0.5, kid=False)
    assert out["n_val"] == 3 and {"psnr", "ssim", "dab_block_mae"} <= set(out)
    assert G.training  # back in training mode afterwards
    # lower is better; inf start always improves
    assert is_better({"kid": 0.2}, float("inf"), "kid") == (True, 0.2)
    assert is_better({"kid": 0.3}, 0.2, "kid")[0] is False


def test_collapse_guard():
    from her2vs.train_asp import collapsed
    assert collapsed(0.275, 0.075, 2.0)          # the asp256d5 run at epoch 20
    assert not collapsed(0.099, 0.075, 2.0)       # normal fluctuation
    assert not collapsed(0.5, float("inf"), 2.0)  # no best yet
    assert not collapsed(0.5, 0.075, None)        # guard off by default
