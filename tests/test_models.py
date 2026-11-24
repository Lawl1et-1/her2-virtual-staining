"""Model and loss sanity tests (CPU, small inputs)."""
import torch

from her2vs.models.losses import GANLoss, PyramidL1
from her2vs.models.networks import PatchDiscriminator, ResnetGenerator, init_weights
from her2vs.train_pix2pix import lr_factor


def test_generator_shapes_fully_convolutional():
    G = ResnetGenerator(ngf=8, n_blocks=2, dropout=0.5)
    init_weights(G)
    for s in (64, 128):
        y = G(torch.randn(1, 3, s, s))
        assert y.shape == (1, 3, s, s) and y.abs().max() <= 1


def test_dropout_makes_train_mode_stochastic():
    G = ResnetGenerator(ngf=8, n_blocks=2, dropout=0.5).train()
    x = torch.randn(1, 3, 64, 64)
    assert not torch.allclose(G(x), G(x))
    G.eval()
    assert torch.allclose(G(x), G(x))


def test_discriminator_patch_output():
    D = PatchDiscriminator(ndf=8)
    assert D(torch.randn(2, 6, 256, 256)).shape == (2, 1, 30, 30)  # 70x70 PatchGAN on 256 input


def test_pyramid_loss():
    loss = PyramidL1([0, 1, 2, 3])
    x = torch.rand(1, 3, 64, 64) * 2 - 1
    total, parts = loss(x, x.clone())
    assert float(total) == 0 and len(parts) == 4
    # a 1-pixel shift is penalised less at coarse scales than at full resolution
    _, parts = loss(x, torch.roll(x, 1, dims=-1))
    assert parts[-1] < parts[0]


def test_gan_loss_and_lr_schedule():
    g = GANLoss("vanilla")
    assert float(g(torch.full((1, 1, 4, 4), 10.0), True)) < 1e-3
    cfg = {"decay_from_epoch": 30, "epochs": 60}
    assert lr_factor(0, cfg) == 1.0 and lr_factor(29, cfg) == 1.0
    assert 0 < lr_factor(45, cfg) < 1 and lr_factor(59, cfg) > 0
