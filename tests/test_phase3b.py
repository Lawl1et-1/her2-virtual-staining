"""Phase 3b candidates: registration check and image-level HER2 term."""
import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from skimage.color import rgb2hed

from her2vs.data import registration as R
from her2vs.models.her2_term import DABLevelTerm, torch_dab, torch_hed


def _fake_he(seed=0, size=1024):
    """Purple blobs on a pale background: enough haematoxylin texture to register."""
    rng = np.random.default_rng(seed)
    t = gaussian_filter(rng.random((size, size)), 6)
    t = (t - t.min()) / (t.max() - t.min())
    base = np.array([235, 225, 235], np.float32)
    purple = np.array([110, 60, 150], np.float32)
    img = base * (1 - t[..., None]) + purple * t[..., None]
    return img.clip(0, 255).astype(np.uint8)


def test_registration_recovers_known_affine():
    he = _fake_he()
    M = cv2.getRotationMatrix2D((512, 512), 3, 1.0)
    M[0, 2] += 24; M[1, 2] -= 16
    moved = cv2.warpAffine(he, M, (1024, 1024), borderValue=(235, 225, 235))
    r = R.analyse_pair(he, moved)
    assert r["method"].startswith("affine")
    assert abs(abs(r["rot_deg"]) - 3) < 0.5
    assert r["ncc_s8_reg"] > 0.9 > r["ncc_s8_raw"]


def test_registration_does_not_invent_alignment():
    r = R.analyse_pair(_fake_he(1), _fake_he(2))
    assert r["ncc_s8_reg"] < 0.5


def test_torch_hed_matches_skimage():
    x = np.random.default_rng(0).random((2, 16, 16, 3)).astype(np.float32)
    ref = np.stack([rgb2hed(i) for i in x])
    got = torch_hed(torch.from_numpy(x).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).numpy()
    assert np.abs(got - ref).max() < 1e-5


def test_dab_term_zero_on_identity_and_has_gradient():
    he = torch.from_numpy(_fake_he(size=64)).permute(2, 0, 1)[None].float() / 127.5 - 1
    real = torch.rand(1, 3, 64, 64) * 2 - 1
    term = DABLevelTerm()
    loss, info = term(real.clone(), real, he)
    assert float(loss) < 1e-6
    fake = (real * 0.5).requires_grad_(True)
    loss, info = term(fake, real, he)
    loss.backward()
    assert float(loss) > 0 and fake.grad is not None and fake.grad.abs().sum() > 0
    assert set(info) == {"dab_fake", "dab_real"}


def test_more_brown_means_more_dab():
    pale = torch.full((1, 3, 8, 8), 0.9)
    brown = torch.tensor([0.55, 0.35, 0.2]).view(1, 3, 1, 1).expand(1, 3, 8, 8)
    assert torch_dab(brown).mean() > torch_dab(pale).mean()
