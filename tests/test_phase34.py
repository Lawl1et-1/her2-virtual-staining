"""Phase 3 analysis and Phase 4 classifier helpers (CPU, synthetic data)."""
import numpy as np
import pandas as pd

from her2vs.classifier import fit_temperature, metrics
from her2vs.eval.uncertainty_analysis import FRACS, correlations, curves, sparsification


def test_sparsification_oracle_and_random():
    rng = np.random.default_rng(0)
    err = rng.random(2000)
    oracle = sparsification(err, err)
    assert np.all(np.diff(oracle) <= 1e-12) and np.isclose(oracle[0], err.mean())
    rand = sparsification(err, rng.random(2000))
    assert abs(rand[-5] - err.mean()) < 0.05  # random removal keeps the mean roughly flat


def test_informative_uncertainty_beats_random_and_noise_does_not():
    rng = np.random.default_rng(1)
    err = rng.gamma(2, 1, 5000)
    good = err + rng.normal(0, 0.5, 5000)
    c = curves(err, good, rng.random(5000))
    assert c["scores"]["uncertainty"]["AURG"] > 0.1
    assert abs(c["scores"]["dab_magnitude"]["AURG"]) < 0.05  # here "mag" is pure noise
    assert c["scores"]["uncertainty"]["AUSE"] < c["scores"]["dab_magnitude"]["AUSE"]
    assert len(c["uncertainty"]) == len(FRACS)


def test_correlations_partial_removes_shared_confound():
    rng = np.random.default_rng(2)
    n_img, n_blk = 40, 50
    mag = rng.random(n_img * n_blk)
    err = mag + rng.normal(0, 0.1, mag.size)
    unc = mag + rng.normal(0, 0.1, mag.size)  # tracks error only through mag
    b = pd.DataFrame({"name": np.repeat(np.arange(n_img), n_blk), "unc": unc, "err": err, "mag": mag})
    c = correlations(b, n_boot=20)
    assert c["pooled_blocks"]["rho"] > 0.8
    assert abs(c["pooled_blocks_partial_given_mag"]) < 0.15


def test_classifier_metrics_and_temperature():
    y = np.array([0, 1, 2, 3] * 25)
    prob = np.eye(4)[y] * 0.7 + 0.075
    m = metrics(y, prob)
    assert m["accuracy"] == 1.0 and m["quadratic_kappa"] == 1.0 and len(m["confusion"]) == 4
    rng = np.random.default_rng(3)
    logits = np.eye(4)[y] * 10 + rng.normal(0, 1, (100, 4))  # overconfident
    logits[:30] = np.roll(logits[:30], 1, axis=1)             # 30% wrong
    assert fit_temperature(logits, y) > 1.5


def test_per_level_metrics_and_uncertainty_link():
    from her2vs.classifier import HER2_LEVELS, uncertainty_link
    rng = np.random.default_rng(4)
    y = np.repeat(np.arange(4), 50)
    pred = y.copy(); pred[::4] = (y[::4] + 1) % 4          # 25% wrong, spread over levels
    m = metrics(y, np.eye(4)[pred] * 0.9 + 0.025)
    assert set(m["per_level"]) == set(HER2_LEVELS)
    assert all(abs(m["per_level"][l]["recall"] - (pred[y == i] == i).mean()) < 1e-9 and m["per_level"][l]["n"] == 50
               for i, l in enumerate(HER2_LEVELS))
    wrong = pred != y
    q = pd.DataFrame({"label": y, "pred": pred, "confidence": rng.random(200),
                      "unc": wrong + rng.normal(0, 0.3, 200)})   # informative uncertainty
    link = uncertainty_link(q)
    assert link["auroc_unc_detects_wrong"] > 0.9 and link["mannwhitney_p_one_sided"] < 1e-6
    assert len(link["auroc_unc_per_level"]) == 4
    t = link["error_rate_by_uncertainty_tercile"]
    assert t["high"] > t["low"]
    q["unc"] = rng.random(200)                                  # uninformative
    assert abs(uncertainty_link(q)["auroc_unc_detects_wrong"] - 0.5) < 0.15
    assert uncertainty_link(q.assign(pred=q.label)) is None      # nothing wrong -> no link
