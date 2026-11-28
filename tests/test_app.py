"""Headless smoke test of the Streamlit demo (needs the local precomputed results, skipped otherwise)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "results" / "precomputed"
pytest.importorskip("streamlit")
pytestmark = pytest.mark.skipif(not any(PRE.glob("*/test")), reason="no precomputed demo results on this machine")


def _app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=240)
    return at.run()


def test_demo_renders_banner_and_every_model_without_error():
    at = _app()
    assert not at.exception
    text = " ".join(str(e.value) for kind in (at.markdown, at.error, at.warning, at.info, at.caption) for e in kind)
    assert "not a diagnostic tool" in text.lower()
    model_box = at.sidebar.selectbox[0]
    for m in model_box.options:
        model_box.set_value(m if m in model_box.options else model_box.options[0])
        at.run()
        assert not at.exception, m


def test_demo_case_pickers_and_sliders():
    at = _app()
    for choice in at.sidebar.radio[-1].options:
        at.sidebar.radio[-1].set_value(choice).run()
        assert not at.exception, choice
    at.sidebar.slider[0].set_value(0.9).run()
    assert not at.exception


def test_demo_compute_uncertainty_button_for_model_without_maps():
    """The on-demand uncertainty button (models without precomputed maps) computes a map and draws boxes."""
    at = _app()
    box = at.sidebar.selectbox[0]
    raw = [m for m in ("asp256_final", "asp256d5") if (PRE / m / "test").exists() and not (PRE / m / "test_uncertainty").exists()]
    if not raw:
        pytest.skip("every demo model has precomputed maps here")
    box.set_value(raw[0]).run()
    btns = [b for b in at.sidebar.button if "uncertainty map" in b.label]
    if not btns:
        pytest.skip("no generator weights for this model on this machine")
    btns[0].click().run()
    assert not at.exception
    assert any("region(s) boxed" in str(m.value) for m in at.markdown)
