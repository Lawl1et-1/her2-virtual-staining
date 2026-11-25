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
