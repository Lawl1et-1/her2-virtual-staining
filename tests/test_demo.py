"""Demo helper functions (no Streamlit needed)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from demo_utils import draw_blocks, overlay, recheck_blocks, slider_html  # noqa: E402


def test_overlay_leaves_background_and_respects_alpha():
    base = np.full((64, 64, 3), 200, np.uint8)
    tissue = np.zeros((64, 64), bool); tissue[:, :32] = True
    out = overlay(base, np.ones((16, 16), np.float32), 0.5, 1.0, tissue)
    assert np.array_equal(out[:, 40:], base[:, 40:])
    assert not np.array_equal(out[:, :20], base[:, :20])
    assert np.array_equal(overlay(base, np.ones((16, 16)), 0.0, 1.0), base)


def test_recheck_blocks_only_on_tissue_above_threshold():
    he = np.full((128, 128, 3), 245, np.uint8)
    he[:64, :64] = (120, 60, 150)  # purple tissue in the top-left block only
    unc = np.ones((2, 2))
    assert recheck_blocks(unc, he, 0.5) == [(0, 0)]
    assert recheck_blocks(unc, he, 2.0) == []
    img = draw_blocks(np.zeros((128, 128, 3), np.uint8), [(0, 0)], 2)
    assert img[0, 10].any() and not img[100, 100].any()


def test_slider_html_embeds_both_images():
    a = np.zeros((32, 32, 3), np.uint8)
    h = slider_html(a, a + 255, "H&E", "generated")
    assert h.count("data:image/jpeg;base64,") == 2 and 'type="range"' in h


def test_find_ckpt_prefers_val_selected_and_results_copy(tmp_path):
    from demo_utils import find_ckpt_in, match_size
    run = tmp_path / "results" / "checkpoints" / "asp_light_seed42"  # layout of the Kaggle results zip
    run.mkdir(parents=True)
    (run / "G_final.pt").write_bytes(b"x")
    assert find_ckpt_in(tmp_path, "asp_light") == run / "G_final.pt"       # fallback when no selection
    (run / "G_best_val.pt").write_bytes(b"x")
    assert find_ckpt_in(tmp_path, "asp_light") == run / "G_best_val.pt"    # the model evaluated on test
    assert find_ckpt_in(tmp_path, "asp_light_final") == run / "G_final.pt"  # last-epoch comparison
    assert find_ckpt_in(tmp_path, "asp") is None
    # full-size real images are shown at the light model's size
    big, small = np.zeros((1024, 1024, 3), np.uint8), np.zeros((512, 512, 3), np.uint8)
    assert match_size(big, small).shape == (512, 512, 3) and match_size(None, small) is None
    assert match_size(small, small) is small


def test_demo_models_order_and_cases_per_level(tmp_path):
    import json
    import pandas as pd
    from demo_utils import cases_per_level, demo_models, display_name, model_card
    names = ["pyramidp2p_ov25", "pyramidp2p", "asp_light_val_t0", "asp_light_final", "asp_light", "pyramidp2p_ep30"]
    assert demo_models(names) == ["asp_light", "pyramidp2p", "pyramidp2p_ep30", "asp_light_final"]
    assert display_name("asp_light").startswith("ASP") and display_name("other") == "other"
    assert demo_models(["pyramidp2p", "asp256_final", "asp_light", "asp256"])[:2] == ["asp256", "asp_light"]
    df = pd.DataFrame({"name": list("abcdefg"), "her2": ["0", "0", "0", "3+", "3+", "3+", "3+"],
                       "dab_block_mae": [0.3, 0.1, 0.2, 0.4, 0.1, None, 0.2]})
    assert cases_per_level(df) == {"0": "c", "3+": "g"}          # median, NaN (no tissue) ignored
    assert cases_per_level(df, "best") == {"0": "b", "3+": "e"}
    assert cases_per_level(df, "worst") == {"0": "a", "3+": "d"}
    (tmp_path / "results" / "m").mkdir(parents=True)
    (tmp_path / "results" / "m" / "summary_test.json").write_text(json.dumps(
        {"n": 3, "model": {"dab_block_mae": 0.01}, "control_same_level_real_ihc": {"dab_block_mae": 0.02},
         "distribution": {"kid": 0.1234}}))
    card = model_card(tmp_path, "m")
    assert card["test images"] == 3 and card["KID (realism, lower is better)"] == 0.123
    assert model_card(tmp_path, "missing") == {}


def test_cases_prefer_tissue_and_well_corresponding():
    import pandas as pd
    from demo_utils import cases_per_level
    df = pd.DataFrame({"name": list("abcd"), "her2": ["2+"] * 4, "dab_block_mae": [0.1, 0.2, 0.3, 0.4],
                       "ncc_s32": [0.9, 0.1, 0.9, 0.9]})
    tissue = pd.Series({"a": 0.1, "b": 0.95, "c": 0.9, "d": 0.99})
    assert cases_per_level(df, "best", tissue, 0.8) == {"2+": "b"}                       # a is mostly background
    assert cases_per_level(df, "best", tissue, 0.8, ncc_threshold=0.5) == {"2+": "c"}   # b's sections don't match
    assert cases_per_level(df, "best", tissue, 0.999) == {"2+": "a"}                    # filter dropped if empty
