"""BCI dataset indexing and splits.

Expected layout after unzipping (official BCI release):
    BCI_dataset/HE/train/00000_train_1+.png
    BCI_dataset/IHC/train/00000_train_1+.png
    BCI_dataset/HE/test/...   BCI_dataset/IHC/test/...
H&E and IHC files of a pair share the same filename. The HER2 level is the
last underscore-separated token of the stem (0, 1+, 2+, 3+).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

HER2_LEVELS = ["0", "1+", "2+", "3+"]
LEVEL_TO_INT = {lvl: i for i, lvl in enumerate(HER2_LEVELS)}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
_NAME_RE = re.compile(r"^(?P<id>\d+)_(?P<split>train|test)_(?P<her2>0|1\+|2\+|3\+)$")


def parse_name(stem: str) -> dict:
    m = _NAME_RE.match(stem)
    if m is None:
        raise ValueError(f"Unexpected BCI filename: {stem}")
    return {"pid": int(m["id"]), "split_in_name": m["split"], "her2": m["her2"]}


def build_index(root: str | Path) -> pd.DataFrame:
    """Scan the dataset and return one row per H&E/IHC pair.

    Raises if an H&E image has no IHC partner (or vice versa), so a broken
    download is caught before training.
    """
    root = Path(root)
    rows = []
    for split in ("train", "test"):
        he_dir, ihc_dir = root / "HE" / split, root / "IHC" / split
        if not he_dir.is_dir() or not ihc_dir.is_dir():
            raise FileNotFoundError(f"Missing {he_dir} or {ihc_dir}")
        he = {p.name: p for p in he_dir.iterdir() if p.suffix.lower() in IMG_EXT}
        ihc = {p.name: p for p in ihc_dir.iterdir() if p.suffix.lower() in IMG_EXT}
        unpaired = set(he) ^ set(ihc)
        if unpaired:
            raise ValueError(f"{len(unpaired)} unpaired files in {split}, e.g. {sorted(unpaired)[:3]}")
        for name in sorted(he):
            info = parse_name(Path(name).stem)
            if info["split_in_name"] != split:
                raise ValueError(f"{name} found in {split} folder")
            rows.append(
                {
                    "name": name,
                    "pid": info["pid"],
                    "official_split": split,
                    "her2": info["her2"],
                    "label": LEVEL_TO_INT[info["her2"]],
                    "he_path": he[name].relative_to(root).as_posix(),
                    "ihc_path": ihc[name].relative_to(root).as_posix(),
                }
            )
    return pd.DataFrame(rows)


def add_val_split(df: pd.DataFrame, val_fraction: float, block_size: int, seed: int) -> pd.DataFrame:
    """Assign split in {train, val, test}. Test = official test, unchanged.

    Validation is drawn per HER2 level (stratified) in blocks of consecutive
    IDs. block_size=1 gives a plain stratified random split, which is what BCI
    needs: its IDs are shuffled, so consecutive IDs do not share a slide.
    """
    df = df.copy()
    df["split"] = df["official_split"]
    rng = np.random.default_rng(seed)
    train = df[df["official_split"] == "train"].sort_values("pid")
    val_idx: list[int] = []
    for _, grp in train.groupby("label"):
        blocks = [grp.index[i : i + block_size] for i in range(0, len(grp), block_size)]
        order = rng.permutation(len(blocks))
        target = int(round(val_fraction * len(grp)))
        taken = 0
        for b in order:
            if taken >= target:
                break
            val_idx.extend(blocks[b])
            taken += len(blocks[b])
    df.loc[val_idx, "split"] = "val"
    return df


def check_no_leakage(df: pd.DataFrame) -> None:
    """Every pair belongs to exactly one split and test is the official test."""
    assert df["name"].is_unique, "duplicate pair names"
    assert (df.loc[df["split"] == "test", "official_split"] == "test").all()
    assert (df.loc[df["official_split"] == "test", "split"] == "test").all()
    assert not (set(df.loc[df["split"] == "val", "he_path"]) & set(df.loc[df["split"] == "train", "he_path"]))
