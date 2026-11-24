"""Download and unzip the BCI dataset.

License: BCI is free for NON-COMMERCIAL use only, and you must cite
Liu et al., "BCI: Breast Cancer Immunohistochemical Image Generation through
Pyramid Pix2pix", CVPRW 2022. Agree to the terms on
https://bupt-ai-cz.github.io/BCI/ before downloading.

Source: the Google Drive link in github.com/bupt-ai-cz/BCI (download_dataset.md).
Google Drive limits downloads of popular files ("quota exceeded"). If that
happens, either retry later, or download BCI_dataset.zip in a browser while
signed in to Google and pass it with --zip.

Usage:
    python data/download_bci.py --out data/raw
    python data/download_bci.py --out data/raw --zip path/to/BCI_dataset.zip
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

DRIVE_FILE_ID = "1jPPh-rxUaj_bCB58F9mfg9hjY7JjVt3O"  # BCI_dataset.zip, about 2.7 GB


def is_zip(path: Path) -> bool:
    return path.exists() and zipfile.is_zipfile(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--zip", default=None, help="already downloaded BCI_dataset.zip")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    zpath = Path(args.zip) if args.zip else out / "BCI_dataset.zip"
    if not is_zip(zpath):
        import gdown

        gdown.download(id=DRIVE_FILE_ID, output=str(zpath), quiet=False, resume=True)
    if not is_zip(zpath):
        raise SystemExit(
            "Download failed (Google Drive quota is the usual cause; the file is then an HTML error page).\n"
            "Retry later, or download BCI_dataset.zip in a browser and rerun with --zip."
        )
    with zipfile.ZipFile(zpath) as z:
        # Refuse paths that would escape the output folder.
        for name in z.namelist():
            target = (out / name).resolve()
            if not str(target).startswith(str(out.resolve())):
                raise SystemExit(f"Unsafe path in archive: {name}")
        z.extractall(out)
    print(f"Extracted to {out.resolve()}")


if __name__ == "__main__":
    main()
