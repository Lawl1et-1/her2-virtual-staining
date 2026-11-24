"""Make a lighter copy of BCI for upload (Kaggle/Colab): same HE/ and IHC/
train/test structure and file stems, resized and saved as high-quality JPEG.

    python data/make_light_copy.py --size 512 --quality 95          # -> data/raw/BCI_light512
    python data/make_light_copy.py --size 0 --quality 95 --dst data/raw/BCI_jpg1024   # JPEG only, full size

Notes
- Files keep their stem and get a .jpg extension (00001_train_3+.jpg). The
  index stays unchanged (.png paths): her2vs.data.dataset.load_rgb falls back
  to the .jpg file with the same stem, so the same index works for both copies.
- Resizing uses Lanczos (antialiased); JPEG uses 4:4:4 chroma (no colour
  subsampling), which matters for stain colours (DAB brown vs haematoxylin).
- 512 px images are a 2x lower magnification (~0.93 um/px instead of ~0.46).
  The metrics, uncertainty pooling and alignment measures scale their block
  sizes with the image size, so numbers stay in the same physical units, but
  a model trained on the 512 copy must also be evaluated on the 512 copy.
- Resumable: existing output files are skipped. Optional --zip.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def convert(job: tuple[str, str, int, int]) -> int:
    src, dst, size, quality = job
    dst = Path(dst)
    if dst.exists() and dst.stat().st_size > 0:
        return dst.stat().st_size
    with Image.open(src) as im:
        im = im.convert("RGB")
        if size and im.size != (size, size):
            im = im.resize((size, size), Image.LANCZOS)
        tmp = dst.with_suffix(".tmp.jpg")
        im.save(tmp, format="JPEG", quality=quality, subsampling=0, optimize=True)
    tmp.replace(dst)
    return dst.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data" / "raw" / "BCI_dataset"))
    ap.add_argument("--dst", default=None, help="default data/raw/BCI_light<size>")
    ap.add_argument("--size", type=int, default=512, help="output side in px, 0 = keep 1024")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--zip", action="store_true", help="also write <dst>.zip")
    args = ap.parse_args()
    src = Path(args.src)
    dst = Path(args.dst) if args.dst else ROOT / "data" / "raw" / f"BCI_light{args.size or 1024}"
    if dst.resolve() == src.resolve():
        raise SystemExit("dst must differ from src")
    jobs = []
    for f in sorted(src.glob("*/*/*.png")):  # HE|IHC / train|test / name.png
        rel = f.relative_to(src)
        out = dst / rel.with_suffix(".jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        jobs.append((str(f), str(out), args.size, args.quality))
    if not jobs:
        raise SystemExit(f"No PNG files under {src}/<HE|IHC>/<train|test>/")
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        sizes = list(ex.map(convert, jobs, chunksize=32))
    src_bytes = sum(Path(j[0]).stat().st_size for j in jobs)
    manifest = {"source": str(src), "n_files": len(jobs), "size": args.size or "unchanged", "jpeg_quality": args.quality,
                "chroma_subsampling": "4:4:4", "resample": "lanczos", "source_bytes": src_bytes,
                "output_bytes": sum(sizes), "ratio": round(sum(sizes) / src_bytes, 3),
                "minutes": round((time.time() - t0) / 60, 1)}
    if (src / "README.txt").exists():
        shutil.copy(src / "README.txt", dst / "README_BCI.txt")  # keep the dataset's terms of use with the copy
    (dst / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    if args.zip:
        z = shutil.make_archive(str(dst), "zip", root_dir=dst.parent, base_dir=dst.name)
        print("zip:", z, round(Path(z).stat().st_size / 2**20, 1), "MiB")


if __name__ == "__main__":
    main()
