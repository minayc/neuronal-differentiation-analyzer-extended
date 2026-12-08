"""
download_livecell.py

Download the LIVECell SH-SY5Y subset used for segmentation evaluation:
- COCO annotations for SH-SY5Y (train / val / test)
- the SH-SY5Y images, extracted from the full LIVECell image archive
  (~1.2 GB download; only SH-SY5Y files are kept).

Data: LIVECell (Edlund et al., 2021), CC BY-NC 4.0,
https://sartorius-research.github.io/LIVECell/ . Not redistributed here:
everything goes to data/external/livecell/, which git ignores.

Usage (from the repository root):
    python scripts/download_livecell.py                 # download everything
    python scripts/download_livecell.py --zip PATH      # reuse a local images.zip
"""

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://livecell-dataset.s3.eu-central-1.amazonaws.com/LIVECell_dataset_2021"
SPLITS = ("train", "val", "test")
ZIP_DIRS = {"livecell_test_images": "test", "livecell_train_val_images": "train_val"}


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"exists, skipped: {dest.relative_to(ROOT)}")
        return
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)


def extract_shsy5y(zip_path, out_dir):
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            parts = name.split("/")
            if len(parts) != 3 or not parts[2].startswith("SHSY5Y_") or parts[1] not in ZIP_DIRS:
                continue
            dest = out_dir / ZIP_DIRS[parts[1]] / parts[2]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(z.read(name))
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="local copy of LIVECell images.zip (skips the download)")
    ap.add_argument("--keep-zip", action="store_true", help="keep the downloaded archive")
    args = ap.parse_args()

    out = ROOT / "data/external/livecell"
    for split in SPLITS:
        download(f"{BASE}/annotations/LIVECell_single_cells/shsy5y/{split}.json",
                 out / "annotations" / f"shsy5y_{split}.json")

    zip_path = args.zip
    downloaded = False
    if zip_path is None:
        zip_path = out / "images.zip"
        downloaded = not zip_path.exists()
        download(f"{BASE}/images.zip", zip_path)
    n = extract_shsy5y(zip_path, out / "images")
    print(f"SH-SY5Y images extracted: {n} -> {(out / 'images').relative_to(ROOT)}")
    if downloaded and not args.keep_zip:
        zip_path.unlink()


if __name__ == "__main__":
    main()
