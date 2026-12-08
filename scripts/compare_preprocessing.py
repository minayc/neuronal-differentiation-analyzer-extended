"""
compare_preprocessing.py

Phase 1a check: how much information does each loading mode keep?

1. Grey levels left after loading, for every CoND image, in both modes
   -> outputs/segmentation_comparison/grey_levels_by_mode.csv (+ summary).
2. Side-by-side figure of the fixed sample (sample_cond.csv), legacy_8bit vs
   full_16bit, both passed through the same preprocessing
   -> outputs/segmentation_comparison/preprocessing_legacy_vs_16bit.png
3. The same figure for the classification set (3 differentiated + 3
   undifferentiated images drawn with the same seed), where the loss is largest
   -> outputs/segmentation_comparison/preprocessing_legacy_vs_16bit_classification.png

Usage (from the repository root):
    python scripts/compare_preprocessing.py
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.image_io import count_grey_levels            # noqa: E402
from src.preprocessing import PreprocessParams, load_and_preprocess   # noqa: E402

warnings.filterwarnings("ignore")


def group_of(path):
    p = Path(path).as_posix()
    if "/time_course/" in p:
        return "time_course"
    return "differentiated" if "/differentiated/" in p else "undifferentiated"


def main():
    cfg = yaml.safe_load((ROOT / "config/config_extended.yaml").read_text())
    out_dir = ROOT / cfg["paths"]["comparison_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    params = PreprocessParams.from_config(cfg)

    # 1. grey levels, all CoND images
    rows = []
    for p in sorted((ROOT / "data/CoND").rglob("*.tif")):
        rows.append({
            "path": p.relative_to(ROOT).as_posix(),
            "group": group_of(p),
            "levels_legacy_8bit": count_grey_levels(p, "legacy_8bit"),
            "levels_full_16bit": count_grey_levels(p, "full_16bit"),
        })
    levels = pd.DataFrame(rows)
    levels.to_csv(out_dir / "grey_levels_by_mode.csv", index=False)
    summary = (levels.groupby("group")[["levels_legacy_8bit", "levels_full_16bit"]]
               .median().astype(int).rename(columns=lambda c: "median_" + c))
    summary["n_images"] = levels.groupby("group").size()
    summary.to_csv(out_dir / "grey_levels_summary.csv")
    print(summary.to_string())

    # 2. figure for the fixed time-course sample
    sample = pd.read_csv(out_dir / "sample_cond.csv")
    titles = [f"day {r.day}\ndish {r.dish}" for r in sample.itertuples()]
    side_by_side(sample["path"].tolist(), titles, params,
                 "Same preprocessing, two ways of reading the TIFF (time-course sample, seed 42)",
                 out_dir / "preprocessing_legacy_vs_16bit.png")

    # 3. classification set, drawn with the same seed
    rng = np.random.default_rng(cfg["sample"]["random_seed"])
    paths, titles = [], []
    for grp in ["differentiated", "undifferentiated"]:
        pool = levels[levels["group"] == grp]["path"].sort_values().tolist()
        for k in sorted(rng.choice(len(pool), size=3, replace=False)):
            paths.append(pool[k]); titles.append(f"{grp}\n{Path(pool[k]).stem}")
    side_by_side(paths, titles, params,
                 "Classification set: same preprocessing, two ways of reading the TIFF (seed 42)",
                 out_dir / "preprocessing_legacy_vs_16bit_classification.png")


def side_by_side(paths, titles, params, suptitle, out_path):
    n = len(paths)
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.8))
    for j, path in enumerate(paths):
        for i, mode in enumerate(["legacy_8bit", "full_16bit"]):
            img = load_and_preprocess(ROOT / path, bit_depth=mode, params=params)
            ax = axes[i, j]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[j], fontsize=8)
            if j == 0:
                ax.set_ylabel("original\n(legacy 8-bit)" if i == 0 else "fixed\n(full 16-bit)", fontsize=8)
    fig.suptitle(suptitle, fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
