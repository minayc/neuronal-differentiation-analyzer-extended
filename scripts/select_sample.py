"""
select_sample.py

Choose the fixed CoND visual sample for Phase 1 figures, *before* any result
is looked at: one time-course image per day; the dish and the image are drawn
at random with the seed from config/config_extended.yaml.

Usage (from the repository root):
    python scripts/select_sample.py
Writes: outputs/segmentation_comparison/sample_cond.csv
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent


def list_time_course(time_course_dir):
    """Return a DataFrame (path, dish, day) of all time-course TIFFs, sorted."""
    rows = []
    for p in sorted(Path(time_course_dir).glob("ratio_data_dish*/*day/*.tif")):
        dish = int(re.search(r"dish(\d+)", p.parent.parent.name).group(1))
        day = int(re.match(r"(\d+)day", p.parent.name).group(1))
        rows.append({"path": p.relative_to(ROOT).as_posix() if p.is_absolute() else p.as_posix(),
                     "dish": dish, "day": day})
    return pd.DataFrame(rows)


def select_sample(images, seed=42, per_day=1):
    """One (or `per_day`) image(s) per day: dish first, then image, both at random."""
    rng = np.random.default_rng(seed)
    picks = []
    for day in sorted(images["day"].unique()):
        day_imgs = images[images["day"] == day]
        for _ in range(per_day):
            dishes = sorted(day_imgs["dish"].unique())
            dish = dishes[rng.integers(len(dishes))]
            candidates = day_imgs[day_imgs["dish"] == dish].sort_values("path")
            picks.append(candidates.iloc[rng.integers(len(candidates))])
    return pd.DataFrame(picks).reset_index(drop=True)


def main():
    cfg = yaml.safe_load((ROOT / "config/config_extended.yaml").read_text())
    images = list_time_course(ROOT / cfg["paths"]["time_course_dir"])
    if images.empty:
        sys.exit("No time-course images found.")
    sample = select_sample(images, cfg["sample"]["random_seed"], cfg["sample"]["per_day"])
    out = ROOT / cfg["paths"]["comparison_dir"] / "sample_cond.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out, index=False)
    print(sample.to_string(index=False))
    print(f"\nSaved -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
