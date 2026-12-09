"""
compare_segmentation.py

Phase 1d: compare segmentation methods. The protocol is fixed in
config/config_extended.yaml (section `comparison`) and run in four stages:

    python scripts/compare_segmentation.py --stage scale   # LIVECell -> CoND scale factor
    python scripts/compare_segmentation.py --stage tune    # tune on LIVECell train+val subset
    python scripts/compare_segmentation.py --stage tune_ext  # optional grid extension (config)
    python scripts/compare_segmentation.py --stage test    # one run per method on LIVECell test
    python scripts/compare_segmentation.py --stage cond    # CoND figures on the fixed sample

Outputs go to outputs/segmentation_comparison/; every run is appended to
experiments/log.csv. LIVECell data must first be downloaded with
scripts/download_livecell.py.
"""

import argparse
import itertools
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.image_io import load_image                                   # noqa: E402
from src.preprocessing import PreprocessParams, preprocess, load_and_preprocess  # noqa: E402
from src import segmentation as seg                                   # noqa: E402
from src.seg_metrics import all_scores                               # noqa: E402
from src.livecell import load_annotations, instance_mask             # noqa: E402
from src.experiment_log import log_run                               # noqa: E402

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

LIVECELL = ROOT / "data/external/livecell"
METRICS = ["dice_fg", "iou_fg", "f1_inst", "precision_inst", "recall_inst", "count_err"]


# ------------------------------------------------------------------ helpers

def load_cfg():
    return yaml.safe_load((ROOT / "config/config_extended.yaml").read_text())


def out_dir(cfg):
    d = ROOT / cfg["paths"]["comparison_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def log_path(cfg):
    return ROOT / cfg["paths"]["experiment_log"]


def livecell_split(split):
    """{file_name: annotation entry} and image folder for 'train_val' or 'test'."""
    if split == "test":
        return load_annotations(LIVECELL / "annotations/shsy5y_test.json"), LIVECELL / "images/test"
    ann = load_annotations(LIVECELL / "annotations/shsy5y_train.json")
    ann.update(load_annotations(LIVECELL / "annotations/shsy5y_val.json"))
    return ann, LIVECELL / "images/train_val"


def seeded_subset(names, n, seed):
    names = sorted(names)
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(names), size=min(n, len(names)), replace=False))
    return [names[i] for i in idx]


def base_params(cfg):
    return PreprocessParams.from_config(cfg)


def livecell_at_scale(path, entry, scale, cfg):
    """Preprocessed LIVECell image and ground truth, both resized by `scale`."""
    import cv2
    h, w = entry["height"], entry["width"]
    th, tw = int(round(h * scale)), int(round(w * scale))
    p = base_params(cfg)
    params = PreprocessParams(th, tw, p.clahe_clip_limit, p.clahe_tile, p.blur_kernel)
    img = preprocess(load_image(path), params)
    gt = instance_mask(entry).astype(np.float32)
    gt = cv2.resize(gt, (tw, th), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    return img, gt


def summarise(rows):
    df = pd.DataFrame(rows)
    return {m: (float(df[m].mean()), float(df[m].std(ddof=1)) if len(df) > 1 else 0.0) for m in METRICS}


def objective(summary):
    """Fixed tuning objective: mean of pixel Dice and instance F1."""
    return 0.5 * (summary["dice_fg"][0] + summary["f1_inst"][0])


def read_json(path):
    return json.loads(Path(path).read_text())


# ------------------------------------------------------------------ stage: scale

def stage_scale(cfg):
    from cellpose import models
    c = cfg["comparison"]
    size_model = models.Cellpose(gpu=False, model_type="cyto")

    ann, img_dir = livecell_split("train_val")
    lc_names = seeded_subset(ann.keys(), c["scale_n_livecell"], c["seed"])
    lc_diams = []
    for name in lc_names:
        e = ann[name]
        img = load_and_preprocess(img_dir / name, params=PreprocessParams(e["height"], e["width"]))
        _, _, _, d = size_model.eval(img, diameter=None, channels=[0, 0])
        lc_diams.append(float(d))

    sys.path.insert(0, str(ROOT / "scripts"))
    from select_sample import list_time_course
    tc = list_time_course(ROOT / cfg["paths"]["time_course_dir"])
    cond_paths = seeded_subset(tc["path"].tolist(), c["scale_n_cond"], c["seed"])
    cond_diams = []
    for p in cond_paths:
        _, _, _, d = size_model.eval(load_and_preprocess(ROOT / p, params=base_params(cfg)),
                                     diameter=None, channels=[0, 0])
        cond_diams.append(float(d))

    result = {
        "livecell_median_diameter_px": float(np.median(lc_diams)),
        "cond_median_diameter_px": float(np.median(cond_diams)),
        "scale_factor": float(np.median(cond_diams) / np.median(lc_diams)),
        "n_livecell": len(lc_diams), "n_cond": len(cond_diams),
        "livecell_images": lc_names, "cond_images": cond_paths,
    }
    (out_dir(cfg) / "scale.json").write_text(json.dumps(result, indent=2))
    log_run(log_path(cfg), phase="1d", step="scale", method="cellpose_size_model_cyto",
            dataset="LIVECell SH-SY5Y train+val / CoND time-course", split="seeded subsets",
            n_images=len(lc_diams) + len(cond_diams), params={"seed": c["seed"]},
            metrics={"livecell_diameter_px": (float(np.median(lc_diams)), float(np.std(lc_diams, ddof=1))),
                     "cond_diameter_px": (float(np.median(cond_diams)), float(np.std(cond_diams, ddof=1))),
                     "scale_factor": (result["scale_factor"], 0.0)},
            notes="mean column = median diameter; scale = CoND / LIVECell")
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("images")}, indent=2))


# ------------------------------------------------------------------ evaluation

def evaluate(method, params, images, notes_prefix=""):
    rows = []
    for name, (img, gt) in images.items():
        r = seg.segment(img, method, params)
        rows.append({"image": name, **all_scores(r.cell_labels, gt)})
    return rows


def classical_grid(cfg, g=None):
    g = g or cfg["comparison"]["classical_grid"]
    keys = list(g)
    defaults = seg.params_from_config("classical_v2", cfg)
    for values in itertools.product(*(g[k] for k in keys)):
        d = seg.params_as_dict(defaults)
        d.update(dict(zip(keys, values)))
        yield seg.ClassicalParams(**d)


# ------------------------------------------------------------------ stage: tune

def stage_tune(cfg):
    c = cfg["comparison"]
    od = out_dir(cfg)
    scale = read_json(od / "scale.json")["scale_factor"]
    ann, img_dir = livecell_split("train_val")
    names = seeded_subset(ann.keys(), c["tune_n_images"], c["seed"])
    images = {n: livecell_at_scale(img_dir / n, ann[n], scale, cfg) for n in names}
    lp = log_path(cfg)
    common = dict(phase="1d", step="tune", dataset="LIVECell SH-SY5Y", split="train+val subset",
                  n_images=len(images))
    grid_rows, tuned = [], {"scale_factor": scale, "tune_images": names}

    # legacy: nothing to tune, evaluated for reference
    s = summarise(evaluate("watershed_legacy", None, images))
    log_run(lp, method="watershed_legacy", params={"scale": scale}, metrics=s, **common)
    grid_rows.append({"method": "watershed_legacy", "params": "{}", "objective": objective(s),
                      **{m: s[m][0] for m in METRICS}})

    # classical_v2: grid search
    best = None
    t0 = time.time()
    for p in classical_grid(cfg):
        s = summarise(evaluate("classical_v2", p, images))
        obj = objective(s)
        pd_ = seg.params_as_dict(p)
        log_run(lp, method="classical_v2", params={**pd_, "scale": scale},
                metrics={"objective": (obj, 0.0)}, **common)
        grid_rows.append({"method": "classical_v2", "params": json.dumps(pd_), "objective": obj,
                          **{m: s[m][0] for m in METRICS}})
        if best is None or obj > best[0]:
            best = (obj, pd_)
    tuned["classical_v2"] = best[1]
    print(f"classical_v2: best objective {best[0]:.3f} ({time.time() - t0:.0f}s)")

    # cellpose (cyto): diameter only; reference diameter = CoND median diameter
    d0 = read_json(od / "scale.json")["cond_median_diameter_px"]
    best = None
    cp_defaults = seg.params_as_dict(seg.params_from_config("cellpose", cfg))
    for f in c["cellpose_diameter_factors"]:
        p = seg.CellposeParams(**{**cp_defaults, "model_type": "cyto", "diameter": round(d0 * f, 1)})
        s = summarise(evaluate("cellpose", p, images))
        obj = objective(s)
        pd_ = seg.params_as_dict(p)
        log_run(lp, method="cellpose", params={**pd_, "scale": scale},
                metrics={"objective": (obj, 0.0)}, **common)
        grid_rows.append({"method": "cellpose", "params": json.dumps(pd_), "objective": obj,
                          **{m: s[m][0] for m in METRICS}})
        if best is None or obj > best[0]:
            best = (obj, pd_)
    tuned["cellpose"] = best[1]
    print(f"cellpose: best objective {best[0]:.3f}, diameter {best[1]['diameter']}")

    pd.DataFrame(grid_rows).to_csv(od / "tuning_results.csv", index=False)
    (od / "tuned_params.json").write_text(json.dumps(tuned, indent=2))


# ------------------------------------------------------------------ stage: tune_ext

def stage_tune_ext(cfg):
    """Second tuning round on the same train+val subset, with the grid from
    `comparison.extension`. Keeps the best parameters over both rounds."""
    c = cfg["comparison"]
    ext = c["extension"]
    od = out_dir(cfg)
    tuned = read_json(od / "tuned_params.json")
    scale = tuned["scale_factor"]
    ann, img_dir = livecell_split("train_val")
    names = tuned["tune_images"]
    images = {n: livecell_at_scale(img_dir / n, ann[n], scale, cfg) for n in names}
    lp = log_path(cfg)
    common = dict(phase="1d", step="tune_ext", dataset="LIVECell SH-SY5Y", split="train+val subset",
                  n_images=len(images))
    grid = pd.read_csv(od / "tuning_results.csv")
    new_rows = []

    for p in classical_grid(cfg, ext["classical_grid"]):
        pd_ = seg.params_as_dict(p)
        if (grid["params"] == json.dumps(pd_)).any():
            continue                                    # already evaluated in round 1
        s = summarise(evaluate("classical_v2", p, images))
        obj = objective(s)
        log_run(lp, method="classical_v2", params={**pd_, "scale": scale},
                metrics={"objective": (obj, 0.0)}, **common)
        new_rows.append({"method": "classical_v2", "params": json.dumps(pd_), "objective": obj,
                         **{m: s[m][0] for m in METRICS}})

    d0 = read_json(od / "scale.json")["cond_median_diameter_px"]
    cp_defaults = seg.params_as_dict(seg.params_from_config("cellpose", cfg))
    for f in ext["cellpose_diameter_factors"]:
        p = seg.CellposeParams(**{**cp_defaults, "model_type": "cyto", "diameter": round(d0 * f, 1)})
        s = summarise(evaluate("cellpose", p, images))
        obj = objective(s)
        pd_ = seg.params_as_dict(p)
        log_run(lp, method="cellpose", params={**pd_, "scale": scale},
                metrics={"objective": (obj, 0.0)}, **common)
        new_rows.append({"method": "cellpose", "params": json.dumps(pd_), "objective": obj,
                         **{m: s[m][0] for m in METRICS}})

    grid = pd.concat([grid.assign(round=grid.get("round", 1)),
                      pd.DataFrame(new_rows).assign(round=2)], ignore_index=True)
    grid.to_csv(od / "tuning_results.csv", index=False)
    for method in ("classical_v2", "cellpose"):
        best = grid[grid["method"] == method].sort_values("objective", ascending=False).iloc[0]
        tuned[method] = json.loads(best["params"])
        print(f"{method}: best objective {best['objective']:.3f} (round {int(best['round'])}) {best['params']}")
    (od / "tuned_params.json").write_text(json.dumps(tuned, indent=2))


# ------------------------------------------------------------------ stage: test

def stage_test(cfg, methods=None):
    od = out_dir(cfg)
    tuned = read_json(od / "tuned_params.json")
    scale = tuned["scale_factor"]
    ann, img_dir = livecell_split("test")
    names = sorted(ann)
    runs = [("watershed_legacy", "watershed_legacy", None),
            ("classical_v2", "classical_v2", seg.ClassicalParams(**tuned["classical_v2"]))]
    for mt in cfg["comparison"]["test_cellpose_models"]:
        runs.append((f"cellpose_{mt}", "cellpose", seg.CellposeParams(**{**tuned["cellpose"], "model_type": mt})))
    if methods:
        runs = [r for r in runs if r[0] in methods]

    per_image_path = od / "livecell_test_per_image.csv"
    done = pd.read_csv(per_image_path) if per_image_path.exists() else pd.DataFrame()
    for label, method, params in runs:
        t0 = time.time()
        # per-image checkpoint, so a long run can resume after an interruption
        partial = od / f"_partial_{label}.csv"
        rows = pd.read_csv(partial).to_dict("records") if partial.exists() else []
        seen = {r["image"] for r in rows}
        for k, n in enumerate(names):
            if n in seen:
                continue
            img, gt = livecell_at_scale(img_dir / n, ann[n], scale, cfg)
            r = seg.segment(img, method, params)
            rows.append({"run": label, "image": n, **all_scores(r.cell_labels, gt)})
            if k % 10 == 0:
                pd.DataFrame(rows).to_csv(partial, index=False)
        rows = sorted(rows, key=lambda r: r["image"])
        s = summarise(rows)
        note = "cyto3 was probably trained on LIVECell: not a fair test" if label == "cellpose_cyto3" else ""
        log_run(log_path(cfg), phase="1d", step="test", method=label, dataset="LIVECell SH-SY5Y",
                split="test", n_images=len(rows), params={**seg.params_as_dict(params), "scale": scale},
                metrics=s, notes=note)
        if not done.empty:
            done = done[done["run"] != label]
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(per_image_path, index=False)
        partial.unlink(missing_ok=True)
        print(f"{label}: " + ", ".join(f"{m} {s[m][0]:.3f}±{s[m][1]:.3f}" for m in METRICS)
              + f" ({time.time() - t0:.0f}s)")

    summary = done.groupby("run")[METRICS].agg(["mean", "std"])
    summary.to_csv(od / "livecell_test_summary.csv")


# ------------------------------------------------------------------ stage: cond

def stage_cond(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.color import label2rgb

    od = out_dir(cfg)
    tuned = read_json(od / "tuned_params.json")
    sample = pd.read_csv(od / "sample_cond.csv")
    runs = [("original watershed", "watershed_legacy", None),
            ("classical_v2 (tuned)", "classical_v2", seg.ClassicalParams(**tuned["classical_v2"])),
            ("Cellpose cyto (tuned)", "cellpose", seg.CellposeParams(**tuned["cellpose"]))]
    n = len(sample)
    fig, axes = plt.subplots(n, len(runs) + 1, figsize=(2.3 * (len(runs) + 1), 2.3 * n))
    for i, row in sample.iterrows():
        img = load_and_preprocess(ROOT / row["path"], params=base_params(cfg))
        axes[i, 0].imshow(img, cmap="gray")
        axes[i, 0].set_ylabel(f"day {row['day']}, dish {row['dish']}", fontsize=8)
        for j, (title, method, params) in enumerate(runs, start=1):
            r = seg.segment(img, method, params)
            over = label2rgb(r.soma_labels, image=img / 255.0, bg_label=0, alpha=0.35)
            over[r.neurite & (r.soma_labels == 0)] = [1.0, 0.15, 0.15]
            axes[i, j].imshow(over)
            if i == 0:
                axes[i, j].set_title(f"{title}\nsoma = colour, neurite = red", fontsize=8)
        if i == 0:
            axes[i, 0].set_title("preprocessed (16-bit)", fontsize=8)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    plt.tight_layout()
    path = od / "cond_segmentation_comparison.png"
    fig.savefig(path, dpi=110)
    print(f"Saved -> {path.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["scale", "tune", "tune_ext", "test", "cond"])
    ap.add_argument("--methods", nargs="*", help="test stage only: subset of runs to (re)run")
    args = ap.parse_args()
    cfg = load_cfg()
    {"scale": stage_scale, "tune": stage_tune, "tune_ext": stage_tune_ext, "cond": stage_cond}.get(
        args.stage, lambda c: stage_test(c, args.methods))(cfg)


if __name__ == "__main__":
    main()
