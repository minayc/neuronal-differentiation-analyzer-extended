"""
experiment_log.py

Append one row per run to experiments/log.csv (brief: log every experiment,
including failed ones; numbers in README/app must come from this log).
"""

import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = ["timestamp_utc", "git_commit", "phase", "step", "method", "dataset", "split",
           "n_images", "params", "metric", "mean", "sd", "notes"]


def _git_commit(root):
    """Short HEAD hash, with '-dirty' if tracked files have uncommitted changes."""
    try:
        head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain",
                                         "--untracked-files=no"], text=True,
                                        stderr=subprocess.DEVNULL).strip()
        return head + ("-dirty" if dirty else "")
    except Exception:
        return ""


def log_run(log_path, *, phase, step, method, dataset, split, n_images, params, metrics, notes=""):
    """Append rows (one per metric). `metrics` maps name -> (mean, sd)."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new = not log_path.exists()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = _git_commit(log_path.parent.parent)
    with open(log_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        for name, (mean, sd) in metrics.items():
            w.writerow({"timestamp_utc": stamp, "git_commit": commit, "phase": phase, "step": step,
                        "method": method, "dataset": dataset, "split": split, "n_images": n_images,
                        "params": json.dumps(params, sort_keys=True), "metric": name,
                        "mean": f"{mean:.6g}", "sd": f"{sd:.6g}", "notes": notes})
