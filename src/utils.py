"""Small helpers used by every script: config, seeds, paths, compute logging."""
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    path = Path(path) if path else PROJECT_ROOT / "configs" / "default.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def artifact_dir(*parts):
    # big files (checkpoints, cached features) live here. This folder is not uploaded to github.
    return ensure_dir(PROJECT_ROOT.joinpath("artifacts", *parts))


def result_dir(stage):
    return ensure_dir(PROJECT_ROOT / "results" / stage)


def append_csv(path, row):
    path = Path(path)
    ensure_dir(path.parent)
    new_file = (not path.exists()) or path.stat().st_size == 0
    if new_file:
        fieldnames = list(row.keys())
    else:
        with open(path, newline="") as f:
            fieldnames = next(csv.reader(f))
        extra = [k for k in row if k not in fieldnames]
        if extra:
            raise ValueError(f"{path}: row has keys {extra} not in the existing header")
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            w.writeheader()
        w.writerow(row)


class ComputeLog:
    """Use as: with ComputeLog("E/01_train", "cifar10 seed0"): ...
    It writes the gpu name and the seconds used to results/compute_log.csv."""

    def __init__(self, name, note=""):
        self.name = name
        self.note = note

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:  # only log runs that finished
            append_csv(PROJECT_ROOT / "results" / "compute_log.csv", {
                "script": self.name,
                "note": self.note,
                "gpu": gpu_name(),
                "seconds": round(time.time() - self.t0, 1),
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
        return False
