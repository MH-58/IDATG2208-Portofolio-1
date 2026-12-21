"""Loading CIFAR and CIFAR-C, plus the train/val split."""
from pathlib import Path

import numpy as np
from torchvision import datasets

DATASETS = {
    "cifar10": dict(num_classes=10, cls=datasets.CIFAR10, c_folder="CIFAR-10-C",
                    mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)),
    "cifar100": dict(num_classes=100, cls=datasets.CIFAR100, c_folder="CIFAR-100-C",
                     mean=(0.5071, 0.4865, 0.4409), std=(0.2673, 0.2564, 0.2762)),
}

# the 15 standard corruptions, grouped like in the paper
CORRUPTIONS = {
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "weather": ["snow", "frost", "fog", "brightness"],
    "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}
ALL_CORRUPTIONS = [c for cs in CORRUPTIONS.values() for c in cs]
CATEGORY_OF = {c: cat for cat, cs in CORRUPTIONS.items() for c in cs}

# 4 extra corruptions that come with CIFAR-C. We use them ONLY for validation (never for testing).
EXTRA_CORRUPTIONS = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]


def load_clean(dataset, root):
    info = DATASETS[dataset]
    tr = info["cls"](root=root, train=True, download=True)
    te = info["cls"](root=root, train=False, download=True)
    return {
        "x_train": np.asarray(tr.data),                       # (50000, 32, 32, 3) uint8
        "y_train": np.asarray(tr.targets, dtype=np.int64),
        "x_test": np.asarray(te.data),                        # (10000, 32, 32, 3) uint8
        "y_test": np.asarray(te.targets, dtype=np.int64),
        "classes": list(tr.classes),
    }


def load_corrupted(dataset, corruption, severity, root):
    """Each CIFAR-C file holds 5 severities stacked: rows 0-9999 are severity 1, and so on."""
    folder = Path(root) / DATASETS[dataset]["c_folder"]
    f = folder / f"{corruption}.npy"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found. Run: bash setup_data.sh")
    lo, hi = (severity - 1) * 10000, severity * 10000
    x = np.array(np.load(f, mmap_mode="r")[lo:hi])
    y = np.load(folder / "labels.npy")[lo:hi].astype(np.int64)
    return x, y


def get_split_indices(n, seed, val_size):
    """Returns (train_idx, val_idx). Same seed gives the same split every time."""
    perm = np.random.RandomState(seed).permutation(n)
    return np.sort(perm[val_size:]), np.sort(perm[:val_size])
