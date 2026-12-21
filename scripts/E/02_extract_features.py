"""Cache features and logits.
Usage: python scripts/E/02_extract_features.py --dataset cifar10 --model resnet18 --seed 0
       add --severities 1 2 3 4 later for the severity sweep."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data import ALL_CORRUPTIONS, DATASETS, EXTRA_CORRUPTIONS, load_clean, load_corrupted
from src.features import build_extractor, feature_dir, run_in_batches, save_npz, tag_for
from src.utils import ComputeLog, get_device, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=list(DATASETS))
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "clip"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--severities", type=int, nargs="+", default=[5])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.severities = sorted(set(args.severities) | {5})

    cfg = load_config()
    device = get_device()
    root = cfg["data_root"]
    data = load_clean(args.dataset, root)
    fn = build_extractor(args.dataset, args.model, args.seed, cfg, device, data["classes"])
    out = feature_dir(args.dataset, tag_for(args.model, args.seed))
    bs = cfg["extract"]["batch_size"]

    jobs = [("trainall", lambda: (data["x_train"], data["y_train"])),
            ("test", lambda: (data["x_test"], data["y_test"]))]
    for c in ALL_CORRUPTIONS:
        for s in args.severities:
            jobs.append((f"c_{c}_s{s}", lambda c=c, s=s: load_corrupted(args.dataset, c, s, root)))
    for c in EXTRA_CORRUPTIONS:  # validation corruptions, always severity 5
        jobs.append((f"c_{c}_s5", lambda c=c: load_corrupted(args.dataset, c, 5, root)))

    with ComputeLog("E/02_extract_features", f"{args.dataset} {args.model} seed{args.seed} sev{args.severities}"):
        for name, loader in jobs:
            path = out / f"{name}.npz"
            if path.exists() and not args.force:
                print(f"skip {name}")
                continue
            x, y = loader()
            t0 = time.time()
            feats, logits = run_in_batches(fn, x, bs, device)
            save_npz(path, feats, logits, y)
            print(f"{name}: {len(y)} images, acc {(logits.argmax(1) == y).mean():.4f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
