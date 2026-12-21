"""Corrupt the training images (on the gpu), run the model, cache the features.
Usage: python scripts/A/01_extract_augmented.py --dataset cifar10 --model resnet18 --seed 0"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from src.data import DATASETS, load_clean
from src.features import build_extractor, feature_dir, save_npz, tag_for
from src.utils import ComputeLog, get_device, load_config


def u(n, g, dev):
    return torch.rand(n, 1, 1, 1, generator=g, device=dev)


def speckle(x, g):
    s = 0.15 + 0.35 * u(len(x), g, x.device)
    return x + x * torch.randn(x.shape, generator=g, device=x.device) * s


def gblur(x, g):
    sigma = 0.8 + 1.4 * torch.rand(1, generator=g, device=x.device).item()
    r = torch.arange(-3, 4, device=x.device).float()
    k1 = torch.exp(-(r ** 2) / (2 * sigma ** 2))
    k1 = k1 / k1.sum()
    k = (k1[:, None] * k1[None, :]).expand(3, 1, 7, 7).contiguous()
    return F.conv2d(F.pad(x, (3, 3, 3, 3), mode="reflect"), k, groups=3)


def saturate(x, g):
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    a, b = u(len(x), g, x.device), u(len(x), g, x.device)
    f = torch.where(b < 0.5, 0.4 * a, 2.0 + 2.0 * a)      # either washed out or very saturated
    return gray + (x - gray) * f


def cutout(x, g, size=12):
    n, _, h, w = x.shape
    cy = torch.randint(0, h, (n, 1, 1), generator=g, device=x.device)
    cx = torch.randint(0, w, (n, 1, 1), generator=g, device=x.device)
    ys = torch.arange(h, device=x.device)[None, :, None]
    xs = torch.arange(w, device=x.device)[None, None, :]
    mask = ((ys - cy).abs() <= size // 2) & ((xs - cx).abs() <= size // 2)
    return torch.where(mask[:, None], torch.full_like(x, 0.5), x)


def gamma(x, g):
    lg = math.log(0.4) + (math.log(2.5) - math.log(0.4)) * u(len(x), g, x.device)
    return x.clamp(1e-4, 1) ** torch.exp(lg)


CORRS = [speckle, gblur, saturate, cutout, gamma]


def corrupt(x, kind, g):
    out = x.clone()
    for k, fn in enumerate(CORRS):
        m = kind == k
        if m.any():
            out[m] = fn(x[m], g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=list(DATASETS))
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "clip"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    device = get_device()
    path = feature_dir(args.dataset, tag_for(args.model, args.seed)) / "aug_trainall.npz"
    if path.exists() and not args.force:
        print(f"{path.name} already exists, skipping")
        return

    data = load_clean(args.dataset, cfg["data_root"])
    fn = build_extractor(args.dataset, args.model, args.seed, cfg, device, data["classes"])
    copies, bs = cfg["aug"]["copies"], cfg["extract"]["batch_size"]
    g = torch.Generator(device=device)
    g.manual_seed(cfg["aug"]["seed"])

    feats, logits, src = [], [], []
    with ComputeLog("A/01_extract_augmented", f"{args.dataset} {args.model} seed{args.seed}"):
        with torch.no_grad():
            for i in range(0, len(data["x_train"]), bs):
                xb = torch.from_numpy(data["x_train"][i:i + bs]).to(device).permute(0, 3, 1, 2).float() / 255
                ids = torch.arange(i, i + len(xb), device=device)
                for j in range(copies):
                    kind = (ids + j) % len(CORRS)          # each copy of an image gets a different corruption
                    xc = corrupt(xb, kind, g)
                    xu = (xc.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).contiguous()
                    f, l = fn(xu)
                    feats.append(f.float().cpu())
                    logits.append(l.float().cpu())
                    src.append(ids.cpu().numpy())
                if (i // bs) % 20 == 0:
                    print(f"{i}/{len(data['x_train'])}", flush=True)
    src = np.concatenate(src)
    save_npz(path, torch.cat(feats).numpy(), torch.cat(logits).numpy(), data["y_train"][src], src_idx=src)
    print("saved", path)


if __name__ == "__main__":
    main()
