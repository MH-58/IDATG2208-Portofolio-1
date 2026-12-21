"""Run a model over images in batches and cache the results on disk."""
import os
from pathlib import Path

import numpy as np
import torch

from src.data import DATASETS
from src.models import clip_text_features, load_clip, load_resnet, make_clip_fn, make_resnet_fn
from src.utils import artifact_dir


def tag_for(model, seed):
    # CLIP is not trained, so it has only one cache. ResNets have one per seed.
    return "clip" if model == "clip" else f"{model}_seed{seed}"


def feature_dir(dataset, tag):
    return artifact_dir("features", dataset, tag)


def run_in_batches(fn, x, batch_size, device):
    f_all, l_all = [], []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch_size])).to(device)
            f, l = fn(xb)
            f_all.append(f.float().cpu())
            l_all.append(l.float().cpu())
    return torch.cat(f_all).numpy(), torch.cat(l_all).numpy()


def save_npz(path, feats, logits, labels, **extra):
    # write to a temp file first, so a disconnect never leaves a half-written file
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, feats=feats.astype(np.float16), logits=logits.astype(np.float32),
             labels=labels.astype(np.int64), **extra)
    os.replace(tmp, path)


def load_npz(path):
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    out["feats"] = out["feats"].astype(np.float32)
    return out


def build_extractor(dataset, model, seed, cfg, device, classes):
    """Returns fn(uint8 NHWC gpu batch) -> (features, logits) for 'resnet18' or 'clip'."""
    if model == "clip":
        clip, tok = load_clip(cfg, device)
        text = clip_text_features(clip, tok, classes, cfg["clip"]["template"], device)
        return make_clip_fn(clip, text, device)
    net = load_resnet(dataset, seed, device)
    info = DATASETS[dataset]
    return make_resnet_fn(net, info["mean"], info["std"], device)
