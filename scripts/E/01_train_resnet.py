"""Train a CIFAR ResNet-18. Usage: python scripts/E/01_train_resnet.py --dataset cifar10 --seed 0"""
import argparse
import contextlib
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F
from src.data import DATASETS, get_split_indices, load_clean
from src.models import CifarResNet18, checkpoint_path
from src.safe_io import upsert_rows
from src.utils import ComputeLog, get_device, load_config, result_dir, set_seed


def random_crop_flip(x, pad=4):
    """Random crop (with padding) and horizontal flip, done on the gpu for the whole batch."""
    b, c, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad))
    oy = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    ox = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    ar = torch.arange(h, device=x.device)
    rows = (oy[:, None] + ar[None, :])[:, None, :, None]
    cols = (ox[:, None] + ar[None, :])[:, None, None, :]
    bi = torch.arange(b, device=x.device)[:, None, None, None]
    ci = torch.arange(c, device=x.device)[None, :, None, None]
    out = xp[bi, ci, rows, cols]
    flip = torch.rand(b, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def to_gpu(x_uint8_nhwc, device):
    return torch.from_numpy(x_uint8_nhwc).to(device).permute(0, 3, 1, 2).contiguous()


def train(args, cfg):
    tc = cfg["train"]
    epochs = 1 if args.dry_run else (args.epochs or tc["epochs"])
    device = get_device()
    use_amp = device.type == "cuda"
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    info = DATASETS[args.dataset]
    data = load_clean(args.dataset, cfg["data_root"])
    train_idx, val_idx = get_split_indices(len(data["x_train"]), args.seed, cfg["val_size"])
    if args.dry_run:
        train_idx = train_idx[:5000]
    x_tr, y_tr = to_gpu(data["x_train"][train_idx], device), torch.from_numpy(data["y_train"][train_idx]).to(device)
    x_va, y_va = to_gpu(data["x_train"][val_idx], device), torch.from_numpy(data["y_train"][val_idx]).to(device)
    x_te, y_te = to_gpu(data["x_test"], device), torch.from_numpy(data["y_test"]).to(device)

    mean = torch.tensor(info["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(info["std"], device=device).view(1, 3, 1, 1)

    def prep(xb, augment=False):
        x = (xb.float() / 255 - mean) / std
        if augment:
            x = random_crop_flip(x)
        return x.contiguous(memory_format=torch.channels_last)

    model = CifarResNet18(info["num_classes"]).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=tc["lr"], momentum=tc["momentum"],
                          weight_decay=tc["weight_decay"], nesterov=True)
    bs = tc["batch_size"]
    steps = len(x_tr) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], epochs=epochs, steps_per_epoch=steps, pct_start=0.25)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    final = checkpoint_path(args.dataset, args.seed)
    resume = final.with_name(final.stem + "_resume.pt")
    start = 0
    if resume.exists() and not args.force and not args.dry_run:
        ck = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start = ck["epoch"]
        print(f"resuming from epoch {start}")

    @torch.no_grad()
    def accuracy(x, y):
        model.eval()
        ok = 0
        for i in range(0, len(x), 1000):
            ok += (model(prep(x[i:i + 1000])).argmax(1) == y[i:i + 1000]).sum().item()
        return ok / len(x)

    t0 = time.time()
    for epoch in range(start, epochs):
        torch.manual_seed(args.seed * 1000 + epoch)   # same data order even after a resume
        perm = torch.randperm(len(x_tr), device=device)
        model.train()
        total = 0.0
        for i in range(steps):
            idx = perm[i * bs:(i + 1) * bs]
            xb, yb = prep(x_tr[idx], augment=True), y_tr[idx]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{epochs}  loss {total / steps:.4f}  val acc {accuracy(x_va, y_va):.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if not args.dry_run and ((epoch + 1) % 3 == 0) and epoch + 1 < epochs:
            tmp = resume.with_name(resume.stem + ".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch + 1}, tmp)
            os.replace(tmp, resume)

    val_acc, test_acc = accuracy(x_va, y_va), accuracy(x_te, y_te)
    print(f"FINAL  val acc {val_acc:.4f}  test acc {test_acc:.4f}")
    if args.dry_run:
        print("dry run finished, nothing was saved")
        return
    torch.save(model.state_dict(), final)
    if resume.exists():
        os.remove(resume)
    upsert_rows(result_dir("E") / "train_log.csv", dict(dataset=args.dataset, seed=args.seed, epochs=epochs,
                                                       val_acc=round(val_acc, 4), test_acc=round(test_acc, 4)),
                keys=["dataset", "seed"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=list(DATASETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="retrain even if a checkpoint exists")
    ap.add_argument("--dry-run", action="store_true", help="1 epoch on 5000 images, saves nothing")
    args = ap.parse_args()
    cfg = load_config()
    final = checkpoint_path(args.dataset, args.seed)
    if final.exists() and not args.force and not args.dry_run:
        print(f"{final} already exists, skipping (use --force to retrain)")
        return
    log = contextlib.nullcontext() if args.dry_run else ComputeLog("E/01_train_resnet", f"{args.dataset} seed{args.seed}")
    with log:
        train(args, cfg)


if __name__ == "__main__":
    main()
