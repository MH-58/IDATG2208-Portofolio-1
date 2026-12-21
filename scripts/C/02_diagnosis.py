"""Stage C diagnosis: few wrong examples, and the Gaussian assumption.
Resumable: every (dataset, model) pair is saved to artifacts/c02_parts/ when it is finished.
Usage: python scripts/C/02_diagnosis.py [--repeats 10] [--force]"""
import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter
from scipy import stats
from src.data import ALL_CORRUPTIONS
from src.evaluation import MODELS, Ctx, category_average, run_eval
from src.methods import MethodSet, base_methods
from src import figstyle as fs
from src.scores import ClassGaussian, DeltaMDS
from src.utils import ComputeLog, artifact_dir, load_config, result_dir

SIZES = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]


class Pair:
    """Delta-MDS score from a ready 'correct' Gaussian and a 'wrong' Gaussian."""

    def __init__(self, good, bad):
        self.good, self.bad = good, bad

    def score(self, feats):
        return self.good.score(feats) - self.bad.score(feats)


def process_pair(ds, model, cfg, out, repeats):
    mpc = cfg["scores"]["min_per_class"]
    counts, sweep, gauss = [], [], []
    t0 = time.time()

    # (a) how many wrong training examples are there, for every seed
    ctx = None
    for seed in cfg["seeds"]:
        c = Ctx(ds, model, seed, cfg)
        tr = c.train
        correct = tr["logits"].argmax(1) == tr["labels"]
        row = dict(dataset=ds, model=model, seed=seed, n_train=len(correct),
                   n_wrong=int((~correct).sum()), num_classes=c.K)
        if row["n_wrong"] >= 2:
            dm = DeltaMDS(mpc).fit(tr["feats"], tr["labels"], correct, c.K)
            row.update(shrink_correct=dm.good.shrinkage, shrink_wrong=dm.bad.shrinkage,
                       classes_with_wrong_means=int((dm.bad.counts >= mpc).sum()))
        counts.append(row)
        if seed == 0:
            ctx = c
    print(f"counts done {ds} {model} ({time.time() - t0:.0f}s)", flush=True)

    # (b) controlled experiment, seed 0: fit the 'wrong' Gaussian on only m wrong samples
    tr = ctx.train
    correct = tr["logits"].argmax(1) == tr["labels"]
    wrong_idx = np.where(~correct)[0]
    n_wrong = len(wrong_idx)
    full = base_methods(ctx, cfg)
    good = full.info["dmds_model"].good          # the correct set never changes, so fit it only once
    sizes = [s for s in SIZES if s < n_wrong] + [n_wrong]
    if n_wrong < 2:
        print("  fewer than 2 wrong samples, Delta-MDS cannot be fitted here", ds, model)
    else:
        for m in sizes:
            reps = 1 if m == n_wrong else repeats
            for r in range(reps):
                rng = np.random.RandomState(7 * m + r)
                sel = rng.choice(wrong_idx, m, replace=False)
                bad = ClassGaussian(mpc).fit(tr["feats"][sel], tr["labels"][sel], ctx.K)
                ms = MethodSet(ctx)
                for ref in ["msp", "maxlogit", "rlog", "mds"]:
                    ms.base[ref] = full.base[ref]
                pair = Pair(good, bad)
                ms.base["dmds"] = lambda f, l, g=pair: g.score(f)
                rows, _, _ = run_eval(ctx, ms, ALL_CORRUPTIONS, [5])
                for _, a in category_average(rows).iterrows():
                    sweep.append(dict(dataset=ds, model=model, n_wrong_used=m, repeat=r,
                                      method=a["method"], aurc=a["aurc"], naurc=a["naurc"]))
            print(f"  {ds}/{model}: wrong samples used = {m}  ({time.time() - t0:.0f}s)", flush=True)

    # (c) Gaussian check on HELD-OUT clean validation samples
    # (in-sample distances are too small when n < dim, so they say nothing about Gaussianity)
    dm = full.info["dmds_model"]
    D = tr["feats"].shape[1]
    v = ctx.val_clean
    v_correct = v["logits"].argmax(1) == v["labels"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (name, g, mask, vmask) in zip(axes, [("correct", dm.good, correct, v_correct),
                                                  ("wrong", dm.bad, ~correct, ~v_correct)]):
        f, y = tr["feats"][mask], tr["labels"][mask]
        res = g.residuals(f, y)
        enough = len(f) >= 20
        fv, yv = v["feats"][vmask], v["labels"][vmask]
        d2 = np.sort(g.sq_dists(fv)[np.arange(len(fv)), yv]) if len(fv) else np.array([])
        gauss.append(dict(dataset=ds, model=model, set=name, n_train=len(f), n_heldout=len(fv), dim=D,
                          shrinkage=g.shrinkage,
                          heldout_mean_d2_over_dim=float(d2.mean() / D) if len(d2) else np.nan,
                          train_mean_abs_skew=float(np.abs(stats.skew(res, axis=0)).mean()) if enough else np.nan,
                          train_mean_excess_kurtosis=float(stats.kurtosis(res, axis=0).mean()) if enough else np.nan))
        if len(d2):
            q = stats.chi2.ppf((np.arange(len(d2)) + 0.5) / len(d2), df=D)
            pick = np.linspace(0, len(d2) - 1, min(len(d2), 3000)).astype(int)
            ax.loglog(q[pick], d2[pick], ".", markersize=3)
            lo, hi = min(q.min(), d2.min()), max(q.max(), d2.max())
            ax.plot([lo, hi], [lo, hi], "k--")
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.text(0.5, 0.5, "no held-out samples", ha="center", transform=ax.transAxes)
        ax.set_title(f"{name} set (fit n={len(f)}, held-out n={len(fv)})", fontsize=9)
        ax.set_xlabel(f"chi-square({D}) quantile")
        ax.set_ylabel("squared Mahalanobis distance")
    fig.suptitle(f"{ds} / {model}: Gaussian check on held-out clean validation samples", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"qq_{ds}_{model}.png", dpi=150)
    plt.close(fig)
    return dict(counts=counts, sweep=sweep, gauss=gauss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=None, help="default: robust.repeats from the config")
    ap.add_argument("--force", action="store_true", help="ignore saved parts and recompute everything")
    args = ap.parse_args()
    cfg = load_config()
    repeats = args.repeats or cfg["robust"]["repeats"]
    out = result_dir("C")
    parts_dir = artifact_dir("c02_parts")
    counts, sweep, gauss = [], [], []

    with ComputeLog("C/02_diagnosis", f"repeats={repeats}"):
        for ds in cfg["datasets"]:
            for model in MODELS:
                part = parts_dir / f"{ds}_{model}_rep{repeats}.pkl"
                pngs_ok = (out / f"qq_{ds}_{model}.png").exists()
                if part.exists() and pngs_ok and not args.force:
                    print("skip (already done):", ds, model, flush=True)
                    res = pickle.load(open(part, "rb"))
                else:
                    res = process_pair(ds, model, cfg, out, repeats)
                    tmp = part.with_suffix(".tmp")
                    pickle.dump(res, open(tmp, "wb"))
                    tmp.replace(part)
                counts += res["counts"]
                sweep += res["sweep"]
                gauss += res["gauss"]

        pd.DataFrame(counts).to_csv(out / "wrong_counts.csv", index=False)
        pd.DataFrame(sweep).to_csv(out / "wrong_size.csv", index=False)
        pd.DataFrame(gauss).to_csv(out / "gaussianity.csv", index=False)
        fs.fig_wrong_size(out, cfg["datasets"], MODELS)

    print("\nWrong training examples (and shrinkage used for the 'wrong' covariance, 1.0 = plain sphere):")
    print(pd.DataFrame(counts).round(3).to_string(index=False))
    print("\nGaussianity. heldout_mean_d2_over_dim near 1 = good fit. skew and excess kurtosis near 0 = Gaussian-like:")
    print(pd.DataFrame(gauss).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
