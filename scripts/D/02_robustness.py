"""Stage D robustness: corruption type, severity, number of samples used to fit the Gaussians."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from src import figstyle as fs
from src.data import ALL_CORRUPTIONS
from src.evaluation import METRICS, MODELS, Ctx, category_average, load_raw, mean_ci, run_eval
from src.features import feature_dir, tag_for
from src.methods import MethodSet, base_methods
from src.safe_io import write_csv
from src.scores import ClassGaussian, DeltaMDS, max_logit, msp, rlog
from src.utils import ComputeLog, artifact_dir, load_config, result_dir

SEVERITIES = [1, 2, 3, 4, 5]
FIT_SEED = 0            # the fit-size sweep uses the seed-0 model, repeats come from random subsets


def _cached(path, force, compute):
    """Return the cached CSV at `path`, or compute it, save it atomically and return it."""
    if path.exists() and not force:
        return pd.read_csv(path)
    df = compute()
    write_csv(df, path)
    return df


# ------------------------------------------------------------------ 1. corruption type / category
def corruption_part(cfg, out):
    rows = load_raw("D")
    rows = rows[rows["corruption"] != "clean"]
    write_csv(rows.groupby(["dataset", "model", "method", "category", "corruption"], as_index=False)[METRICS].mean(),
              out / "by_corruption.csv")
    per_seed = rows.groupby(["dataset", "model", "seed", "method", "category"], as_index=False)[METRICS].mean()
    cat = mean_ci(per_seed, ["dataset", "model", "method", "category"], ["aurc", "naurc"])
    write_csv(cat, out / "by_category.csv")
    fs.fig_by_category(out, cfg["datasets"], MODELS)
    print("by corruption / category done", flush=True)


# ------------------------------------------------------------------ 2. severity 1-5, every seed
def missing_severity_features(ds, model, seed):
    d = feature_dir(ds, tag_for(model, seed))
    return [f"c_{c}_s{s}" for c in ALL_CORRUPTIONS for s in SEVERITIES if not (d / f"c_{c}_s{s}.npz").exists()]


def severity_part(cfg, out, parts, force):
    # check ALL features first, so we never produce a half sweep that silently mixes seeds
    todo = []
    for ds in cfg["datasets"]:
        for model in MODELS:
            for seed in cfg["seeds"]:
                if missing_severity_features(ds, model, seed):
                    todo.append((ds, model, seed))
    if todo:
        print("\nSeverity features are missing. Run these first (each skips files that already exist):")
        for ds, model, seed in todo:
            print(f"  python scripts/E/02_extract_features.py --dataset {ds} --model {model} --seed {seed} "
                  f"--severities 1 2 3 4")
        raise SystemExit("severity sweep not started: features missing (nothing was overwritten)")

    sev_rows = []
    for ds in cfg["datasets"]:
        for model in MODELS:
            for seed in cfg["seeds"]:
                def compute(ds=ds, model=model, seed=seed):
                    ctx = Ctx(ds, model, seed, cfg)
                    ms = base_methods(ctx, cfg)
                    r, _, _ = run_eval(ctx, ms, ALL_CORRUPTIONS, SEVERITIES)
                    return category_average(r)
                sev_rows.append(_cached(parts / f"severity_{ds}_{model}_seed{seed}.csv", force, compute))
                print("severity done:", ds, model, "seed", seed, flush=True)
    sev = pd.concat(sev_rows, ignore_index=True)
    write_csv(sev, out / "severity.csv")                       # one row per seed (same columns as before)
    write_csv(mean_ci(sev, ["dataset", "model", "method", "severity"], ["err", "aurc", "naurc", "sel_acc80"]),
              out / "severity_summary.csv")                     # NEW: mean ± 95% CI over seeds
    fs.fig_severity(out, cfg["datasets"], MODELS)


# ------------------------------------------------------------------ 3. number of fitting samples
def fit_size_sweep(ds, model, cfg):
    """Fit MDS and Delta-MDS on a random subset of the training features, evaluate on all corruptions."""
    ctx = Ctx(ds, model, FIT_SEED, cfg)
    tr = ctx.train
    n_all = len(tr["labels"])
    correct_all = tr["logits"].argmax(1) == tr["labels"]
    K, mpc = ctx.K, cfg["scores"]["min_per_class"]
    out = []
    for n in cfg["robust"]["fit_sizes"]:
        n = min(n, n_all)
        reps = 1 if n >= n_all else cfg["robust"]["repeats"]
        for r in range(reps):
            rng = np.random.default_rng([FIT_SEED, n, r])
            idx = rng.choice(n_all, n, replace=False)
            f, y, c = tr["feats"][idx], tr["labels"][idx], correct_all[idx]
            ms = MethodSet(ctx)
            ms.base["msp"] = lambda f_, l: msp(l)
            ms.base["maxlogit"] = lambda f_, l: max_logit(l)
            ms.base["rlog"] = lambda f_, l: rlog(l)
            mds = ClassGaussian(mpc).fit(f, y, K)
            ms.base["mds"] = lambda f_, l, g=mds: g.score(f_)
            try:
                dm = DeltaMDS(mpc).fit(f, y, c, K)
                ms.base["dmds"] = lambda f_, l, g=dm: g.score(f_)
            except ValueError as e:
                print(f"  n={n} repeat {r}: Delta-MDS skipped ({e})")
            rows, _, _ = run_eval(ctx, ms, ALL_CORRUPTIONS, [5])
            for _, a in category_average(rows).iterrows():
                out.append(dict(dataset=ds, model=model, n=n, repeat=r, n_wrong=int((~c).sum()),
                                method=a["method"], aurc=a["aurc"], naurc=a["naurc"]))
        print(f"  {ds}/{model} n={n} done", flush=True)
    return pd.DataFrame(out)


def fitsize_part(cfg, out, parts, force):
    pieces = []
    for ds in cfg["datasets"]:
        for model in MODELS:
            pieces.append(_cached(parts / f"fitsize_{ds}_{model}.csv", force,
                                  lambda ds=ds, model=model: fit_size_sweep(ds, model, cfg)))
            print("fit-size done:", ds, model, flush=True)
    write_csv(pd.concat(pieces, ignore_index=True), out / "fit_size.csv")
    fs.fig_fit_size(out, cfg["datasets"], MODELS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["category", "severity", "fitsize"],
                    choices=["category", "severity", "fitsize"])
    ap.add_argument("--force", action="store_true", help="recompute cached severity / fit-size pieces")
    args = ap.parse_args()
    cfg = load_config()
    out = result_dir("D")
    parts = artifact_dir("d02_parts")
    with ComputeLog("D/02_robustness", " ".join(args.parts)):
        if "category" in args.parts:
            corruption_part(cfg, out)
        if "severity" in args.parts:
            severity_part(cfg, out, parts, args.force)
        if "fitsize" in args.parts:
            fitsize_part(cfg, out, parts, args.force)


if __name__ == "__main__":
    main()

