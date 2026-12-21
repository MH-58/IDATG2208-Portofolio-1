"""Stage B: logistic regression selector on [msp_ts, maxlogit, dmds] vs each single score."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy import stats
from src.data import ALL_CORRUPTIONS
from src.evaluation import (METRICS, MODELS, Ctx, category_average, load_raw, make_grid, mean_ci, run_eval)
from src.methods import FEATS, add_logreg, base_methods
from src import figstyle as fs
from src.safe_io import upsert_rows
from src.utils import ComputeLog, load_config, result_dir

SINGLES = ["msp", "msp_ts", "maxlogit", "rlog", "mds", "dmds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    out = result_dir("B")
    grid = make_grid(cfg)

    with ComputeLog("B/01_logreg_selector"):
        for ds in cfg["datasets"]:
            for model in MODELS:
                for seed in cfg["seeds"]:
                    tag = f"{ds}_{model}_seed{seed}"
                    raw = out / f"raw_{tag}.csv"
                    if raw.exists() and not args.force:
                        print("skip", tag)
                        continue
                    ctx = Ctx(ds, model, seed, cfg)
                    ms = base_methods(ctx, cfg)
                    add_logreg(ms, "logreg", FEATS)
                    info = ms.info["logreg"]
                    # FIX: upsert, a --force rerun used to add duplicate rows
                    upsert_rows(out / "logreg_coefs.csv", dict(
                        dataset=ds, model=model, seed=seed, intercept=round(info["intercept"], 4),
                        **{f"coef_{n}": round(c, 4) for n, c in zip(info["features"], info["coef"])}),
                        keys=["dataset", "model", "seed"])
                    rows, curves, _ = run_eval(ctx, ms, ALL_CORRUPTIONS, [5], grid=grid)
                    curves.to_csv(out / f"curves_{tag}.csv", index=False)
                    rows.to_csv(raw, index=False)
                    print("done", tag, flush=True)

    per_seed = category_average(load_raw("B"))
    table = mean_ci(per_seed[per_seed["method"].isin(SINGLES + ["logreg"])],
                    ["dataset", "model", "method"], METRICS)
    table.to_csv(out / "logreg_vs_single.csv", index=False)

    # does the logistic regression beat each single score? paired over seeds, difference = logreg - single
    piv = per_seed.pivot_table(index=["dataset", "model", "seed"], columns="method", values="aurc")
    win = []
    for (ds, model), g in piv.groupby(level=[0, 1]):
        for s in SINGLES:
            diff = (g["logreg"] - g[s]).values
            n = len(diff)
            sd = diff.std(ddof=1) if n > 1 else 0.0
            ci = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
            win.append(dict(dataset=ds, model=model, single=s, mean_diff_aurc=diff.mean(), ci95=ci,
                            seeds_logreg_better=int((diff < 0).sum()), n_seeds=n,
                            seeds_independent=bool(model != "clip")))
    win = pd.DataFrame(win)
    win.to_csv(out / "win_table.csv", index=False)

    fs.fig_risk_coverage(out, fs.B_METHODS, "logistic regression selector", cfg["datasets"], MODELS)

    print(table[["dataset", "model", "method", "aurc", "aurc_ci95", "naurc", "sel_acc80"]].round(4).to_string(index=False))
    print("\nlogreg minus single score (AURC). Negative = logistic regression is better:")
    print(win.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
