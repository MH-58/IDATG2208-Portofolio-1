"""Stage E: MSP, MaxLogit, MDS and Delta-MDS (plus RLog and temperature-scaled MSP) on a dataset.
Usage: python scripts/E/03_evaluate.py --dataset cifar10 --seed 0"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from src.data import ALL_CORRUPTIONS, DATASETS
from src.evaluation import (CORE, MODELS, Ctx, bootstrap, category_average, category_average_curves,
                            ci_from_boot, make_grid, run_eval)
from src.methods import base_methods
from src.plotting import plot_curve_bands
from src.utils import ComputeLog, load_config, result_dir
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=list(DATASETS))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config()
    out = result_dir("E")
    grid = make_grid(cfg)
    tables = []

    with ComputeLog("E/03_evaluate", f"{args.dataset} seed{args.seed}"):
        for model in MODELS:
            print(f"\n=== {args.dataset} / {model} / seed {args.seed} ===")
            ctx = Ctx(args.dataset, model, args.seed, cfg)
            ms = base_methods(ctx, cfg)
            names = ms.names()
            print("temperature fitted on the validation mix: T =", round(ms.info["T"], 3))
            print("wrongly classified train samples used for the 'wrong' Gaussian:", ms.info["dmds_model"].n_wrong)

            rows, curves, kept = run_eval(ctx, ms, ALL_CORRUPTIONS, [5], grid=grid, keep=True)
            tag = f"{args.dataset}_{model}_seed{args.seed}"
            rows.to_csv(out / f"raw_{tag}.csv", index=False)
            curves.to_csv(out / f"curves_{tag}.csv", index=False)

            point = category_average(rows).set_index("method").loc[names].reset_index()
            clean = rows[rows["corruption"] == "clean"].set_index("method").loc[names]
            aurc_b, curve_b = bootstrap(kept, names, grid, cfg["eval"]["n_boot"], seed=args.seed)
            lo, hi = ci_from_boot(aurc_b)
            point["aurc_lo"], point["aurc_hi"] = lo, hi
            point["clean_aurc"] = clean["aurc"].values
            tables.append(point.drop(columns=["severity"]))

            # risk-coverage plot with bootstrap bands
            pc = category_average_curves(curves)
            c_lo, c_hi = ci_from_boot(curve_b)
            bands = {}
            for m in CORE:
                y = pc[pc["method"] == m].sort_values("coverage")["risk"].values
                j = names.index(m)
                bands[m] = (y, c_lo[j], c_hi[j])
            plot_curve_bands(grid, bands, f"{args.dataset} / {model}: mixed clean + corrupted (sev 5)",
                             out / f"risk_coverage_{args.dataset}_{model}.png")

        table = pd.concat(tables, ignore_index=True)
        table.to_csv(out / f"E_table_{args.dataset}.csv", index=False)

    show = table[["model", "method", "err", "aurc", "aurc_lo", "aurc_hi", "naurc", "sel_acc80", "clean_aurc"]]
    print("\nAURC / NAURC averaged over 15 corruptions (95% bootstrap CI on AURC). Lower is better.")
    print(show.round(4).to_string(index=False))
    for model in MODELS:
        t = table[table["model"] == model].set_index("method")
        print(f"{model}: AURC(dmds) / AURC(mds) = {t.loc['dmds', 'aurc'] / t.loc['mds', 'aurc']:.2f}  "
              f"(the paper reports roughly 0.5 on CLIP)")


if __name__ == "__main__":
    main()
