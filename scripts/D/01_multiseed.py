"""Stage D main result: every dataset, model and seed, severity 5. Then mean +- 95% CI over seeds.
Usage: python scripts/D/01_multiseed.py [--force]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data import ALL_CORRUPTIONS
from src.evaluation import (METRICS, MODELS, Ctx, category_average, load_raw, make_grid, mean_ci, run_eval)
from src.methods import base_methods
from src import figstyle as fs
from src.safe_io import upsert_rows
from src.utils import ComputeLog, load_config, result_dir
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    out = result_dir("D")
    grid = make_grid(cfg)

    with ComputeLog("D/01_multiseed"):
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
                    rows, curves, _ = run_eval(ctx, ms, ALL_CORRUPTIONS, [5], grid=grid)
                    curves.to_csv(out / f"curves_{tag}.csv", index=False)
                    rows.to_csv(raw, index=False)          # written last, so a half-done run is redone
                    upsert_rows(out / "temperatures.csv", dict(dataset=ds, model=model, seed=seed,
                                                              T=round(ms.info["T"], 4),
                                                              n_wrong_train=ms.info["dmds_model"].n_wrong),
                                keys=["dataset", "model", "seed"])
                    print("done", tag, flush=True)

    rows = load_raw("D")
    per_seed = category_average(rows)
    per_seed.to_csv(out / "main_per_seed.csv", index=False)
    table = mean_ci(per_seed, ["dataset", "model", "method"], METRICS)
    table.to_csv(out / "main_table.csv", index=False)

    fs.fig_risk_coverage(out, fs.CORE, "mean ± 95% CI over seeds", cfg["datasets"], MODELS)
    fs.fig_model_comparison(out, cfg["datasets"])

    show = table[["dataset", "model", "method", "aurc", "aurc_ci95", "naurc", "naurc_ci95", "sel_acc80"]]
    print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
