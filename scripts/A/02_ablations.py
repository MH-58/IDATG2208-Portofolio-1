"""Stage A: augmented Delta-MDS, feature-removal ablations of the logistic regression."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from src.data import ALL_CORRUPTIONS
from src.evaluation import METRICS, MODELS, Ctx, category_average, load_raw, mean_ci, run_eval
from src.pipeline import build_all
from src import figstyle as fs
from src.safe_io import upsert_rows
from src.utils import ComputeLog, load_config, result_dir

ORDER = ["rlog", "msp_ts", "maxlogit", "dmds", "dmds_aug", "logreg", "logreg_no_msp", "logreg_no_maxlogit",
         "logreg_no_dmds", "logreg_aug", "logreg_aug_no_msp", "logreg_aug_no_maxlogit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    out = result_dir("A")
    counts = []

    with ComputeLog("A/02_ablations"):
        for ds in cfg["datasets"]:
            for model in MODELS:
                for seed in cfg["seeds"]:
                    tag = f"{ds}_{model}_seed{seed}"
                    raw = out / f"raw_{tag}.csv"
                    if raw.exists() and not args.force:
                        print("skip", tag)
                        continue
                    ctx = Ctx(ds, model, seed, cfg)
                    ms = build_all(ctx, cfg)
                    rows, _, _ = run_eval(ctx, ms, ALL_CORRUPTIONS, [5])
                    counts.append(dict(dataset=ds, model=model, seed=seed,
                                       wrong_without_aug=ms.info["dmds_model"].n_wrong,
                                       wrong_with_aug=ms.info["dmds_aug_model"].n_wrong,
                                       correct_with_aug=ms.info["dmds_aug_model"].n_correct))
                    rows.to_csv(raw, index=False)
                    print("done", tag, flush=True)
        if counts:
            upsert_rows(out / "wrong_counts_aug.csv", counts, keys=["dataset", "model", "seed"])

    per_seed = category_average(load_raw("A"))
    table = mean_ci(per_seed, ["dataset", "model", "method"], METRICS)
    table.to_csv(out / "ablation_table.csv", index=False)
    # FIX: readable x-axis ticks, "LogReg w/o X" labels, method colours (src/figstyle.py)
    fs.fig_ablation(out, cfg["datasets"], MODELS, ORDER)
    print(table[["dataset", "model", "method", "aurc", "aurc_ci95", "naurc"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
