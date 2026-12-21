"""Stage C uncertainty: ECE and NLL before / after temperature scaling, reliability diagrams,
selective accuracy at 80% coverage (with the oracle upper bound)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from src.data import ALL_CORRUPTIONS, CATEGORY_OF
from src.evaluation import MODELS, Ctx, load_raw, mean_ci
from src.metrics import ece
from src.plotting import plot_reliability
from src.scores import msp
from src.utils import ComputeLog, load_config, result_dir


def nll(logits, labels, T):
    lp = log_softmax(logits.astype(np.float64) / T, axis=1)
    return float(-lp[np.arange(len(labels)), labels].mean())


def calib_stats(L, y, T):
    correct = L.argmax(1) == y
    return dict(T=T, acc=float(correct.mean()),
                ece_before=ece(msp(L, 1.0), correct), ece_after=ece(msp(L, T), correct),
                nll_before=nll(L, y, 1.0), nll_after=nll(L, y, T))


def main():
    cfg = load_config()
    out = result_dir("C")
    per_seed, rel_rows = [], []
    with ComputeLog("C/01_calibration"):
        for ds in cfg["datasets"]:
            for model in MODELS:
                for seed in cfg["seeds"]:
                    ctx = Ctx(ds, model, seed, cfg)
                    T = ctx.temperature()
                    t = ctx.test
                    base = dict(dataset=ds, model=model, seed=seed)
                    per_seed.append(dict(base, setting="clean", **calib_stats(t["logits"], t["labels"], T)))
                    rows, pooled_L, pooled_y = [], [], []
                    for c in ALL_CORRUPTIONS:
                        z = ctx.corrupted(c, 5)
                        L = np.concatenate([t["logits"], z["logits"]])   # one 50/50 mix
                        y = np.concatenate([t["labels"], z["labels"]])
                        s = calib_stats(L, y, T)
                        s["category"] = CATEGORY_OF[c]
                        rows.append(s)
                        if seed == 0:
                            pooled_L.append(L)   # the diagram uses the same mixes as the table
                            pooled_y.append(y)
                    avg = pd.DataFrame(rows).groupby("category").mean(numeric_only=True).mean()
                    per_seed.append(dict(base, setting="mixed", **avg.to_dict()))
                    if seed == 0:
                        Lp, yp = np.concatenate(pooled_L), np.concatenate(pooled_y)
                        correct = Lp.argmax(1) == yp
                        c_before, c_after = msp(Lp, 1.0), msp(Lp, T)
                        rel_rows.append(dict(dataset=ds, model=model, T=T,
                                             pooled_ece_before=ece(c_before, correct),
                                             pooled_ece_after=ece(c_after, correct)))
                        plot_reliability([(f"{ds} / {model}: before temperature scaling", c_before, correct),
                                          (f"{ds} / {model}: after (T = {T:.2f})", c_after, correct)],
                                         out / f"reliability_{ds}_{model}.png")
                    print("done", ds, model, seed, "T =", round(T, 3), flush=True)

        df = pd.DataFrame(per_seed)
        df.to_csv(out / "calibration_per_seed.csv", index=False)
        pd.DataFrame(rel_rows).to_csv(out / "reliability_ece.csv", index=False)
        summ = mean_ci(df, ["dataset", "model", "setting"],
                       ["T", "acc", "ece_before", "ece_after", "nll_before", "nll_after"])
        summ.to_csv(out / "calibration_summary.csv", index=False)

        # selective accuracy at 80% coverage, from the stage D raw results.
        # the oracle rejects 20% of the images, all of them wrong ones first: error = max(0, err - 0.2) / 0.8
        raw = load_raw("D")
        raw = raw[raw["corruption"] != "clean"].copy()
        raw["oracle_sel_acc80"] = 1.0 - np.maximum(0.0, raw["err"] - 0.2) / 0.8
        cols = ["sel_acc80", "err", "oracle_sel_acc80"]
        per_cat = raw.groupby(["dataset", "model", "seed", "method", "category"], as_index=False)[cols].mean()
        ps = per_cat.groupby(["dataset", "model", "seed", "method"], as_index=False)[cols].mean()
        sel = mean_ci(ps, ["dataset", "model", "method"], cols)
        sel.to_csv(out / "sel_acc80.csv", index=False)

    print("\nCalibration (mean over seeds):")
    print(summ[["dataset", "model", "setting", "T", "ece_before", "ece_after", "nll_before", "nll_after"]]
          .round(4).to_string(index=False))
    print("\nECE printed on the reliability figures (pooled mixes, seed 0):")
    print(pd.DataFrame(rel_rows).round(4).to_string(index=False))
    print("\nSelective accuracy at 80% coverage. 'err' = error without abstaining, oracle = best possible:")
    print(sel[["dataset", "model", "method", "sel_acc80", "oracle_sel_acc80", "err"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
