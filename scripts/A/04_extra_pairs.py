"""Paired comparisons of Delta-MDS and RLog against plain and temperature-scaled MSP.
Writes results/A/significance_extra.csv. Does not touch significance.csv.
CLIP seeds are not independent trainings, so its t-test columns are flagged and not corrected."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy import stats
from src.data import ALL_CORRUPTIONS
from src.evaluation import MODELS, Ctx, bootstrap, category_average, ci_from_boot, holm, load_raw, run_eval
from src.methods import base_methods
from src.utils import ComputeLog, load_config, result_dir

# (a, b): difference = AURC(a) - AURC(b). Negative means a is better.
PAIRS = [("dmds", "msp_ts"), ("dmds", "msp"), ("rlog", "msp_ts"), ("rlog", "msp")]
PRACTICAL = 0.001


def paired_ttest(a, b, independent):
    """FIX: a paired t-test over seeds is only valid when the seeds are independent runs and the
    differences vary. CLIP is zero-shot, its 5 'seeds' share one classifier, so no t-test there
    (use the bootstrap CI). Before, a zero-variance difference got p = 1.0, which reads as
    'no difference' although the difference was the same non-zero value in every seed."""
    x = np.asarray(a, float) - np.asarray(b, float)
    if not independent:
        return np.nan, np.nan, "not valid: CLIP seeds share one zero-shot classifier, use the bootstrap CI"
    if np.std(x) == 0:
        return np.nan, np.nan, "not defined: identical difference in every seed"
    t, p = stats.ttest_rel(a, b)
    return float(t), float(p), ""


def holm_finite(p):
    """Holm correction over the finite p-values only; NaN stays NaN."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = holm(p[ok])
    return out


def main():
    cfg = load_config()
    out = result_dir("A")
    names = sorted({m for p in PAIRS for m in p})
    per_seed = category_average(load_raw("A"))
    piv = per_seed.pivot_table(index=["dataset", "model", "seed"], columns="method", values="aurc")
    results = []

    with ComputeLog("A/04_extra_pairs"):
        for ds in cfg["datasets"]:
            for model in MODELS:
                ctx = Ctx(ds, model, 0, cfg)
                ms = base_methods(ctx, cfg)
                rows, _, kept = run_eval(ctx, ms, ALL_CORRUPTIONS, [5], keep=True)
                point = category_average(rows).set_index("method")["aurc"]
                boots, _ = bootstrap(kept, names, None, cfg["eval"]["n_boot"], seed=0)
                g = piv.loc[(ds, model)]
                block = []
                for a, b in PAIRS:
                    x = (g[a] - g[b]).values
                    _, p, note = paired_ttest(g[a].values, g[b].values, independent=(model != "clip"))
                    d = boots[:, names.index(a)] - boots[:, names.index(b)]
                    lo, hi = ci_from_boot(d)
                    block.append(dict(dataset=ds, model=model, comparison=f"{a} - {b}",
                                      seeds_independent=bool(model != "clip"),
                                      mean_diff_aurc_seeds=float(x.mean()), seeds_a_better=int((x < 0).sum()),
                                      n_seeds=len(x), p_ttest=p, ttest_note=note,
                                      boot_diff_seed0=float(point[a] - point[b]),
                                      boot_lo=float(lo), boot_hi=float(hi),
                                      boot_ci_excludes_zero=bool(lo > 0 or hi < 0),
                                      practically_meaningful=bool(abs(point[a] - point[b]) >= PRACTICAL)))
                for r, pa in zip(block, holm_finite([r["p_ttest"] for r in block])):
                    r["p_holm"] = float(pa)
                results += block
                print("done", ds, model, flush=True)

    df = pd.DataFrame(results)
    ind = df["seeds_independent"].values
    ph = np.full(len(df), np.nan)
    ph[ind] = holm_finite(df.loc[ind, "p_ttest"].values)      # Holm over all valid (ResNet) tests
    df["p_holm_global"] = ph
    df.to_csv(out / "significance_extra.csv", index=False)
    print(df[["dataset", "model", "comparison", "seeds_independent", "mean_diff_aurc_seeds", "seeds_a_better",
              "p_holm_global", "boot_diff_seed0", "boot_lo", "boot_hi", "boot_ci_excludes_zero",
              "practically_meaningful"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
