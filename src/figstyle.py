"""One plotting style for every figure in the report.

Why this file exists: the old plotting helpers picked colours by position in the legend, so the
same method got different colours in different figures (e.g. MSP blue in the risk-coverage plots
but red in the corruption-category bars). Here every method has ONE fixed colour and label.

All figure functions read the CSVs that the stage scripts already write, so a figure can be
redrawn in seconds without recomputing anything (see scripts/plots/replot_all.py).
Only matplotlib, numpy, pandas and scipy are used, no imports from the rest of src/.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from scipy import stats

# ---------------------------------------------------------------- fixed style per method
STYLE = {
    # method:              (colour,    label)
    "msp":                 ("#1f77b4", "MSP"),
    "msp_ts":              ("#17becf", "MSP (temp. scaled)"),
    "maxlogit":            ("#ff7f0e", "MaxLogit"),
    "mds":                 ("#2ca02c", "MDS"),
    "dmds":                ("#d62728", "Δ-MDS"),
    "rlog":                ("#9467bd", "RLog"),
    "logreg":              ("#000000", "LogReg"),
    "dmds_aug":            ("#e377c2", "Δ-MDS (aug)"),
    "logreg_aug":          ("#7f7f7f", "LogReg (aug)"),
    "logreg_no_msp":       ("#000000", "LogReg w/o MSP"),
    "logreg_no_maxlogit":  ("#000000", "LogReg w/o MaxLogit"),
    "logreg_no_dmds":      ("#000000", "LogReg w/o Δ-MDS"),
    "logreg_aug_no_msp":   ("#7f7f7f", "LogReg (aug) w/o MSP"),
    "logreg_aug_no_maxlogit": ("#7f7f7f", "LogReg (aug) w/o MaxLogit"),
    "logreg_aug_no_dmds":  ("#7f7f7f", "LogReg (aug) w/o Δ-MDS"),
}
MODEL_STYLE = {"resnet18": ("#4d4d4d", "ResNet-18 (CNN)"), "clip": ("#a6a6a6", "CLIP ViT-B/32")}
DATASET_LABEL = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
MODEL_ORDER = ["resnet18", "clip"]

CORE = ["msp", "maxlogit", "mds", "dmds", "rlog"]                 # stage E / D figures
B_METHODS = ["msp_ts", "maxlogit", "dmds", "rlog", "logreg"]       # stage B figure
ABLATION_ORDER = ["rlog", "msp_ts", "maxlogit", "dmds", "dmds_aug", "logreg", "logreg_no_msp",
                  "logreg_no_maxlogit", "logreg_no_dmds", "logreg_aug", "logreg_aug_no_msp",
                  "logreg_aug_no_maxlogit"]
FIGSIZE = (6.5, 4.5)
DPI = 150


def color(m):
    return STYLE.get(m, ("#8c564b", m))[0]


def label(m):
    return STYLE.get(m, ("#8c564b", m))[1]


def title(ds, model):
    return f"{DATASET_LABEL.get(ds, ds)} / {MODEL_STYLE.get(model, (None, model))[1]}"


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.tight_layout()
    fig.savefig(tmp, dpi=DPI)
    plt.close(fig)
    tmp.replace(path)          # never leaves a half-written png behind


def _present(values, wanted):
    have = set(values)
    return [w for w in wanted if w in have]


# ---------------------------------------------------------------- statistics
def t_ci95(values):
    """Half-width of the two-sided 95% t-interval of the mean (0 if fewer than 2 values).
    Same formula as mean_ci() in src/evaluation.py (t * sd / sqrt(n))."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 2:
        return 0.0
    return float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n))


def mean_and_ci(df, by, value, rep):
    """Mean and 95% t-CI of `value` over the replicate column `rep` (seed or repeat)."""
    g = df.groupby(by + [rep], as_index=False)[value].mean()
    out = g.groupby(by)[value].agg(mean="mean", ci=t_ci95, n_rep="size").reset_index()
    return out


def category_average_curves(curves):
    """Per seed: average the corrupted mixes within each category, then over the 4 categories.
    The clean-only rows are left out. Matches category_average() used for the AURC tables."""
    c = curves[curves["category"] != "clean"]
    keys = ["dataset", "model", "seed", "method"]
    per_cat = c.groupby(keys + ["category", "coverage"], as_index=False)["risk"].mean()
    return per_cat.groupby(keys + ["coverage"], as_index=False)["risk"].mean()


# ---------------------------------------------------------------- primitives
def lines_with_ci(df, x, y, rep, methods, ttl, path, xlabel=None, ylabel=None, logx=False,
                  markers=True):
    s = mean_and_ci(df, ["method", x], y, rep)
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    for m in _present(s["method"], methods):
        d = s[s["method"] == m].sort_values(x)
        mk = "o" if markers and d[x].nunique() <= 15 else None
        ax.plot(d[x], d["mean"], color=color(m), label=label(m), marker=mk, markersize=4, lw=1.6)
        if (d["ci"] > 0).any():
            ax.fill_between(d[x], d["mean"] - d["ci"], d["mean"] + d["ci"], color=color(m), alpha=0.2, lw=0)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(ttl)
    ax.grid(alpha=0.3)
    # legend outside the axes, so it can never cover a curve
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    _save(fig, path)


def grouped_bars(df, group_col, bar_col, value, err, groups, bars, colors, labels, ttl, path, ylabel):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    w = 0.8 / max(len(bars), 1)
    xs = np.arange(len(groups))
    for j, b in enumerate(bars):
        d = df[df[bar_col] == b].set_index(group_col).reindex(groups)
        ax.bar(xs + (j - (len(bars) - 1) / 2) * w, d[value].values, w,
               yerr=d[err].values if err in d else None, capsize=2, color=colors[j], label=labels[j],
               error_kw=dict(lw=1))
    ax.set_xticks(xs)
    ax.set_xticklabels(groups, rotation=0)
    ax.set_ylabel(ylabel)
    ax.set_title(ttl)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, path)


# ---------------------------------------------------------------- one function per figure family
def fig_risk_coverage(stage_dir, methods, title_suffix, datasets=None, models=None):
    """Risk-coverage curves, mean ± 95% CI over seeds, from curves_<ds>_<model>_seed<k>.csv."""
    stage_dir = Path(stage_dir)
    files = sorted(stage_dir.glob("curves_*_seed*.csv"))
    if not files:
        print(f"[figstyle] no curves_*.csv in {stage_dir}, skipped")
        return
    avg = category_average_curves(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    for ds in datasets or sorted(avg["dataset"].unique()):
        for model in models or _present(avg["model"].unique(), MODEL_ORDER):
            d = avg[(avg["dataset"] == ds) & (avg["model"] == model)]
            if d.empty:
                continue
            n = d["seed"].nunique()
            lines_with_ci(d, "coverage", "risk", "seed", methods,
                          f"{title(ds, model)}: {title_suffix} ({n} seeds)",
                          stage_dir / f"risk_coverage_{ds}_{model}.png", xlabel="coverage",
                          ylabel="selective risk", markers=False)


def fig_model_comparison(d_dir, datasets=None):
    d_dir = Path(d_dir)
    t = pd.read_csv(d_dir / "main_table.csv")
    for ds in datasets or sorted(t["dataset"].unique()):
        d = t[(t["dataset"] == ds) & (t["method"].isin(CORE))]
        models = _present(d["model"].unique(), MODEL_ORDER)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        w = 0.8 / len(models)
        xs = np.arange(len(CORE))
        for j, model in enumerate(models):
            dm = d[d["model"] == model].set_index("method").reindex(CORE)
            ax.bar(xs + (j - (len(models) - 1) / 2) * w, dm["naurc"], w, yerr=dm["naurc_ci95"], capsize=2,
                   color=MODEL_STYLE[model][0], label=MODEL_STYLE[model][1], error_kw=dict(lw=1))
        ax.set_xticks(xs)
        ax.set_xticklabels([label(m) for m in CORE])
        for tick, m in zip(ax.get_xticklabels(), CORE):
            tick.set_color(color(m))
        ax.set_ylabel("NAURC (lower is better)")
        ax.set_title(f"{DATASET_LABEL.get(ds, ds)}: NAURC, ResNet-18 vs CLIP features")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
        _save(fig, d_dir / f"model_comparison_{ds}.png")


def fig_by_category(d_dir, datasets=None, models=None):
    d_dir = Path(d_dir)
    cat = pd.read_csv(d_dir / "by_category.csv")
    groups = ["blur", "digital", "noise", "weather"]
    for ds in datasets or sorted(cat["dataset"].unique()):
        for model in models or _present(cat["model"].unique(), MODEL_ORDER):
            d = cat[(cat["dataset"] == ds) & (cat["model"] == model)]
            if d.empty:
                continue
            bars = _present(d["method"].unique(), CORE)
            grouped_bars(d, "category", "method", "aurc", "aurc_ci95", groups, bars,
                         [color(m) for m in bars], [label(m) for m in bars],
                         f"{title(ds, model)}: AURC per corruption category",
                         d_dir / f"by_category_{ds}_{model}.png", "AURC (lower is better)")


def fig_severity(d_dir, datasets=None, models=None):
    d_dir = Path(d_dir)
    sev = pd.read_csv(d_dir / "severity.csv")
    for ds in datasets or sorted(sev["dataset"].unique()):
        for model in models or _present(sev["model"].unique(), MODEL_ORDER):
            d = sev[(sev["dataset"] == ds) & (sev["model"] == model)]
            if d.empty:
                continue
            n = d["seed"].nunique()
            lines_with_ci(d, "severity", "aurc", "seed", CORE,
                          f"{title(ds, model)}: AURC vs severity ({n} seeds)",
                          d_dir / f"severity_{ds}_{model}.png", xlabel="corruption severity",
                          ylabel="AURC (lower is better)")


def fig_fit_size(d_dir, datasets=None, models=None):
    d_dir = Path(d_dir)
    fit = pd.read_csv(d_dir / "fit_size.csv")
    for ds in datasets or sorted(fit["dataset"].unique()):
        for model in models or _present(fit["model"].unique(), MODEL_ORDER):
            d = fit[(fit["dataset"] == ds) & (fit["model"] == model)]
            if d.empty:
                continue
            lines_with_ci(d, "n", "aurc", "repeat", CORE,
                          f"{title(ds, model)}: AURC vs number of fitting samples",
                          d_dir / f"fit_size_{ds}_{model}.png", xlabel="training samples used to fit the Gaussians",
                          ylabel="AURC (lower is better)", logx=True)


def fig_wrong_size(c_dir, datasets=None, models=None):
    c_dir = Path(c_dir)
    w = pd.read_csv(c_dir / "wrong_size.csv")
    for ds in datasets or sorted(w["dataset"].unique()):
        for model in models or _present(w["model"].unique(), MODEL_ORDER):
            d = w[(w["dataset"] == ds) & (w["model"] == model)]
            if d.empty:
                continue
            lines_with_ci(d, "n_wrong_used", "aurc", "repeat", CORE,
                          f"{title(ds, model)}: AURC vs wrong samples used",
                          c_dir / f"wrong_size_{ds}_{model}.png",
                          xlabel="wrong training samples used for the 'wrong' Gaussian (correct set fixed)",
                          ylabel="AURC (lower is better)", logx=True)


def fig_ablation(a_dir, datasets=None, models=None, order=ABLATION_ORDER):
    a_dir = Path(a_dir)
    t = pd.read_csv(a_dir / "ablation_table.csv")
    for ds in datasets or sorted(t["dataset"].unique()):
        for model in models or _present(t["model"].unique(), MODEL_ORDER):
            d = t[(t["dataset"] == ds) & (t["model"] == model)].set_index("method")
            if d.empty:
                continue
            ms = [m for m in order if m in d.index]
            d = d.loc[ms]
            ys = np.arange(len(ms))[::-1]
            fig, ax = plt.subplots(figsize=(6.5, 6.9))
            for yv, m in zip(ys, ms):
                ax.errorbar(d.loc[m, "aurc"], yv, xerr=d.loc[m, "aurc_ci95"], fmt="o", color=color(m),
                            capsize=3, markersize=6)
            ax.set_yticks(ys)
            ax.set_yticklabels([label(m) for m in ms])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))      # fixes the overlapping tick labels
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
            ax.set_xlabel("AURC (lower is better)")
            ax.set_title(f"{title(ds, model)}: AURC, mean ± 95% CI over seeds", fontsize=10)
            ax.grid(axis="x", alpha=0.3)
            _save(fig, a_dir / f"ablation_{ds}_{model}.png")
