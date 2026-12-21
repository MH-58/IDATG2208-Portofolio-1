"""Plot helpers. Every plot is saved to a file."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from src.metrics import ece, reliability_bins

NAMES = {"msp": "MSP", "msp_ts": "MSP (temp. scaled)", "maxlogit": "MaxLogit", "rlog": "RLog",
         "mds": "MDS", "dmds": "Δ-MDS", "dmds_aug": "Δ-MDS (aug)", "logreg": "LogReg",
         "logreg_no_msp": "LogReg − MSP", "logreg_no_maxlogit": "LogReg − MaxLogit",
         "logreg_no_dmds": "LogReg − Δ-MDS", "logreg_aug": "LogReg (aug)",
         "logreg_aug_no_msp": "LogReg (aug) − MSP", "logreg_aug_no_maxlogit": "LogReg (aug) − MaxLogit"}


def pretty(n):
    return NAMES.get(n, str(n))


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_lines(df, x, y, hue, title, path, xlabel=None, ylabel=None, logx=False, hue_order=None):
    """One line per hue value. If several rows share the same x (seeds, repeats) it draws mean and 95% CI."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for h in (hue_order or sorted(df[hue].unique())):
        d = df[df[hue] == h]
        if d.empty:
            continue
        xs = np.array(sorted(d[x].unique()))
        g = d.groupby(x)[y]
        mean = g.mean().loc[xs].values
        n = g.count().loc[xs].values
        sd = g.std(ddof=1).fillna(0).loc[xs].values
        ci = np.where(n > 1, stats.t.ppf(0.975, np.maximum(n - 1, 1)) * sd / np.sqrt(np.maximum(n, 1)), 0.0)
        ax.plot(xs, mean, label=pretty(h), marker="o" if len(xs) <= 10 else None, markersize=4)
        ax.fill_between(xs, mean - ci, mean + ci, alpha=0.2)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_curve_bands(grid, curves, title, path):
    """curves: {name: (y, lo, hi)}. Used for risk-coverage curves with bootstrap bands."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, (y, lo, hi) in curves.items():
        ax.plot(grid, y, label=pretty(name))
        ax.fill_between(grid, lo, hi, alpha=0.2)
    ax.set_xlabel("coverage")
    ax.set_ylabel("selective risk")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_bars(df, x, y, hue, title, path, ylabel=None):
    """Grouped bars with error bars. df needs the column y + '_ci95'. hue can be None."""
    xs = list(dict.fromkeys(df[x]))
    hs = list(dict.fromkeys(df[hue])) if hue else [None]
    w = 0.8 / len(hs)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for j, h in enumerate(hs):
        d = (df if h is None else df[df[hue] == h]).set_index(x).reindex(xs)
        ax.bar(np.arange(len(xs)) + j * w, d[y].values, w, yerr=d[y + "_ci95"].values,
               label=None if h is None else pretty(h), capsize=2)
    ax.set_xticks(np.arange(len(xs)) + w * (len(hs) - 1) / 2)
    ax.set_xticklabels([pretty(v) for v in xs], rotation=30, ha="right")
    ax.set_ylabel(ylabel or y)
    ax.set_title(title)
    if hue:
        ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    _save(fig, path)


def plot_points(df, label, value, title, path):
    """Dot plot with 95% CI whiskers, one row per label. df needs the column value + '_ci95'."""
    d = df.reset_index(drop=True)
    ypos = np.arange(len(d))[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(d) + 1.5))
    ax.errorbar(d[value], ypos, xerr=d[value + "_ci95"], fmt="o", capsize=3)
    ax.set_yticks(ypos)
    ax.set_yticklabels([pretty(v) for v in d[label]])
    ax.set_xlabel(value)
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="x")
    _save(fig, path)


def plot_reliability(panels, path, n_bins=15, min_count=30):
    """panels: list of (title, confidence, correct). Bars = accuracy per confidence bin.
    Bins with fewer than min_count samples are hidden. The grey bars show the share of samples per bin.
    The ECE in the title uses all bins."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.4), squeeze=False)
    for ax, (title, conf, correct) in zip(axes[0], panels):
        centers, acc, cnt = reliability_bins(conf, correct, n_bins)
        ok = cnt >= min_count
        ax.bar(centers[ok], acc[ok], width=1 / n_bins, edgecolor="k", alpha=0.7)
        ax.plot([0, 1], [0, 1], "r--")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("confidence")
        ax.set_ylabel("accuracy")
        note = f"\n({int((~ok & (cnt > 0)).sum())} bins with < {min_count} samples hidden)" if (~ok & (cnt > 0)).any() else ""
        ax.set_title(f"{title}\nECE = {ece(conf, correct, n_bins):.3f}{note}", fontsize=9)
        ax2 = ax.twinx()
        ax2.bar(centers, cnt / max(cnt.sum(), 1), width=1 / n_bins, color="grey", alpha=0.25)
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("share of samples", fontsize=8)
    _save(fig, path)


