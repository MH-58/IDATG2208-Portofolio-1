"""Risk-coverage metrics, calibration (ECE) and temperature scaling."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax


def _order(scores, seed=0):
    # best score first. Ties are broken randomly so array order can not help a method.
    tie = np.random.RandomState(seed).rand(len(scores))
    return np.lexsort((tie, -scores))


def oracle_aurc(correct):
    correct = np.asarray(correct, dtype=bool)
    # best possible ranking: all correct samples first, then all wrong ones
    n = len(correct)
    k = np.arange(1, n + 1)
    return (np.maximum(0, k - correct.sum()) / k).mean()


def summarize_scores(scores, correct, grid=None, coverage=0.8):
    """One sort gives everything: (aurc, naurc, selective accuracy at `coverage`, risk on grid)."""
    correct = np.asarray(correct, dtype=bool)
    order = _order(scores)
    errs = (~correct[order]).astype(np.float64)
    n = len(errs)
    risk = np.cumsum(errs) / np.arange(1, n + 1)          # selective risk at each coverage k/n
    a = float(risk.mean())                                 # AURC
    a_star = float(oracle_aurc(correct))
    r = float(errs.mean())                                 # error rate of the classifier
    nau = (a - a_star) / (r - a_star) if r - a_star > 1e-12 else float("nan")
    keep = max(1, int(round(coverage * n)))
    sel_acc = float(1.0 - errs[:keep].mean())
    curve = None
    if grid is not None:
        curve = risk[np.clip(np.ceil(grid * n).astype(int) - 1, 0, n - 1)]
    return a, nau, sel_acc, curve


def aurc(scores, correct):
    return summarize_scores(scores, correct)[0]


def naurc(scores, correct):
    return summarize_scores(scores, correct)[1]


def selective_accuracy(scores, correct, coverage=0.8):
    return summarize_scores(scores, correct, coverage=coverage)[2]


def risk_coverage(scores, correct):
    order = _order(scores)
    errs = (~correct[order]).astype(np.float64)
    n = len(errs)
    return np.arange(1, n + 1) / n, np.cumsum(errs) / np.arange(1, n + 1)


def aurc_fast(scores, correct):
    # used inside bootstrap loops. Resampled data is already in random order, so plain argsort is fine.
    correct = np.asarray(correct, dtype=bool)
    order = np.argsort(-scores, kind="stable")
    errs = (~correct[order]).astype(np.float64)
    return float((np.cumsum(errs) / np.arange(1, len(errs) + 1)).mean())


def reliability_bins(conf, correct, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    centers = (edges[:-1] + edges[1:]) / 2
    acc = np.full(n_bins, np.nan)
    cnt = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        m = idx == b
        cnt[b] = m.sum()
        if cnt[b] > 0:
            acc[b] = correct[m].mean()
    return centers, acc, cnt


def ece(conf, correct, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def fit_temperature(logits, labels):
    """Finds T that minimises the NLL of softmax(logits / T)."""
    logits = logits.astype(np.float64)

    def nll(log_t):
        lp = log_softmax(logits / np.exp(log_t), axis=1)
        return -lp[np.arange(len(labels)), labels].mean()

    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))
