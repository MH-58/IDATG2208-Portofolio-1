"""Selector scores: MSP, MaxLogit, RLog, Mahalanobis (MDS) and Delta-MDS."""
import numpy as np
import torch
from scipy.special import softmax
from sklearn.covariance import LedoitWolf

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def msp(logits, T=1.0):
    return softmax(logits.astype(np.float64) / T, axis=1).max(1)


def max_logit(logits):
    return logits.max(1).astype(np.float64)


def rlog(logits):
    # top logit minus second logit
    top2 = np.partition(logits.astype(np.float64), -2, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0]


class ClassGaussian:
    """One mean per class plus ONE shared covariance (like the Mahalanobis score).
    score(x) = - smallest squared Mahalanobis distance to any class mean."""

    def __init__(self, min_per_class=3):
        self.min_per_class = min_per_class

    def fit(self, feats, labels, num_classes):
        x = feats.astype(np.float64)
        if len(x) < 2:
            raise ValueError("need at least 2 samples to fit a Gaussian")
        self.center_np = x.mean(0)
        x = x - self.center_np                       # work in centred space, it is more stable
        counts = np.bincount(labels, minlength=num_classes)
        means = np.zeros((num_classes, x.shape[1]))  # 0 = the global mean (after centring)
        for k in range(num_classes):
            if counts[k] >= self.min_per_class:      # classes with too few samples fall back to the global mean
                means[k] = x[labels == k].mean(0)
        resid = x - means[labels]
        lw = LedoitWolf(assume_centered=True).fit(resid)   # shrinkage keeps it invertible when n is small
        self.means_np = means
        self.shrinkage = float(lw.shrinkage_)
        self.counts = counts
        self.n = len(x)
        self.center = torch.as_tensor(self.center_np, device=DEV)
        self.means = torch.as_tensor(means, device=DEV)
        self.precision = torch.as_tensor(lw.precision_, dtype=torch.float64, device=DEV)
        self.mp = ((self.means @ self.precision) * self.means).sum(1)
        return self

    @torch.no_grad()
    def sq_dists(self, feats):
        """(N, K) squared Mahalanobis distances. Uses z'Pz - 2 z'Pm + m'Pm so it is one matmul."""
        z = torch.as_tensor(np.asarray(feats), dtype=torch.float64, device=DEV) - self.center
        zp = z @ self.precision
        d = (zp * z).sum(1, keepdim=True) - 2 * (zp @ self.means.T) + self.mp[None, :]
        return d.cpu().numpy()

    def score(self, feats):
        return -self.sq_dists(feats).min(1)

    def residuals(self, feats, labels):
        return feats.astype(np.float64) - self.center_np - self.means_np[labels]


class DeltaMDS:
    """Two Gaussians: one fit on correctly classified samples, one on wrongly classified ones.
    score = (closeness to the correct region) - (closeness to the wrong region)."""

    def __init__(self, min_per_class=3):
        self.min_per_class = min_per_class

    def fit(self, feats, labels, correct, num_classes):
        self.n_correct = int(correct.sum())
        self.n_wrong = int((~correct).sum())
        if self.n_wrong < 2:
            raise ValueError(f"only {self.n_wrong} wrongly classified samples, cannot fit the 'wrong' Gaussian")
        self.good = ClassGaussian(self.min_per_class).fit(feats[correct], labels[correct], num_classes)
        self.bad = ClassGaussian(self.min_per_class).fit(feats[~correct], labels[~correct], num_classes)
        return self

    def score(self, feats):
        return self.good.score(feats) - self.bad.score(feats)
