"""Builds the selector methods (MSP, MaxLogit, RLog, MDS, Delta-MDS, logistic regression, ...)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.scores import ClassGaussian, DeltaMDS, max_logit, msp, rlog

FEATS = ["msp_ts", "maxlogit", "dmds"]   # inputs of the logistic regression selector


def _signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))   # tames huge distance values before the regression


TRANSFORMS = {"mds": _signed_log, "dmds": _signed_log, "dmds_aug": _signed_log}


class MethodSet:
    """base methods: fn(feats, logits) -> scores. derived methods: fn(dict of base scores) -> scores."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.base = {}
        self.derived = {}
        self.info = {}
        self._val_cache = {}

    def names(self):
        return list(self.base) + list(self.derived)

    def score(self, feats, logits):
        out = {m: fn(feats, logits) for m, fn in self.base.items()}
        for m, fn in self.derived.items():
            out[m] = fn(out)
        return out

    def val_scores(self, name):
        # scores of a base method on the validation mix (used to fit the logistic regression)
        if name not in self._val_cache:
            v = self.ctx.val_mix()
            self._val_cache[name] = self.base[name](v["feats"], v["logits"])
        return self._val_cache[name]


def fit_stat_methods(feats, labels, correct, K, min_per_class=3):
    """Fits plain MDS (all samples, true labels) and Delta-MDS (correct vs wrong samples)."""
    mds = ClassGaussian(min_per_class).fit(feats, labels, K)
    dm = DeltaMDS(min_per_class).fit(feats, labels, correct, K)
    fns = {"mds": lambda f, l: mds.score(f), "dmds": lambda f, l: dm.score(f)}
    return fns, {"mds": mds, "dmds": dm}


def base_methods(ctx, cfg):
    ms = MethodSet(ctx)
    T = ctx.temperature()
    tr = ctx.train
    correct = tr["logits"].argmax(1) == tr["labels"]
    fns, models = fit_stat_methods(tr["feats"], tr["labels"], correct, ctx.K, cfg["scores"]["min_per_class"])
    ms.base["msp"] = lambda f, l: msp(l)
    ms.base["msp_ts"] = lambda f, l: msp(l, T)       # MSP after temperature scaling
    ms.base["maxlogit"] = lambda f, l: max_logit(l)
    ms.base["rlog"] = lambda f, l: rlog(l)
    ms.base.update(fns)
    ms.info["T"] = T
    ms.info["dmds_model"] = models["dmds"]
    return ms


def add_aug_dmds(ms, cfg):
    """Delta-MDS fit on train samples PLUS corrupted copies of them (more wrong examples)."""
    ctx = ms.ctx
    tr, au = ctx.train, ctx.aug_train()
    feats = np.concatenate([tr["feats"], au["feats"]])
    labels = np.concatenate([tr["labels"], au["labels"]])
    logits = np.concatenate([tr["logits"], au["logits"]])
    dm = DeltaMDS(cfg["scores"]["min_per_class"]).fit(feats, labels, logits.argmax(1) == labels, ctx.K)
    ms.base["dmds_aug"] = lambda f, l: dm.score(f)
    ms.info["dmds_aug_model"] = dm


def add_logreg(ms, name, feature_names):
    """Logistic regression that predicts 'the prediction is correct' from other scores.
    Fit on the validation mix only. The decision value is the selector score."""
    v = ms.ctx.val_mix()
    y = (v["logits"].argmax(1) == v["labels"]).astype(int)
    X = np.stack([TRANSFORMS.get(n, lambda x: x)(ms.val_scores(n)) for n in feature_names], 1)
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(scaler.transform(X), y)

    def fn(scores):
        Z = np.stack([TRANSFORMS.get(n, lambda x: x)(scores[n]) for n in feature_names], 1)
        return clf.decision_function(scaler.transform(Z))

    ms.derived[name] = fn
    ms.info[name] = dict(features=feature_names, coef=clf.coef_[0].tolist(), intercept=float(clf.intercept_[0]))


def lr_variants():
    """Full logistic regression, each input removed in turn, and the same with the augmented Delta-MDS."""
    v = {"logreg": FEATS,
         "logreg_no_msp": ["maxlogit", "dmds"],
         "logreg_no_maxlogit": ["msp_ts", "dmds"],
         "logreg_no_dmds": ["msp_ts", "maxlogit"]}
    for name, fs in list(v.items()):
        if "dmds" in fs:
            v[name.replace("logreg", "logreg_aug", 1)] = ["dmds_aug" if f == "dmds" else f for f in fs]
    return v
