"""Shared evaluation code: load cached features, build mixed test sets, summarise over corruptions and seeds."""
import numpy as np
import pandas as pd
from scipy import stats

from src.data import CATEGORY_OF, DATASETS, EXTRA_CORRUPTIONS, get_split_indices
from src.features import feature_dir, load_npz, tag_for
from src.metrics import fit_temperature, summarize_scores
from src.utils import result_dir

MODELS = ["resnet18", "clip"]
METRICS = ["err", "aurc", "naurc", "sel_acc80"]
CORE = ["msp", "maxlogit", "mds", "dmds", "rlog"]   # the methods shown in most plots


def subset(d, idx):
    return {k: d[k][idx] for k in ("feats", "logits", "labels")}


class Ctx:
    """Everything cached for one (dataset, model, seed): train / val / test and the corrupted sets."""

    def __init__(self, dataset, model, seed, cfg):
        self.dataset, self.model, self.seed, self.cfg = dataset, model, seed, cfg
        self.K = DATASETS[dataset]["num_classes"]
        self.dir = feature_dir(dataset, tag_for(model, seed))
        self.train_idx, self.val_idx = get_split_indices(50000, seed, cfg["val_size"])
        allz = load_npz(self.dir / "trainall.npz")
        self.train = subset(allz, self.train_idx)
        self.val_clean = subset(allz, self.val_idx)
        self.test = load_npz(self.dir / "test.npz")
        self._val_mix = None
        self._T = None
        self._corr_cache = {}

    def corrupted(self, corruption, severity):
        key = (corruption, severity)
        if key not in self._corr_cache:
            path = self.dir / f"c_{corruption}_s{severity}.npz"
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} missing. Run: python scripts/E/02_extract_features.py "
                    f"--dataset {self.dataset} --model {self.model} --seed {self.seed} --severities {severity}")
            self._corr_cache[key] = load_npz(path)
        return self._corr_cache[key]

    def val_mix(self):
        """5000 held-out clean images + 5000 images from the 4 EXTRA corruptions (never used for testing)."""
        if self._val_mix is None:
            rng = np.random.RandomState(self.seed + 123)
            per = len(self.val_idx) // len(EXTRA_CORRUPTIONS)
            parts = [self.val_clean]
            for c in EXTRA_CORRUPTIONS:
                z = self.corrupted(c, 5)
                parts.append(subset(z, rng.choice(len(z["labels"]), per, replace=False)))
            self._val_mix = {k: np.concatenate([p[k] for p in parts]) for k in ("feats", "logits", "labels")}
        return self._val_mix

    def temperature(self):
        if self._T is None:
            v = self.val_mix()
            self._T = fit_temperature(v["logits"], v["labels"])
        return self._T

    def aug_train(self):
        path = self.dir / "aug_trainall.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Run scripts/A/01_extract_augmented.py first")
        z = load_npz(path)
        keep = np.isin(z["src_idx"], self.train_idx)   # only copies of images in the training split
        return {k: z[k][keep] for k in ("feats", "logits", "labels")}


def make_grid(cfg):
    n = cfg["eval"]["coverage_points"]
    return np.linspace(1 / n, 1.0, n)


def grid_index(grid, n):
    return np.clip(np.ceil(grid * n).astype(int) - 1, 0, n - 1)


def run_eval(ctx, ms, corruptions, severities, grid=None, keep=False, curve_sev=5):
    """Scores the clean test set and every corruption (each one mixed with the clean test set).
    Returns (rows dataframe, curves dataframe or None, kept per-sample scores or {})."""
    rows, curves, kept = [], [], {}
    t = ctx.test
    t_correct = t["logits"].argmax(1) == t["labels"]
    t_scores = ms.score(t["feats"], t["logits"])
    names = ms.names()
    base = dict(dataset=ctx.dataset, model=ctx.model, seed=ctx.seed)

    def record(corr, cat, sev, scores, correct):
        err = 1.0 - correct.mean()
        want = grid is not None and sev in (0, curve_sev)
        for m in names:
            a, nau, sel, curve = summarize_scores(scores[m], correct, grid=grid if want else None)
            rows.append(dict(base, method=m, corruption=corr, category=cat, severity=sev,
                             err=err, aurc=a, naurc=nau, sel_acc80=sel))
            if curve is not None:
                for cov, r in zip(grid, curve):
                    curves.append(dict(base, method=m, corruption=corr, category=cat, severity=sev,
                                       coverage=float(cov), risk=float(r)))
        if keep and corr != "clean":
            kept[(corr, sev)] = (scores, correct)

    record("clean", "clean", 0, t_scores, t_correct)
    for c in corruptions:
        for s in severities:
            z = ctx.corrupted(c, s)
            zs = ms.score(z["feats"], z["logits"])
            zc = z["logits"].argmax(1) == z["labels"]
            mixed = {m: np.concatenate([t_scores[m], zs[m]]) for m in names}
            record(c, CATEGORY_OF[c], s, mixed, np.concatenate([t_correct, zc]))
    return pd.DataFrame(rows), (pd.DataFrame(curves) if curves else None), kept


def category_average(rows, by=("dataset", "model", "seed", "method", "severity")):
    """Average over corruptions inside each category, then over the 4 categories (like the paper)."""
    by = list(by)
    df = rows[rows["corruption"] != "clean"]
    per_cat = df.groupby(by + ["category"], as_index=False)[METRICS].mean()
    return per_cat.groupby(by, as_index=False)[METRICS].mean()


def category_average_curves(curves, by=("dataset", "model", "seed", "method", "severity")):
    by = list(by)
    df = curves[curves["corruption"] != "clean"]
    per_cat = df.groupby(by + ["category", "coverage"], as_index=False)["risk"].mean()
    return per_cat.groupby(by + ["coverage"], as_index=False)["risk"].mean()


def mean_ci(df, group_cols, value_cols):
    """Mean, std and 95% t-confidence interval over the rows of each group (rows = seeds).
    CLIP is zero-shot, so its 'seeds' only change the train/val split. The column seeds_independent
    is False for those rows, so their tiny CIs are not read as real training variability."""
    out = []
    for key, g in df.groupby(group_cols):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        row["n"] = len(g)
        if "model" in row:
            row["seeds_independent"] = bool(row["model"] != "clip")
        for v in value_cols:
            x = g[v].dropna().values
            n = len(x)
            sd = x.std(ddof=1) if n > 1 else 0.0
            row[v] = x.mean() if n else np.nan
            row[v + "_std"] = sd
            row[v + "_ci95"] = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
        out.append(row)
    return pd.DataFrame(out)


def load_raw(stage, pattern="raw_*_seed*.csv"):
    files = sorted(result_dir(stage).glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files like results/{stage}/{pattern}. Run the earlier part first.")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def bootstrap(kept, names, grid=None, n_boot=200, seed=0):
    """Image-level bootstrap. Every mixed set is [clean test images, same images corrupted], so we draw
    the image numbers ONCE per round and use them in all 15 mixes. That keeps the real correlation between
    the mixes. Returns aurc (n_boot, n_methods) and curves (n_boot, n_methods, n_grid) or None."""
    rng = np.random.RandomState(seed)
    cats = {}
    for key in kept:
        cats.setdefault(CATEGORY_OF[key[0]], []).append(key)
    lengths = {len(v[1]) for v in kept.values()}
    assert len(lengths) == 1, "all mixed sets must have the same size"
    n = lengths.pop()
    assert n % 2 == 0, "a mixed set must be clean half + corrupted half"
    half = n // 2
    gi = grid_index(grid, n) if grid is not None else None
    aurc = np.zeros((n_boot, len(names)))
    curves = np.zeros((n_boot, len(names), len(grid))) if grid is not None else None
    for b in range(n_boot):
        img = rng.randint(0, half, half)
        idx = np.concatenate([img, img + half])      # same images in the clean part and the corrupted part
        cat_a, cat_c = [], []
        for keys in cats.values():
            a_list, c_list = [], []
            for key in keys:
                scores, correct = kept[key]
                wrong = ~correct[idx]
                a = np.zeros(len(names))
                cv = np.zeros((len(names), len(grid))) if grid is not None else None
                for j, m in enumerate(names):
                    order = np.argsort(-scores[m][idx], kind="stable")
                    risk = np.cumsum(wrong[order]) / np.arange(1, n + 1)
                    a[j] = risk.mean()
                    if cv is not None:
                        cv[j] = risk[gi]
                a_list.append(a)
                c_list.append(cv)
            cat_a.append(np.mean(a_list, 0))
            if grid is not None:
                cat_c.append(np.mean(c_list, 0))
        aurc[b] = np.mean(cat_a, 0)
        if grid is not None:
            curves[b] = np.mean(cat_c, 0)
    return aurc, curves


def ci_from_boot(arr):
    lo, hi = np.percentile(arr, [2.5, 97.5], axis=0)
    return lo, hi


def holm(pvals):
    """Holm correction for several p-values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj
