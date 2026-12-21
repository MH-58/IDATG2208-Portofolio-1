"""Safe CSV writing for files that several runs add rows to.

The old scripts used append_csv() for logs such as temperatures.csv, logreg_coefs.csv and
train_log.csv. Re-running a stage with --force then added a SECOND row for the same
(dataset, model, seed), and every later table silently averaged the duplicates.
upsert_rows() replaces the rows with the same key instead, and writes atomically
(a Colab disconnect in the middle of a write cannot leave a broken CSV).
"""
from pathlib import Path

import pandas as pd


def _atomic_write(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def upsert_rows(path, rows, keys):
    """Insert `rows` (dict or list of dicts or DataFrame) into the CSV at `path`.
    Existing rows with the same values in `keys` are replaced, all other rows are kept."""
    path = Path(path)
    if isinstance(rows, dict):
        rows = [rows]
    new = pd.DataFrame(rows)
    if new.empty:
        return
    if path.exists():
        old = pd.read_csv(path)
        if all(k in old.columns for k in keys):
            key = lambda d: d[keys].astype(str).agg("|".join, axis=1)
            old = old[~key(old).isin(set(key(new)))]
        df = pd.concat([old, new], ignore_index=True)
    else:
        df = new
    _atomic_write(df, path)


def write_csv(df, path):
    """Atomic replacement of a whole CSV."""
    _atomic_write(df, path)
