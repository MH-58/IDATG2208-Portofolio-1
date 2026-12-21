"""Rebuild results/compute_report.csv (GPU type and hours per script) from results/compute_log.csv.
Runs that took under 1 second are skips ('already exists') and are not counted as runs.
Same format as the existing compute_report.csv.
Usage: python scripts/tools/make_compute_report.py [--results PATH]"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None)
    args = ap.parse_args()
    if args.results:
        results = Path(args.results)
    else:
        from src.utils import result_dir
        results = result_dir("D").parent
    log = pd.read_csv(results / "compute_log.csv")
    log["device"] = log["gpu"].map(lambda g: "CPU" if str(g).lower() == "cpu" else "GPU")
    log = log[log["seconds"] >= 1]
    rep = (log.groupby(["device", "gpu", "script"])
              .agg(runs=("seconds", "size"), hours=("seconds", lambda s: round(s.sum() / 3600, 3)))
              .reset_index())
    tmp = results / "compute_report.csv.tmp"
    rep.to_csv(tmp, index=False)
    tmp.replace(results / "compute_report.csv")
    print(rep.to_string(index=False))
    tot = log.groupby(["device", "gpu"])["seconds"].sum() / 3600
    print("\nTotal hours (every run, including reruns):")
    print(tot.round(2).to_string())


if __name__ == "__main__":
    main()
