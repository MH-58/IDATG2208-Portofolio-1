"""Redraw every figure that is made from a CSV, in one consistent style (src/figstyle.py).
Takes seconds and needs no GPU: it only reads the CSVs in results/.

Figures that are NOT redrawn here (they need features/logits, not CSVs):
  E/risk_coverage_*.png      bootstrap bands, made by scripts/E/03_evaluate.py (colours already match)
  C/reliability_*.png        made by scripts/C/01_calibration.py
  C/qq_*.png                 made by scripts/C/02_diagnosis.py

Usage: python scripts/plots/replot_all.py [--results PATH]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import figstyle as fs


def default_results():
    from src.utils import result_dir
    return result_dir("D").parent


def run(results):
    results = Path(results)
    jobs = [
        ("D risk-coverage", lambda: fs.fig_risk_coverage(results / "D", fs.CORE, "mean ± 95% CI over seeds")),
        ("D model comparison", lambda: fs.fig_model_comparison(results / "D")),
        ("D corruption category", lambda: fs.fig_by_category(results / "D")),
        ("D severity", lambda: fs.fig_severity(results / "D")),
        ("D fit size", lambda: fs.fig_fit_size(results / "D")),
        ("C wrong-set size", lambda: fs.fig_wrong_size(results / "C")),
        ("B logistic regression", lambda: fs.fig_risk_coverage(results / "B", fs.B_METHODS,
                                                              "logistic regression selector")),
        ("A ablation", lambda: fs.fig_ablation(results / "A")),
    ]
    for name, job in jobs:
        try:
            job()
            print("redrawn:", name)
        except FileNotFoundError as e:
            print(f"skipped {name}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None, help="results folder (default: the project's results/)")
    args = ap.parse_args()
    run(args.results or default_results())


if __name__ == "__main__":
    main()
