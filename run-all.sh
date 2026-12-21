#!/usr/bin/env bash
# Reproduces every result, table and figure with one command:   bash run-all.sh
set -euo pipefail
cd "$(dirname "$0")"
DATASETS="cifar10 cifar100"
SEEDS="0 1 2 3 4"

echo "== data: CIFAR-10-C / CIFAR-100-C (clean CIFAR is downloaded on first use) =="
bash setup_data.sh

echo "== E: train ResNet-18 =="
for ds in $DATASETS; do for s in $SEEDS; do
  python scripts/E/01_train_resnet.py --dataset "$ds" --seed "$s"
done; done

echo "== E: cache features (clean + CIFAR-C severities 1-5) =="
for ds in $DATASETS; do
  for s in $SEEDS; do
    python scripts/E/02_extract_features.py --dataset "$ds" --model resnet18 --seed "$s" --severities 1 2 3 4 5
  done
  python scripts/E/02_extract_features.py --dataset "$ds" --model clip --seed 0 --severities 1 2 3 4 5
done

echo "== E: headline reproduction on CIFAR-10 =="
python scripts/E/03_evaluate.py --dataset cifar10 --seed 0

echo "== D: 5 seeds on both datasets; robustness =="
python scripts/D/01_multiseed.py
python scripts/D/02_robustness.py

echo "== C: calibration and failure diagnosis =="
python scripts/C/01_calibration.py
python scripts/C/02_diagnosis.py

echo "== B: logistic-regression selector =="
python scripts/B/01_logreg_selector.py

echo "== A: augmented 'wrong' set, ablations, significance tests =="
for ds in $DATASETS; do
  for s in $SEEDS; do python scripts/A/01_extract_augmented.py --dataset "$ds" --model resnet18 --seed "$s"; done
  python scripts/A/01_extract_augmented.py --dataset "$ds" --model clip --seed 0
done
python scripts/A/02_ablations.py
python scripts/A/03_significance.py
python scripts/A/04_extra_pairs.py

echo "== figures and compute report =="
python scripts/plots/replot_all.py
python scripts/plots/combine_report_figures.py
python scripts/tools/make_compute_report.py
echo "done: results/, report_figures/, results/compute_report.csv"
