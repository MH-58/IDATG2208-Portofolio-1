#!/usr/bin/env bash
# Run ONE stage of the pipeline:   bash run-stage.sh <stage>
#
#   data     download and unpack CIFAR-10-C / CIFAR-100-C
#   E        train ResNet-18, cache features, headline reproduction on CIFAR-10
#   D        5 seeds on both datasets + robustness (corruption type, severity, fit size)
#   C        calibration (reliability diagrams, ECE, temperature scaling) + failure diagnosis
#   B        logistic-regression selector
#   A        augmented 'wrong' set, ablations, significance tests
#   figures  redraw figures, combine report figures, rebuild the compute report
#
# Stages depend on the ones before them (data -> E -> D -> C -> B -> A -> figures).
# Every step skips work that is already saved, so a stage can be rerun safely.
# Datasets and seeds can be overridden, e.g.:  SEEDS="0 1" bash run-stage.sh E
set -euo pipefail
cd "$(dirname "$0")"
DATASETS="${DATASETS:-cifar10 cifar100}"
SEEDS="${SEEDS:-0 1 2 3 4}"

usage() { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
[ $# -eq 1 ] || usage

case "$1" in
  data)
    bash setup_data.sh
    ;;
  E)
    for ds in $DATASETS; do for s in $SEEDS; do
      python scripts/E/01_train_resnet.py --dataset "$ds" --seed "$s"
    done; done
    for ds in $DATASETS; do
      for s in $SEEDS; do
        python scripts/E/02_extract_features.py --dataset "$ds" --model resnet18 --seed "$s" --severities 1 2 3 4 5
      done
      # CLIP ViT-B/32 is zero-shot: one feature set, shared by all seeds
      python scripts/E/02_extract_features.py --dataset "$ds" --model clip --seed 0 --severities 1 2 3 4 5
    done
    python scripts/E/03_evaluate.py --dataset cifar10 --seed 0
    ;;
  D)
    python scripts/D/01_multiseed.py
    python scripts/D/02_robustness.py
    ;;
  C)
    python scripts/C/01_calibration.py
    python scripts/C/02_diagnosis.py
    ;;
  B)
    python scripts/B/01_logreg_selector.py
    ;;
  A)
    for ds in $DATASETS; do
      for s in $SEEDS; do python scripts/A/01_extract_augmented.py --dataset "$ds" --model resnet18 --seed "$s"; done
      python scripts/A/01_extract_augmented.py --dataset "$ds" --model clip --seed 0
    done
    python scripts/A/02_ablations.py
    python scripts/A/03_significance.py
    python scripts/A/04_extra_pairs.py
    ;;
  figures)
    python scripts/plots/replot_all.py
    python scripts/plots/combine_report_figures.py
    python scripts/tools/make_compute_report.py
    ;;
  *)
    echo "unknown stage: $1"; echo; usage
    ;;
esac
echo "== stage $1 done =="
