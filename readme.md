# IDATG2208 Machine Learning portfolio project 1
NTNU Autumn 2026

Reproduction of "Know When to Abstain: Optimal Selective Classification with Likelihood Ratios" (ICLR 2026) on CIFAR-10/100 and CIFAR-10-C/100-C, with ResNet-18 and zero-shot CLIP ViT-B/32.

- **Dataset 1:** CIFAR-10, tested on clean images mixed with CIFAR-10-C (severity 5 unless stated otherwise).
- **Dataset 2:** CIFAR-100 with CIFAR-100-C, tested the same way.
- **Features:** ResNet-18 trained from scratch (CNN), and CLIP ViT-B/32 zero-shot (ViT).

## One-command run

```bash
bash run-all.sh
```

`run-all.sh` downloads the corruption data and then runs stages E, D, C, B and A in order. All seeds (0-4) are set in `configs/default.yaml`.
The compute time is sadly inaccurate because of disconnections, redos and loss of some progress.

Install the requirements first if they are missing:

```bash
pip install -q -r requirements.txt
```

To run a single stage: `bash run-stage.sh E` (or D, C, B, A).

## Files and folders

```
idatg2208-project
├── configs/
│   └── default.yaml        seeds, epochs, paths, settings
|
├── results/                tables, diagrams, compute_log.csv, compute_report.csv
├── report_figures/         figures merged together
|
├── scripts/
│   ├── E/                  train ResNet-18, extract features, main evaluation (CIFAR-10)
│   ├── D/                  5 seeds on both datasets, robustness sweeps
│   ├── C/                  calibration (ECE), diagnosis of the likely failure
│   ├── B/                  logistic-regression selector
│   └── A/                  augmentation, ablations, significance tests
|
├── src/
│   ├── data.py             CIFAR and CIFAR-C loading, train/val split
│   ├── models.py           CIFAR ResNet-18 and CLIP wrapper
│   ├── features.py         feature and logit extraction, caching
│   ├── scores.py           MSP, MaxLogit, RLog, MDS, Delta-MDS
│   ├── methods.py          builds all selectors, logistic regression
│   ├── metrics.py          AURC, NAURC, ECE, temperature scaling
│   ├── evaluation.py       mixed test sets, bootstrap, averaging over seeds
│   ├── pipeline.py         selectors used in stage A
│   ├── plotting.py         plot helpers
│   └── utils.py            config, seeding, compute log
|
├── make_compute_report.py  summarizes the compute log
├── run-all.sh
├── run-stage.sh
├── setup_data.sh           sets up data by downloading CIFAR-10-C and CIFAR-100-C
├── requirements.txt
└── README.md
```
Note: The compute log is inaccurate because of redo's, disconnections, and loss/overwritten progress. 

Large files (checkpoints, cached features, downloads) are written to `artifacts/`

## Data sources

- CIFAR-10 / CIFAR-100: https://www.cs.toronto.edu/~kriz/cifar.html
- CIFAR-10-C: https://zenodo.org/records/2535967
- CIFAR-100-C: https://zenodo.org/records/3555552
- Official code of the paper: https://github.com/clear-nus/sc-likelihood-ratios

