"""Combine the per-setting result PNGs into the 11 report figures (2x2 grids with (a)-(d) labels).
Writes to report_figures/ in the project root (outside results/, so nothing re-reads them).
Usage: python scripts/plots/combine_report_figures.py [--results PATH] [--out PATH]


Layout for 2x2 grids: rows = dataset (CIFAR-10, CIFAR-100),
columns = feature extractor (ResNet-18, CLIP ViT-B/32).
Each panel gets a bold (a)/(b)/... letter in a white strip above it.
"""
import argparse
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser()
ap.add_argument("--results", default=None)
ap.add_argument("--out", default=str(ROOT / "report_figures"))
_args = ap.parse_args()
if _args.results:
    SRC = _args.results
else:
    from src.utils import result_dir
    SRC = str(result_dir("D").parent)
OUT = _args.out
os.makedirs(OUT, exist_ok=True)


def _font(size):
    for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/Library/Fonts/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"]:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    try:
        import matplotlib
        return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans-Bold.ttf"), size)
    except Exception:
        return ImageFont.load_default()


FONT = _font(34)
STRIP = 46
GAP = 20

def load(p):
    im = Image.open(os.path.join(SRC, p))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[-1])
        return bg
    return im.convert("RGB")

def labelled(im, letter):
    c = Image.new("RGB", (im.width, im.height + STRIP), "white")
    c.paste(im, (0, STRIP))
    ImageDraw.Draw(c).text((12, 6), f"({letter})", fill="black", font=FONT)
    return c

def grid(paths, cols, name):
    missing = [p for p in paths if not os.path.exists(os.path.join(SRC, p))]
    if missing:
        print(f"skipped {name}: missing {missing}")
        return
    ims = [labelled(load(p), chr(ord("a") + i)) for i, p in enumerate(paths)]
    rows = (len(ims) + cols - 1) // cols
    w = max(i.width for i in ims); h = max(i.height for i in ims)
    W = cols * w + (cols - 1) * GAP; H = rows * h + (rows - 1) * GAP
    S = Image.new("RGB", (W, H), "white")
    for k, im in enumerate(ims):
        r, c = divmod(k, cols)
        S.paste(im, (c * (w + GAP) + (w - im.width) // 2, r * (h + GAP)))
    tmp = os.path.join(OUT, name + ".tmp.png")
    S.save(tmp, dpi=(300, 300))
    os.replace(tmp, os.path.join(OUT, name + ".png"))
    print(name, S.size)

def four(folder, stem):
    return [f"{folder}/{stem}_cifar10_resnet18.png", f"{folder}/{stem}_cifar10_clip.png",
            f"{folder}/{stem}_cifar100_resnet18.png", f"{folder}/{stem}_cifar100_clip.png"]

grid(["E/risk_coverage_cifar10_resnet18.png", "E/risk_coverage_cifar10_clip.png"], 2,
     "fig01_E_headline_risk_coverage_cifar10")
grid(four("D", "risk_coverage"), 2, "fig02_D_risk_coverage_5seeds_both_datasets")
grid(four("D", "by_category"), 2, "fig03_D_robustness_corruption_category")
grid(four("D", "severity"), 2, "fig04_D_robustness_corruption_severity")
grid(four("D", "fit_size"), 2, "fig05_D_robustness_fitting_sample_size")
grid(["D/model_comparison_cifar10.png", "D/model_comparison_cifar100.png"], 2,
     "fig06_D_robustness_cnn_vs_vit_features")
grid(four("C", "reliability"), 2, "fig07_C_reliability_diagrams_temperature_scaling")
grid(four("C", "wrong_size"), 2, "fig08_C_diagnosis_wrong_set_size")
grid(four("C", "qq"), 2, "fig09_C_diagnosis_gaussian_qq_check")
grid(four("B", "risk_coverage"), 2, "fig10_B_logreg_selector_risk_coverage")
grid(four("A", "ablation"), 2, "fig11_A_ablation_augmentation_aurc")
