"""Builds the full set of selectors used in stage A."""
from src.methods import add_aug_dmds, add_logreg, base_methods, lr_variants


def build_all(ctx, cfg):
    ms = base_methods(ctx, cfg)
    add_aug_dmds(ms, cfg)            # must come before the logistic regressions that use dmds_aug
    for name, feats in lr_variants().items():
        add_logreg(ms, name, feats)
    return ms
