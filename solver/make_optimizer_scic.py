"""Optimiser factory for SCIC."""

import torch

def make_optimizer_scic(cfg, model):
    """SCIC single-stage optimiser.

    Trains:  ViT backbone, Consistent Predictor, Rectifier, BNNeck.
    Frozen:  ConsistentMemory (EMA-only, no gradients).
    """
    params = []
    base_lr = cfg.SOLVER.BASE_LR
    wd = cfg.SOLVER.WEIGHT_DECAY

    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        if key.startswith("consistent_memory"):
            value.requires_grad_(False)
            continue

        lr = base_lr
        weight_decay = wd
        if "bias" in key:
            weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS

        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

    return getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params)
