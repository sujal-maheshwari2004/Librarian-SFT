# AdamW over trainable params only, respects method

"""
Optimizer

Builds AdamW over trainable parameters only.
Applies weight decay to 2D+ params (weights), not to
1D params (biases, norms) — same split as base project.
"""

import torch
import torch.nn as nn
from src.config import TrainingConfig


def build_optimizer(model: nn.Module, cfg: TrainingConfig) -> torch.optim.Optimizer:
    """
    Separate trainable params into:
      - decay group   : weight matrices (ndim >= 2)
      - no_decay group: biases, norm weights (ndim < 2)

    Only includes parameters where requires_grad=True,
    so LoRA/BitFit frozen params are automatically excluded.
    """
    decay    = []
    no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay.append(param)
        else:
            no_decay.append(param)

    trainable = len(decay) + len(no_decay)
    if trainable == 0:
        raise RuntimeError(
            "No trainable parameters found. "
            "Check your finetune method config."
        )

    print(f"  Optimizer: {len(decay)} decay params, {len(no_decay)} no-decay params")

    optim_groups = [
        {"params": decay,    "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]

    return torch.optim.AdamW(
        optim_groups,
        lr     = cfg.lr,
        betas  = (0.9, 0.95),
        eps    = 1e-8,
    )