"""
Checkpoint

Saving strategy depends on finetune method:

  lora   - saves only LoRA adapter parameters (small delta file)
  bitfit - saves only bias parameters
  full   - saves complete model state dict

All checkpoints include metadata (step, val_loss, method, run_name)
so they are self-describing and can be loaded without the config.

Loading merges adapter weights back into a base model.
"""

import torch
import torch.nn as nn
from pathlib import Path
from src.config import FTConfig


# ── Save ─────────────────────────────────────────────────────

def save_checkpoint(
    model:     nn.Module,
    optimizer: torch.optim.Optimizer,
    step:      int,
    val_loss:  float,
    cfg:       FTConfig,
    tag:       str = "",
) -> Path:
    """
    Save checkpoint to runs/<n>/checkpoints/<method>/<tag>.pt

    For lora/bitfit only the trainable parameters are saved.
    For full the complete state dict is saved.
    """
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    filename = f"step_{step:06d}.pt" if not tag else f"{tag}.pt"
    path     = cfg.checkpoint_dir / filename

    if cfg.method in ("lora", "bitfit"):
        # save only trainable (adapter) params
        adapter_state = {
            k: v.detach().cpu()
            for k, v in model.named_parameters()
            if v.requires_grad
        }
        payload = {
            "adapter":   adapter_state,
            "optimizer": optimizer.state_dict(),
            "step":      step,
            "val_loss":  val_loss,
            "method":    cfg.method,
            "run_name":  cfg.name,
        }
    else:
        # full — save entire model
        payload = {
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step":      step,
            "val_loss":  val_loss,
            "method":    cfg.method,
            "run_name":  cfg.name,
        }

    torch.save(payload, path)
    return path


def save_best(
    model:     nn.Module,
    optimizer: torch.optim.Optimizer,
    step:      int,
    val_loss:  float,
    cfg:       FTConfig,
) -> Path:
    return save_checkpoint(model, optimizer, step, val_loss, cfg, tag="best")


# ── Load ─────────────────────────────────────────────────────

def load_checkpoint(
    model:     nn.Module,
    optimizer: torch.optim.Optimizer | None,
    path:      str | Path,
    cfg:       FTConfig,
) -> int:
    """
    Load a checkpoint back into model (and optionally optimizer).
    Returns the step the checkpoint was saved at.

    For lora/bitfit checkpoints only the adapter weights are
    restored — base weights remain frozen as they were.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(str(path), map_location="cpu")

    if cfg.method in ("lora", "bitfit"):
        adapter_state = ckpt["adapter"]
        current = dict(model.named_parameters())

        for k, v in adapter_state.items():
            if k in current:
                current[k].data.copy_(v)
            else:
                print(f"  WARNING: adapter key {k!r} not found in model, skipping.")
    else:
        model.load_state_dict(ckpt["model"])

    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])

    step = ckpt.get("step", 0)
    print(f"Loaded checkpoint from step {step}  ({path.name})")
    return step