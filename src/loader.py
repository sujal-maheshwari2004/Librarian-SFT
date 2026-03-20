# Load base GPT checkpoint + apply lora / full / bitfit from config

"""
Loader

Loads the base GPT checkpoint and applies the finetuning method
specified in the config:

    lora   - injects LoRA adapters, freezes base weights
    bitfit - freezes everything except bias parameters
    full   - unfreezes all parameters

Returns the model ready for training.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import torch
import torch.nn as nn

# ── Import base project model + LoRA ────────────────────────
# Adjust this path if your base project is located elsewhere.
# The base project root must be on sys.path.
try:
    from src.model.gpt import GPT
    from src.model.lora import inject_lora, enable_bitfit, print_trainable_parameters
    from configs.model_config import ModelConfig
except ImportError as e:
    raise ImportError(
        "Could not import base project modules.\n"
        "Make sure Librarian-base-v1 root is on sys.path.\n"
        f"Original error: {e}"
    )

from src.config import FTConfig


def _load_model_config(path: str) -> ModelConfig:
    with open(path) as f:
        data = json.load(f)
    return ModelConfig(**data)


def load_base_model(cfg: FTConfig, device: str) -> nn.Module:
    """
    1. Build GPT from model_config JSON
    2. Load pretrained weights from base_checkpoint
    3. Apply finetune method (lora / bitfit / full)
    4. Move to device and return
    """

    # ── build model ──────────────────────────────────────────
    model_cfg = _load_model_config(cfg.model_config)
    model     = GPT(model_cfg)

    # ── load pretrained weights ──────────────────────────────
    ckpt_path = Path(cfg.base_checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu")

    # checkpoints from base project are saved as {"model": state_dict, ...}
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)

    print(f"Loaded base weights from: {ckpt_path}")

    # ── apply finetune method ────────────────────────────────
    method = cfg.method

    if method == "lora":
        model = inject_lora(
            model,
            rank    = cfg.lora.rank,
            alpha   = cfg.lora.alpha,
            dropout = cfg.lora.dropout,
        )
        print(f"LoRA injected (rank={cfg.lora.rank}, alpha={cfg.lora.alpha})")

    elif method == "bitfit":
        model = enable_bitfit(model)
        print("BitFit enabled (bias params only)")

    elif method == "full":
        for param in model.parameters():
            param.requires_grad = True
        print("Full finetune (all parameters trainable)")

    else:
        raise ValueError(f"Unknown method: {method!r}. Use lora | bitfit | full.")

    print_trainable_parameters(model)

    return model.to(device)