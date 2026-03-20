"""
scripts/train.py  —  Stage 3

Usage:
    uv run scripts/train.py --config configs/qa_lora.json
    uv run scripts/train.py --config configs/qa_lora.json --resume runs/Librarian-QA-v1/checkpoints/lora/step_002000.pt
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── also add base project to path so GPT + LoRA can be imported ──
import json
_here = Path(__file__).resolve().parent.parent
_base_cfg_hint = _here / "configs" / "qa_lora.json"
if _base_cfg_hint.exists():
    with open(_base_cfg_hint) as _f:
        _base_root = Path(json.load(_f).get("base_checkpoint", "")).parent.parent.parent
    if _base_root.exists():
        sys.path.insert(0, str(_base_root))

import argparse
import os
import time
import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.loader import load_base_model
from src.data.dataset import FinetuneDataset
from src.training.trainer import Trainer
from src.training.checkpoint import load_checkpoint
from src.utils.logging import StageLogger


def main():
    parser = argparse.ArgumentParser(description="Stage 3 - Finetune")
    parser.add_argument("--config",  required=True, help="Path to task config JSON")
    parser.add_argument("--resume",  default=None,  help="Path to checkpoint to resume from")
    args = parser.parse_args()

    cfg    = load_config(args.config)
    run_id = int(os.environ.get("RUN_ID", 0)) or int(time.time())

    cfg.make_dirs()

    # ── add base project root to path ────────────────────────
    base_root = Path(cfg.base_checkpoint).resolve().parent.parent.parent
    if str(base_root) not in sys.path:
        sys.path.insert(0, str(base_root))

    device = cfg.training.device
    if device == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA not available, falling back to CPU")
        device = "cpu"

    log = StageLogger(run_name=cfg.name, run_id=run_id)

    # ── model ────────────────────────────────────────────────
    model = load_base_model(cfg, device)

    # ── datasets ─────────────────────────────────────────────
    import json as _json
    with open(cfg.model_config) as f:
        seq_len = _json.load(f).get("max_seq_len", 512)

    train_ds = FinetuneDataset(cfg.data_dir, cfg.dataset.split_train, seq_len)
    val_ds   = FinetuneDataset(cfg.data_dir, cfg.dataset.split_val,   seq_len)

    print(f"Train examples: {len(train_ds):,}")
    print(f"Val   examples: {len(val_ds):,}")

    train_loader = DataLoader(
        train_ds,
        batch_size  = cfg.training.batch_size,
        shuffle     = True,
        num_workers = 4,
        pin_memory  = True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = cfg.training.batch_size,
        num_workers = 4,
        pin_memory  = True,
    )

    # ── trainer ──────────────────────────────────────────────
    trainer = Trainer(
        model        = model,
        train_loader = train_loader,
        val_loader   = val_loader,
        cfg          = cfg,
        stage_log    = log,
        run_id       = run_id,
    )

    # ── resume ───────────────────────────────────────────────
    if args.resume:
        trainer.step = load_checkpoint(model, trainer.optimizer, args.resume, cfg)
        print(f"Resumed from step {trainer.step}")

    trainer.train()


if __name__ == "__main__":
    main()