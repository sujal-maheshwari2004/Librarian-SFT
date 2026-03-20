"""
scripts/eval.py  —  Stage 4

Usage:
    uv run scripts/eval.py --config configs/qa_lora.json
    uv run scripts/eval.py --config configs/qa_lora.json --checkpoint runs/Librarian-QA-v1/checkpoints/lora/best.pt
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import os
import time
import json
import torch
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

from src.config import load_config
from src.loader import load_base_model
from src.data.dataset import FinetuneDataset
from src.training.checkpoint import load_checkpoint
from src.evaluation.evaluator import evaluate
from src.utils.logging import StageLogger


def main():
    parser = argparse.ArgumentParser(description="Stage 4 - Evaluate finetuned model")
    parser.add_argument("--config",     required=True, help="Path to task config JSON")
    parser.add_argument("--checkpoint", default=None,  help="Checkpoint to evaluate (defaults to best.pt)")
    args = parser.parse_args()

    cfg    = load_config(args.config)
    run_id = int(os.environ.get("RUN_ID", 0)) or int(time.time())

    # ── add base project root to path ────────────────────────
    base_root = Path(cfg.base_checkpoint).resolve().parent.parent.parent
    if str(base_root) not in sys.path:
        sys.path.insert(0, str(base_root))

    device = cfg.training.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    log = StageLogger(run_name=cfg.name, run_id=run_id)
    log.start("evaluate")

    try:
        # ── resolve checkpoint path ──────────────────────────
        ckpt_path = args.checkpoint or str(cfg.checkpoint_dir / "best.pt")
        if not Path(ckpt_path).exists():
            raise FileNotFoundError(
                f"No checkpoint found at {ckpt_path}\n"
                "Run scripts/train.py first."
            )

        log.progress("evaluate", {"checkpoint": Path(ckpt_path).name})

        # ── model ────────────────────────────────────────────
        model = load_base_model(cfg, device)
        load_checkpoint(model, None, ckpt_path, cfg)
        model.eval()

        # ── dataset ──────────────────────────────────────────
        with open(cfg.model_config) as f:
            seq_len = json.load(f).get("max_seq_len", 512)

        val_ds = FinetuneDataset(cfg.data_dir, cfg.dataset.split_val, seq_len)
        val_loader = DataLoader(
            val_ds,
            batch_size  = cfg.training.batch_size,
            num_workers = 4,
            pin_memory  = True,
        )

        tokenizer = Tokenizer.from_file(cfg.tokenizer_path)

        # ── evaluate ─────────────────────────────────────────
        print(f"\nEvaluating: {cfg.name}")
        print(f"Method:     {cfg.method}")
        print(f"Metric:     {cfg.eval_metric}")
        print(f"Checkpoint: {ckpt_path}\n")

        results = evaluate(model, cfg, val_loader, tokenizer, device)

        # ── report ───────────────────────────────────────────
        print("\n=================================")
        print(" Evaluation Results")
        print("=================================")
        for k, v in results.items():
            print(f"  {k:<20} {v}")
        print("=================================\n")

        # save to runs/<n>/logs/eval_results.json
        results_path = cfg.log_dir / "eval_results.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, "w") as f:
            json.dump({
                "run_name":   cfg.name,
                "method":     cfg.method,
                "checkpoint": str(ckpt_path),
                "results":    results,
            }, f, indent=2)

        print(f"Results saved to: {results_path}")

        log.end("evaluate", results)

    except Exception as e:
        log.error("evaluate", str(e))
        raise


if __name__ == "__main__":
    main()