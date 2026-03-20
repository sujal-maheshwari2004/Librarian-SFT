# Routes to exact_match / f1 / perplexity based on eval_metric in config

"""
Evaluator

Routes to the correct metric based on cfg.eval_metric:

  perplexity   - masked perplexity on validation set
  exact_match  - exact string match between greedy decode and gold
  f1           - token-level F1 between greedy decode and gold

For exact_match and f1, the model greedily decodes completion
tokens given the prompt, then compares to the ground-truth
completion from the raw JSONL validation file.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from tqdm import tqdm

from src.config import FTConfig
from src.data.prepare import render_prompt, resolve_field


# ── Perplexity ────────────────────────────────────────────────

def compute_perplexity(
    model:      nn.Module,
    val_loader: DataLoader,
    device:     str,
) -> float:
    """Masked perplexity — only completion tokens count."""
    model.eval()
    total_loss   = 0.0
    total_tokens = 0

    with torch.no_grad():
        for x, y, mask in val_loader:
            x    = x.to(device)
            y    = y.to(device)
            mask = mask.to(device)

            logits = model(x)
            B, T, V = logits.shape

            loss_per_token = F.cross_entropy(
                logits.reshape(B * T, V),
                y.reshape(B * T),
                reduction="none",
            )
            total_loss   += (loss_per_token * mask.reshape(B * T)).sum().item()
            total_tokens += mask.sum().item()

    ppl = math.exp(total_loss / max(total_tokens, 1))
    return ppl


# ── Greedy decode helper ─────────────────────────────────────

@torch.no_grad()
def greedy_decode(
    model:        nn.Module,
    prompt_ids:   list[int],
    max_new_tokens: int,
    eos_id:       int,
    device:       str,
) -> list[int]:
    idx = torch.tensor(prompt_ids, dtype=torch.long).unsqueeze(0).to(device)
    generated = []

    for _ in range(max_new_tokens):
        logits    = model(idx[:, -512:])          # respect max_seq_len
        next_tok  = logits[0, -1, :].argmax(-1).item()
        generated.append(next_tok)

        if next_tok == eos_id:
            break

        idx = torch.cat([idx, torch.tensor([[next_tok]], device=device)], dim=1)

    return generated


# ── Token-level F1 ────────────────────────────────────────────

def token_f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    pred_set = set(pred_tokens)
    gold_set = set(gold_tokens)
    common   = pred_set & gold_set

    if not common:
        return 0.0

    precision = len(common) / len(pred_set)
    recall    = len(common) / len(gold_set)
    return 2 * precision * recall / (precision + recall)


# ── Exact match / F1 on raw JSONL ────────────────────────────

def compute_generation_metrics(
    model:      nn.Module,
    cfg:        FTConfig,
    tokenizer:  Tokenizer,
    device:     str,
    max_eval_examples: int = 500,
) -> dict:
    """
    For each example in the validation JSONL:
      1. Encode the prompt
      2. Greedily decode up to max_completion_len tokens
      3. Compare decoded string to gold completion

    Returns {"exact_match": float, "f1": float}
    """
    raw_path = cfg.data_dir / "raw" / f"{cfg.dataset.split_val}.jsonl"
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw validation file not found: {raw_path}")

    bos_id = tokenizer.token_to_id("<bos>") or 1
    eos_id = tokenizer.token_to_id("<eos>") or 2

    model.eval()

    exact_matches = 0
    f1_scores     = []
    total         = 0

    with raw_path.open(encoding="utf-8") as f:
        lines = f.readlines()[:max_eval_examples]

    for line in tqdm(lines, desc="evaluating"):
        example = json.loads(line)

        prompt_text = render_prompt(example, cfg.dataset.prompt_template)
        gold_text   = resolve_field(example, cfg.dataset.completion_field)

        if not gold_text:
            continue

        prompt_ids = (
            [bos_id]
            + tokenizer.encode(prompt_text).ids[: cfg.dataset.max_prompt_len]
        )

        pred_ids   = greedy_decode(
            model, prompt_ids,
            max_new_tokens = cfg.dataset.max_completion_len,
            eos_id         = eos_id,
            device         = device,
        )

        pred_text  = tokenizer.decode(pred_ids).strip()
        gold_clean = gold_text.strip()

        # exact match
        if pred_text == gold_clean:
            exact_matches += 1

        # token F1
        pred_toks = pred_text.split()
        gold_toks = gold_clean.split()
        f1_scores.append(token_f1(pred_toks, gold_toks))

        total += 1

    em  = exact_matches / max(total, 1)
    f1  = sum(f1_scores) / max(len(f1_scores), 1)

    return {"exact_match": round(em, 4), "f1": round(f1, 4), "eval_examples": total}


# ── Main router ──────────────────────────────────────────────

def evaluate(
    model:      nn.Module,
    cfg:        FTConfig,
    val_loader: DataLoader,
    tokenizer:  Tokenizer,
    device:     str,
) -> dict:
    """
    Route to the correct metric(s) based on cfg.eval_metric.
    Always returns a dict of results.
    """
    results = {}

    if cfg.eval_metric == "perplexity":
        ppl = compute_perplexity(model, val_loader, device)
        results["perplexity"] = round(ppl, 4)

    elif cfg.eval_metric in ("exact_match", "f1"):
        gen_metrics = compute_generation_metrics(model, cfg, tokenizer, device)
        results.update(gen_metrics)

    else:
        raise ValueError(f"Unknown eval_metric: {cfg.eval_metric!r}")

    return results