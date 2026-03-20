"""
Stage 2 - Prepare

Reads raw JSONL splits, applies prompt_template + completion_field
from config, tokenizes, and writes packed binary files:

    runs/<name>/data/train.bin
    runs/<name>/data/validation.bin

Each .bin file is a flat uint16 array. Records are separated by
a special SEP token (eos_id) so the Dataset can find boundaries.

Record format (token ids):
    [bos] [prompt tokens] [completion tokens] [eos]

The dataset will compute a loss mask so loss is only computed
over the completion tokens.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import json
import re
import numpy as np
from tokenizers import Tokenizer
from tqdm import tqdm

from src.config import FTConfig, DatasetConfig
from src.utils.logging import StageLogger

DTYPE = np.uint16


# ── Field resolver ────────────────────────────────────────────
def resolve_field(example: dict, field_expr: str) -> str:
    """
    Resolve a dotted field expression against an example dict.

    Supports:
      - "answer"              -> example["answer"]
      - "answers.text"        -> example["answers"]["text"]
      - "answers.text[0]"     -> example["answers"]["text"][0]

    Returns empty string if field is missing or value is empty.
    """
    # strip optional [0] list index at the end
    index = None
    m = re.match(r"^(.*)\[(\d+)\]$", field_expr)
    if m:
        field_expr = m.group(1)
        index      = int(m.group(2))

    parts = field_expr.split(".")
    value = example
    for part in parts:
        if isinstance(value, dict):
            value = value.get(part, "")
        else:
            return ""

    if index is not None and isinstance(value, (list, tuple)):
        value = value[index] if len(value) > index else ""

    return str(value).strip() if value else ""


# ── Template renderer ────────────────────────────────────────
def render_prompt(example: dict, template: str) -> str:
    """
    Fill a prompt template using example fields.
    Template uses {field_name} placeholders.
    Missing fields are replaced with empty string.
    """
    def replacer(m):
        key = m.group(1)
        return resolve_field(example, key) or ""

    return re.sub(r"\{(\w+(?:\.\w+)*)\}", replacer, template)


# ── Tokenize one example ─────────────────────────────────────
def tokenize_example(
    example:    dict,
    ds_cfg:     DatasetConfig,
    tokenizer:  Tokenizer,
    bos_id:     int,
    eos_id:     int,
) -> tuple[list[int], list[int]] | None:
    """
    Returns (prompt_ids, completion_ids) or None if completion is empty.
    Both sequences are capped by their respective max lengths.
    """
    prompt_text     = render_prompt(example, ds_cfg.prompt_template)
    completion_text = resolve_field(example, ds_cfg.completion_field)

    if not completion_text:
        return None

    prompt_ids     = tokenizer.encode(prompt_text).ids[: ds_cfg.max_prompt_len]
    completion_ids = tokenizer.encode(completion_text).ids[: ds_cfg.max_completion_len]

    # wrap: [bos] + prompt + completion + [eos]
    full = [bos_id] + prompt_ids + completion_ids + [eos_id]

    # number of prompt tokens INCLUDING bos (used for loss mask)
    prompt_len = 1 + len(prompt_ids)   # bos + prompt

    return full, prompt_len


# ── Process one split ────────────────────────────────────────
def process_split(
    split_name: str,
    cfg:        FTConfig,
    tokenizer:  Tokenizer,
    bos_id:     int,
    eos_id:     int,
    log:        StageLogger,
) -> int:
    """
    Reads raw JSONL, tokenizes each example, writes two binary files:
      - <split>.bin        flat uint16 token ids
      - <split>_mask.bin   flat uint16: 0 = prompt (no loss), 1 = completion (loss)
    Returns number of examples written.
    """
    raw_path  = cfg.data_dir / "raw" / f"{split_name}.jsonl"
    tok_path  = cfg.data_dir / f"{split_name}.bin"
    mask_path = cfg.data_dir / f"{split_name}_mask.bin"

    if not raw_path.exists():
        print(f"  Skipping {split_name} (raw file not found)")
        return 0

    all_tokens: list[int] = []
    all_masks:  list[int] = []
    written = 0
    skipped = 0

    with raw_path.open(encoding="utf-8") as f:
        lines = f.readlines()

    for line in tqdm(lines, desc=f"preparing {split_name}"):
        example = json.loads(line)
        result  = tokenize_example(example, cfg.dataset, tokenizer, bos_id, eos_id)

        if result is None:
            skipped += 1
            continue

        full_ids, prompt_len = result

        # loss mask: 0 for prompt tokens, 1 for completion + eos
        mask = [0] * prompt_len + [1] * (len(full_ids) - prompt_len)

        all_tokens.extend(full_ids)
        all_masks.extend(mask)
        written += 1

        if written % 10_000 == 0:
            log.progress("prepare", {
                "split":   split_name,
                "written": written,
                "tokens":  len(all_tokens),
            })

    # ── write binary files ───────────────────────────────────
    np.array(all_tokens, dtype=DTYPE).tofile(tok_path)
    np.array(all_masks,  dtype=DTYPE).tofile(mask_path)

    size_mb = (len(all_tokens) * 2) / (1024 ** 2)
    print(f"  {split_name}: {written:,} examples | {len(all_tokens):,} tokens | {size_mb:.1f} MB")
    print(f"  Skipped (empty completion): {skipped:,}")

    return written


# ── Main entry ───────────────────────────────────────────────
def prepare(cfg: FTConfig, log: StageLogger) -> dict:

    log.start("prepare")

    tokenizer = Tokenizer.from_file(cfg.tokenizer_path)

    bos_id = tokenizer.token_to_id("<bos>") or 1
    eos_id = tokenizer.token_to_id("<eos>") or 2

    summary = {}

    try:
        for split_name in [cfg.dataset.split_train, cfg.dataset.split_val]:
            n = process_split(split_name, cfg, tokenizer, bos_id, eos_id, log)
            summary[f"{split_name}_examples"] = n

        log.end("prepare", summary)

    except Exception as e:
        log.error("prepare", str(e))
        raise

    return summary