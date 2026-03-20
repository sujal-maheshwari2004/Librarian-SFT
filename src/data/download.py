"""
Stage 1 - Download

Pulls train + validation splits from HuggingFace and saves them
as flat JSONL files under runs/<n>/data/raw/.

Each line is one raw example as returned by HF.
No formatting yet — that happens in prepare.py.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import json
from datasets import load_dataset
from tqdm import tqdm

from src.config import FTConfig
from src.utils.logging import StageLogger


def download(cfg: FTConfig, log: StageLogger) -> dict:

    log.start("download")

    raw_dir = cfg.data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg  = cfg.dataset
    summary = {"hf_name": ds_cfg.hf_name}

    try:
        # ── pull from HuggingFace ────────────────────────────
        log.progress("download", {
            "dataset": ds_cfg.hf_name,
            "status":  "loading",
        })

        hf_dataset = load_dataset(
            ds_cfg.hf_name,
            ds_cfg.hf_config,
            trust_remote_code=True,
        )

        # ── persist each split as JSONL ──────────────────────
        for split_name in [ds_cfg.split_train, ds_cfg.split_val]:

            if split_name not in hf_dataset:
                print(f"  WARNING: split '{split_name}' not in dataset, skipping.")
                continue

            split_data = hf_dataset[split_name]
            out_path   = raw_dir / f"{split_name}.jsonl"
            rows       = 0

            with out_path.open("w", encoding="utf-8") as f:
                for example in tqdm(split_data, desc=f"saving {split_name}"):
                    f.write(json.dumps(example, ensure_ascii=False) + "\n")
                    rows += 1

            print(f"  Saved {out_path.name}  ({rows:,} rows)")
            log.progress("download", {
                "split": split_name,
                "rows":  rows,
                "file":  out_path.name,
            })
            summary[f"{split_name}_rows"] = rows

        log.end("download", summary)

    except Exception as e:
        log.error("download", str(e))
        raise

    return summary