"""
scripts/prepare.py  —  Stage 2

Usage:
    uv run scripts/prepare.py --config configs/qa_lora.json
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import os
import time

from src.config import load_config
from src.data.prepare import prepare
from src.utils.logging import StageLogger


def main():
    parser = argparse.ArgumentParser(description="Stage 2 - Prepare and tokenize dataset")
    parser.add_argument("--config", required=True, help="Path to task config JSON")
    args = parser.parse_args()

    cfg    = load_config(args.config)
    run_id = int(os.environ.get("RUN_ID", 0)) or int(time.time())

    cfg.make_dirs()

    log = StageLogger(run_name=cfg.name, run_id=run_id)
    prepare(cfg, log)


if __name__ == "__main__":
    main()