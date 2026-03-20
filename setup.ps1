# =================================================================
#  Librarian-SFT scaffold
#  Run from inside the Librarian-SFT root directory
# =================================================================

Write-Host ""
Write-Host "=================================" -ForegroundColor Cyan
Write-Host "  Librarian-SFT Scaffold"         -ForegroundColor Cyan
Write-Host "=================================" -ForegroundColor Cyan
Write-Host ""

$root = Get-Location
Write-Host "Scaffolding in: $root" -ForegroundColor DarkCyan
Write-Host ""

# -----------------------------------------------------------------
# Helper: create a file (and any missing parent dirs)
# -----------------------------------------------------------------
function New-File {
    param(
        [string]$Path,
        [string]$Content = ""
    )
    $dir = Split-Path $Path -Parent
    if ($dir -and -not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
    Set-Content -Path $Path -Value $Content -Encoding UTF8
    Write-Host "  created  $Path" -ForegroundColor Green
}

# =================================================================
#  Root files
# =================================================================

New-File "README.md" @"
# Librarian-SFT

A config-driven supervised fine-tuning framework for Librarian base models.

## Usage

Each stage is a separate script driven by a single config JSON:

``````powershell
uv run scripts/download.py  --config configs/qa_lora.json
uv run scripts/prepare.py   --config configs/qa_lora.json
uv run scripts/train.py     --config configs/qa_lora.json
uv run scripts/eval.py      --config configs/qa_lora.json
``````

## Adding a new task
1. Add a new configs/<task>_<method>.json
2. Fill in hf_name, prompt_template, completion_field, eval_metric
3. Run the pipeline - no code changes needed
"@

New-File ".python-version" "3.13"

New-File "pyproject.toml" @"
[project]
name = "librarian-sft"
version = "0.1.0"
description = "Config-driven SFT framework for Librarian base models"
readme = "README.md"
requires-python = ">=3.12,<3.14"
dependencies = [
    "torch>=2.6",
    "datasets>=4.6.0",
    "numpy>=2.4.2",
    "tokenizers>=0.22.2",
    "tqdm>=4.67.3",
    "tensorboard>=2.20.0",
    "setuptools>=82.0.1",
]
"@

# =================================================================
#  configs/
# =================================================================

New-File "configs/qa_lora.json" @"
{
  "name": "Librarian-QA-v1",

  "base_checkpoint": "../Librarian-base-v1/checkpoints/best/best_5000.pt",
  "model_config":    "../Librarian-base-v1/configs/model_130M.json",
  "tokenizer_path":  "../Librarian-base-v1/tokenizer/tokenizer.json",

  "dataset": {
    "hf_name":          "rajpurkar/squad",
    "hf_config":        null,
    "split_train":      "train",
    "split_val":        "validation",
    "prompt_template":  "Context: {context}\nQuestion: {question}\nAnswer:",
    "completion_field": "answers.text[0]"
  },

  "method": "lora",
  "lora": {
    "rank":    8,
    "alpha":   16,
    "dropout": 0.05
  },

  "training": {
    "lr":              0.0003,
    "min_lr":          0.00003,
    "warmup_steps":    200,
    "total_steps":     5000,
    "batch_size":      16,
    "grad_accum":      4,
    "weight_decay":    0.01,
    "mixed_precision": true,
    "eval_interval":   500,
    "save_interval":   1000,
    "device":          "cuda"
  },

  "eval_metric": "exact_match"
}
"@

New-File "configs/qa_full.json" @"
{
  "name": "Librarian-QA-v1",

  "base_checkpoint": "../Librarian-base-v1/checkpoints/best/best_5000.pt",
  "model_config":    "../Librarian-base-v1/configs/model_130M.json",
  "tokenizer_path":  "../Librarian-base-v1/tokenizer/tokenizer.json",

  "dataset": {
    "hf_name":          "rajpurkar/squad",
    "hf_config":        null,
    "split_train":      "train",
    "split_val":        "validation",
    "prompt_template":  "Context: {context}\nQuestion: {question}\nAnswer:",
    "completion_field": "answers.text[0]"
  },

  "method": "full",

  "training": {
    "lr":              0.00005,
    "min_lr":          0.000005,
    "warmup_steps":    200,
    "total_steps":     5000,
    "batch_size":      8,
    "grad_accum":      8,
    "weight_decay":    0.01,
    "mixed_precision": true,
    "eval_interval":   500,
    "save_interval":   1000,
    "device":          "cuda"
  },

  "eval_metric": "exact_match"
}
"@

New-File "configs/qa_bitfit.json" @"
{
  "name": "Librarian-QA-v1",

  "base_checkpoint": "../Librarian-base-v1/checkpoints/best/best_5000.pt",
  "model_config":    "../Librarian-base-v1/configs/model_130M.json",
  "tokenizer_path":  "../Librarian-base-v1/tokenizer/tokenizer.json",

  "dataset": {
    "hf_name":          "rajpurkar/squad",
    "hf_config":        null,
    "split_train":      "train",
    "split_val":        "validation",
    "prompt_template":  "Context: {context}\nQuestion: {question}\nAnswer:",
    "completion_field": "answers.text[0]"
  },

  "method": "bitfit",

  "training": {
    "lr":              0.0001,
    "min_lr":          0.00001,
    "warmup_steps":    200,
    "total_steps":     5000,
    "batch_size":      16,
    "grad_accum":      4,
    "weight_decay":    0.0,
    "mixed_precision": true,
    "eval_interval":   500,
    "save_interval":   1000,
    "device":          "cuda"
  },

  "eval_metric": "exact_match"
}
"@

New-File "configs/chat_lora.json" @"
{
  "name": "Librarian-Chat-v1",

  "base_checkpoint": "../Librarian-base-v1/checkpoints/best/best_5000.pt",
  "model_config":    "../Librarian-base-v1/configs/model_130M.json",
  "tokenizer_path":  "../Librarian-base-v1/tokenizer/tokenizer.json",

  "dataset": {
    "hf_name":          "daily_dialog",
    "hf_config":        null,
    "split_train":      "train",
    "split_val":        "validation",
    "prompt_template":  "{context}",
    "completion_field": "response"
  },

  "method": "lora",
  "lora": {
    "rank":    8,
    "alpha":   16,
    "dropout": 0.05
  },

  "training": {
    "lr":              0.0003,
    "min_lr":          0.00003,
    "warmup_steps":    200,
    "total_steps":     5000,
    "batch_size":      16,
    "grad_accum":      4,
    "weight_decay":    0.01,
    "mixed_precision": true,
    "eval_interval":   500,
    "save_interval":   1000,
    "device":          "cuda"
  },

  "eval_metric": "perplexity"
}
"@

New-File "configs/chat_full.json" @"
{
  "name": "Librarian-Chat-v1",

  "base_checkpoint": "../Librarian-base-v1/checkpoints/best/best_5000.pt",
  "model_config":    "../Librarian-base-v1/configs/model_130M.json",
  "tokenizer_path":  "../Librarian-base-v1/tokenizer/tokenizer.json",

  "dataset": {
    "hf_name":          "daily_dialog",
    "hf_config":        null,
    "split_train":      "train",
    "split_val":        "validation",
    "prompt_template":  "{context}",
    "completion_field": "response"
  },

  "method": "full",

  "training": {
    "lr":              0.00005,
    "min_lr":          0.000005,
    "warmup_steps":    200,
    "total_steps":     5000,
    "batch_size":      8,
    "grad_accum":      8,
    "weight_decay":    0.01,
    "mixed_precision": true,
    "eval_interval":   500,
    "save_interval":   1000,
    "device":          "cuda"
  },

  "eval_metric": "perplexity"
}
"@

New-File "configs/chat_bitfit.json" @"
{
  "name": "Librarian-Chat-v1",

  "base_checkpoint": "../Librarian-base-v1/checkpoints/best/best_5000.pt",
  "model_config":    "../Librarian-base-v1/configs/model_130M.json",
  "tokenizer_path":  "../Librarian-base-v1/tokenizer/tokenizer.json",

  "dataset": {
    "hf_name":          "daily_dialog",
    "hf_config":        null,
    "split_train":      "train",
    "split_val":        "validation",
    "prompt_template":  "{context}",
    "completion_field": "response"
  },

  "method": "bitfit",

  "training": {
    "lr":              0.0001,
    "min_lr":          0.00001,
    "warmup_steps":    200,
    "total_steps":     5000,
    "batch_size":      16,
    "grad_accum":      4,
    "weight_decay":    0.0,
    "mixed_precision": true,
    "eval_interval":   500,
    "save_interval":   1000,
    "device":          "cuda"
  },

  "eval_metric": "perplexity"
}
"@

# =================================================================
#  src/
# =================================================================

New-File "src/__init__.py" ""
New-File "src/config.py"   "# FTConfig dataclass - loads and validates any task JSON`n"
New-File "src/loader.py"   "# Load base GPT checkpoint + apply lora / full / bitfit from config`n"

New-File "src/data/__init__.py"  ""
New-File "src/data/download.py"  "# Pull HF dataset splits and save to runs/<name>/data/raw/`n"
New-File "src/data/prepare.py"   "# Apply prompt_template + completion_field, tokenize to .bin files`n"
New-File "src/data/dataset.py"   "# FinetuneDataset - prompt_ids + completion_ids with loss mask`n"

New-File "src/training/__init__.py"  ""
New-File "src/training/trainer.py"   "# Finetune loop with StageLogger - mirrors base project trainer`n"
New-File "src/training/optimizer.py" "# AdamW over trainable params only, respects method`n"
New-File "src/training/checkpoint.py" "# Saves adapter-only (lora/bitfit) or full weights under runs/<name>/`n"

New-File "src/evaluation/__init__.py"  ""
New-File "src/evaluation/evaluator.py" "# Routes to exact_match / f1 / perplexity based on eval_metric in config`n"

New-File "src/utils/__init__.py" ""
New-File "src/utils/logging.py"  "# StageLogger - identical pattern to Librarian-base-v1`n"

# =================================================================
#  scripts/
# =================================================================

New-File "scripts/download.py" @"
# Stage 1 - python scripts/download.py --config configs/qa_lora.json
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    # TODO: implement

if __name__ == "__main__":
    main()
"@

New-File "scripts/prepare.py" @"
# Stage 2 - python scripts/prepare.py --config configs/qa_lora.json
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    # TODO: implement

if __name__ == "__main__":
    main()
"@

New-File "scripts/train.py" @"
# Stage 3 - python scripts/train.py --config configs/qa_lora.json
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    # TODO: implement

if __name__ == "__main__":
    main()
"@

New-File "scripts/eval.py" @"
# Stage 4 - python scripts/eval.py --config configs/qa_lora.json
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    # TODO: implement

if __name__ == "__main__":
    main()
"@

# =================================================================
#  runs/  placeholder
# =================================================================

New-File "runs/.gitkeep" ""

# =================================================================
#  uv sync
# =================================================================

Write-Host ""
Write-Host "-- Initialising uv environment --" -ForegroundColor Yellow

uv sync

if ($LASTEXITCODE -ne 0) {
    Write-Host "WARNING: uv sync failed - check pyproject.toml" -ForegroundColor Red
} else {
    Write-Host "uv sync complete." -ForegroundColor Green
}

# =================================================================
#  Done
# =================================================================

Write-Host ""
Write-Host "=================================" -ForegroundColor Cyan
Write-Host "  Scaffold Complete"              -ForegroundColor Cyan
Write-Host "=================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "  1. Update base_checkpoint paths in configs/*.json"
Write-Host "  2. uv run scripts/download.py --config configs/qa_lora.json"
Write-Host "  3. uv run scripts/prepare.py  --config configs/qa_lora.json"
Write-Host "  4. uv run scripts/train.py    --config configs/qa_lora.json"
Write-Host "  5. uv run scripts/eval.py     --config configs/qa_lora.json"
Write-Host ""