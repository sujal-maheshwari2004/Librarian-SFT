# Librarian-SFT

A config-driven supervised fine-tuning framework for Librarian base models.

## Usage

Each stage is a separate script driven by a single config JSON:

```powershell
uv run scripts/download.py  --config configs/qa_lora.json
uv run scripts/prepare.py   --config configs/qa_lora.json
uv run scripts/train.py     --config configs/qa_lora.json
uv run scripts/eval.py      --config configs/qa_lora.json
```

## Adding a new task
1. Add a new configs/<task>_<method>.json
2. Fill in hf_name, prompt_template, completion_field, eval_metric
3. Run the pipeline - no code changes needed
