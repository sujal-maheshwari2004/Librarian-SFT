import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ── Dataset sub-config ───────────────────────────────────────
@dataclass
class DatasetConfig:
    hf_name:          str
    split_train:      str  = "train"
    split_val:        str  = "validation"
    prompt_template:  str  = "{input}"
    completion_field: str  = "output"
    hf_config:        str | None = None   # e.g. "wikitext-103-raw-v1"
    max_prompt_len:   int  = 384          # prompt tokens hard cap
    max_completion_len: int = 128         # completion tokens hard cap


# ── LoRA sub-config ──────────────────────────────────────────
@dataclass
class LoRAConfig:
    rank:    int   = 8
    alpha:   float = 16.0
    dropout: float = 0.05


# ── Training sub-config ──────────────────────────────────────
@dataclass
class TrainingConfig:
    lr:              float = 3e-4
    min_lr:          float = 3e-5
    warmup_steps:    int   = 200
    total_steps:     int   = 5000
    batch_size:      int   = 16
    grad_accum:      int   = 4
    weight_decay:    float = 0.01
    mixed_precision: bool  = True
    eval_interval:   int   = 500
    save_interval:   int   = 1000
    device:          str   = "cuda"


# ── Root FTConfig ────────────────────────────────────────────
@dataclass
class FTConfig:
    # identity
    name: str

    # base model
    base_checkpoint: str
    model_config:    str
    tokenizer_path:  str

    # sub-configs
    dataset:  DatasetConfig
    training: TrainingConfig

    # finetune method: "lora" | "full" | "bitfit"
    method: str = "lora"

    # optional lora config (only used when method == "lora")
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    # evaluation metric: "exact_match" | "f1" | "perplexity"
    eval_metric: str = "perplexity"

    # ── derived helpers ──────────────────────────────────────
    @property
    def run_dir(self) -> Path:
        """Root output directory for this run, namespaced by name."""
        return Path("runs") / self.name

    @property
    def data_dir(self) -> Path:
        return self.run_dir / "data"

    @property
    def checkpoint_dir(self) -> Path:
        return self.run_dir / "checkpoints" / self.method

    @property
    def log_dir(self) -> Path:
        return self.run_dir / "logs"

    def make_dirs(self):
        for d in [self.data_dir, self.checkpoint_dir, self.log_dir]:
            d.mkdir(parents=True, exist_ok=True)


# ── Loader ───────────────────────────────────────────────────
def load_config(path: str | Path) -> FTConfig:
    """
    Load a JSON config file and return a validated FTConfig.

    Expected JSON structure
    -----------------------
    {
      "name":            "Librarian-QA-v1",
      "base_checkpoint": "...",
      "model_config":    "...",
      "tokenizer_path":  "...",

      "dataset": {
        "hf_name":          "rajpurkar/squad",
        "split_train":      "train",
        "split_val":        "validation",
        "prompt_template":  "Context: {context}\\nQuestion: {question}\\nAnswer:",
        "completion_field": "answers.text[0]"
      },

      "method": "lora",
      "lora": { "rank": 8, "alpha": 16, "dropout": 0.05 },

      "training": {
        "lr": 0.0003, "min_lr": 0.00003,
        "warmup_steps": 200, "total_steps": 5000,
        "batch_size": 16, "grad_accum": 4,
        "weight_decay": 0.01, "mixed_precision": true,
        "eval_interval": 500, "save_interval": 1000,
        "device": "cuda"
      },

      "eval_metric": "exact_match"
    }
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with path.open() as f:
        raw: dict[str, Any] = json.load(f)

    # ── validate method ──────────────────────────────────────
    method = raw.get("method", "lora")
    if method not in ("lora", "full", "bitfit"):
        raise ValueError(f"method must be lora | full | bitfit, got: {method!r}")

    # ── validate eval_metric ─────────────────────────────────
    metric = raw.get("eval_metric", "perplexity")
    if metric not in ("exact_match", "f1", "perplexity"):
        raise ValueError(
            f"eval_metric must be exact_match | f1 | perplexity, got: {metric!r}"
        )

    # ── build sub-configs ────────────────────────────────────
    dataset_cfg  = DatasetConfig(**raw["dataset"])
    training_cfg = TrainingConfig(**raw["training"])
    lora_cfg     = LoRAConfig(**(raw.get("lora") or {}))

    return FTConfig(
        name            = raw["name"],
        base_checkpoint = raw["base_checkpoint"],
        model_config    = raw["model_config"],
        tokenizer_path  = raw["tokenizer_path"],
        dataset         = dataset_cfg,
        training        = training_cfg,
        method          = method,
        lora            = lora_cfg,
        eval_metric     = metric,
    )