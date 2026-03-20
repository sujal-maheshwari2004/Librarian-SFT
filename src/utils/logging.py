import time
import os
import torch
from tqdm import tqdm


GREEN   = "\033[92m"
BLUE    = "\033[94m"
YELLOW  = "\033[93m"
CYAN    = "\033[96m"
RED     = "\033[91m"
DIM     = "\033[2m"
RESET   = "\033[0m"

# ── Pipeline stage definitions ───────────────────────────────
PIPELINE_STAGES = [
    "download",
    "prepare",
    "train",
    "evaluate",
]

STAGE_LABELS = {
    "download": "Data Download",
    "prepare":  "Data Preparation",
    "train":    "Fine-tuning",
    "evaluate": "Evaluation",
}

STAGE_ICONS = {
    "download": "↓",
    "prepare":  "≋",
    "train":    "◈",
    "evaluate": "◉",
}


# ── Base HTTP sender ─────────────────────────────────────────
class _BaseSender:
    """
    Optional remote logging — identical to base project.
    If DASHBOARD_KEY is not set, all _post calls are no-ops.
    """

    API_BASE = "https://librarian-logging-api-point.onrender.com"

    def __init__(self):
        import requests as _req
        self._requests = _req
        _key = os.environ.get("DASHBOARD_KEY", "")
        self._headers = {
            "Content-Type": "application/json",
            **({"X-Dashboard-Key": _key} if _key else {}),
        }

    def _post(self, endpoint: str, payload: dict):
        try:
            self._requests.post(
                f"{self.API_BASE}{endpoint}",
                json=payload,
                headers=self._headers,
                timeout=0.5,
            )
        except Exception:
            pass


# ── StageLogger ──────────────────────────────────────────────
class StageLogger(_BaseSender):
    """
    Tracks pipeline stage lifecycle events.
    Identical API to Librarian-base-v1 StageLogger.

    Usage
    -----
        log = StageLogger(run_name="Librarian-QA-v1", run_id=run_id)
        log.start("download")
        log.progress("download", {"files": 2})
        log.end("download", {"total_rows": 87_599})
        log.error("download", "Connection timeout")
    """

    def __init__(self, run_name: str, run_id: int | None = None):
        super().__init__()
        self.run_name = run_name
        self.run_id   = run_id or int(time.time())
        self._stage_start: dict[str, float] = {}

        tqdm.write("────────────────────────────────────────")
        tqdm.write(f"{CYAN}SFT PIPELINE{RESET}  {run_name}  run_id: {self.run_id}")
        tqdm.write("────────────────────────────────────────")

    def start(self, stage: str):
        self._stage_start[stage] = time.time()
        label = STAGE_LABELS.get(stage, stage)
        icon  = STAGE_ICONS.get(stage, ">")
        tqdm.write(f"\n{CYAN}{icon} START   {RESET}{label}")
        self._post("/stage_metrics", {
            "run_id":    self.run_id,
            "run_name":  self.run_name,
            "stage":     stage,
            "event":     "start",
            "timestamp": time.time(),
            "metrics":   {},
        })

    def progress(self, stage: str, metrics: dict):
        label = STAGE_LABELS.get(stage, stage)
        icon  = STAGE_ICONS.get(stage, ">")
        parts = "  ".join(
            f"{k} {YELLOW}{_fmt_val(v)}{RESET}" for k, v in metrics.items()
        )
        tqdm.write(f"  {DIM}{icon}{RESET} {DIM}{label}{RESET}  {parts}")
        self._post("/stage_metrics", {
            "run_id":    self.run_id,
            "run_name":  self.run_name,
            "stage":     stage,
            "event":     "progress",
            "timestamp": time.time(),
            "metrics":   _serialise(metrics),
        })

    def end(self, stage: str, metrics: dict | None = None):
        elapsed = time.time() - self._stage_start.get(stage, time.time())
        label   = STAGE_LABELS.get(stage, stage)
        metrics = metrics or {}
        parts   = "  ".join(
            f"{k} {GREEN}{_fmt_val(v)}{RESET}" for k, v in metrics.items()
        )
        tqdm.write(
            f"  {GREEN}✓ DONE   {RESET}{label}  "
            f"{DIM}elapsed {elapsed:.1f}s{RESET}  {parts}"
        )
        self._post("/stage_metrics", {
            "run_id":    self.run_id,
            "run_name":  self.run_name,
            "stage":     stage,
            "event":     "end",
            "elapsed_s": round(elapsed, 2),
            "timestamp": time.time(),
            "metrics":   _serialise(metrics),
        })

    def error(self, stage: str, message: str):
        label = STAGE_LABELS.get(stage, stage)
        tqdm.write(f"  {RED}✗ ERROR  {RESET}{label}  {message}")
        self._post("/stage_metrics", {
            "run_id":    self.run_id,
            "run_name":  self.run_name,
            "stage":     stage,
            "event":     "error",
            "timestamp": time.time(),
            "metrics":   {"error": message},
        })


# ── TrainingLogger ───────────────────────────────────────────
class TrainingLogger(_BaseSender):
    """
    Logs per-step training metrics during finetuning.
    Identical API to base project TrainingLogger.
    """

    def __init__(self, run_name: str, seq_len: int, batch_size: int,
                 run_id: int | None = None):
        super().__init__()
        self.run_name   = run_name
        self.seq_len    = seq_len
        self.batch_size = batch_size
        self.run_id     = run_id or int(time.time())

        self.last_time   = time.time()
        self.tokens_seen = 0

        tqdm.write("────────────────────────────────────────")
        tqdm.write(f"FINETUNE START  {run_name}  run_id: {self.run_id}")
        tqdm.write(f"seq_len: {seq_len}  batch: {batch_size}")
        tqdm.write("────────────────────────────────────────")

    def throughput(self) -> int:
        now     = time.time()
        elapsed = max(now - self.last_time, 1e-9)
        self.last_time = now
        tokens = self.seq_len * self.batch_size
        self.tokens_seen += tokens
        return int(tokens / elapsed)

    def gpu_mem(self) -> float:
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1e9
        return 0.0

    def _send(self, payload: dict):
        self._post("/train_metrics", payload)

    def train(self, step: int, loss: float, lr: float, grad: float):
        tok_s = self.throughput()
        gpu   = self.gpu_mem()
        self._send({
            "run_id":         self.run_id,
            "run_name":       self.run_name,
            "type":           "train",
            "step":           step,
            "loss":           float(loss),
            "lr":             float(lr),
            "grad_norm":      float(grad),
            "tokens_per_sec": tok_s,
            "gpu_mem_gb":     gpu,
            "timestamp":      time.time(),
        })
        tqdm.write(
            f"{GREEN}TRAIN{RESET} "
            f"step {step:06d} | "
            f"loss {loss:6.4f} | "
            f"lr {lr:.2e} | "
            f"grad {grad:5.2f} | "
            f"tok/s {tok_s:6d} | "
            f"gpu {gpu:4.2f}GB"
        )

    def eval(self, step: int, val_loss: float, metrics: dict | None = None):
        payload = {
            "run_id":    self.run_id,
            "run_name":  self.run_name,
            "type":      "eval",
            "step":      step,
            "val_loss":  float(val_loss),
            "timestamp": time.time(),
            **(metrics or {}),
        }
        self._send(payload)
        extra = "  ".join(f"{k} {v}" for k, v in (metrics or {}).items())
        tqdm.write(
            f"{BLUE}EVAL {RESET} "
            f"step {step:06d} | "
            f"val_loss {val_loss:6.4f}"
            + (f" | {extra}" if extra else "")
        )

    def checkpoint(self, step: int, val_loss: float):
        self._send({
            "run_id":    self.run_id,
            "run_name":  self.run_name,
            "type":      "checkpoint",
            "step":      step,
            "val_loss":  float(val_loss),
            "timestamp": time.time(),
        })
        tqdm.write(
            f"{YELLOW}CKPT {RESET} "
            f"step {step:06d} | "
            f"new_best {val_loss:6.4f}"
        )


# ── Helpers ──────────────────────────────────────────────────
def _fmt_val(v) -> str:
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, int) and v > 1_000_000:
        return f"{v / 1e6:.2f}M"
    if isinstance(v, int) and v > 1_000:
        return f"{v / 1e3:.1f}K"
    return str(v)


def _serialise(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (int, float, str, bool, type(None))):
            out[k] = v
        else:
            out[k] = str(v)
    return out