# Finetune loop with StageLogger - mirrors base project trainer

"""
Trainer

Finetune training loop. Mirrors the base project Trainer but:
  - uses masked cross-entropy (loss only on completion tokens)
  - works with (x, y, mask) triples from FinetuneDataset
  - logs via StageLogger + TrainingLogger identical to base project
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.config import FTConfig
from src.training.optimizer import build_optimizer
from src.training.checkpoint import save_checkpoint, save_best
from src.utils.logging import StageLogger, TrainingLogger

import math


def cosine_lr(step: int, cfg) -> float:
    if step < cfg.warmup_steps:
        return step / max(cfg.warmup_steps, 1)
    progress = (step - cfg.warmup_steps) / max(
        cfg.total_steps - cfg.warmup_steps, 1
    )
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return cfg.min_lr / cfg.lr + cosine * (1 - cfg.min_lr / cfg.lr)


class Trainer:

    def __init__(
        self,
        model:        nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader:   torch.utils.data.DataLoader,
        cfg:          FTConfig,
        stage_log:    StageLogger,
        run_id:       int | None = None,
    ):
        self.model        = model
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.cfg          = cfg
        self.stage_log    = stage_log
        self.device       = cfg.training.device

        self.optimizer = build_optimizer(model, cfg.training)
        self.step      = 0
        self.best_val  = float("inf")

        self.train_log = TrainingLogger(
            run_name   = cfg.name,
            seq_len    = 512,            # model seq_len; used only for tok/s estimate
            batch_size = cfg.training.batch_size,
            run_id     = run_id,
        )

        self.progress = tqdm(
            total       = cfg.training.total_steps,
            desc        = "finetuning",
            dynamic_ncols = True,
            leave       = True,
        )

    # ── masked loss ──────────────────────────────────────────
    @staticmethod
    def masked_loss(
        logits: torch.Tensor,   # (B, T, V)
        target: torch.Tensor,   # (B, T)
        mask:   torch.Tensor,   # (B, T) float, 1 = compute loss
    ) -> torch.Tensor:
        B, T, V = logits.shape
        logits_flat = logits.reshape(B * T, V)
        target_flat = target.reshape(B * T)
        mask_flat   = mask.reshape(B * T)

        loss_per_token = F.cross_entropy(logits_flat, target_flat, reduction="none")
        masked         = (loss_per_token * mask_flat).sum()
        denom          = mask_flat.sum().clamp(min=1e-8)
        return masked / denom

    # ── gradient norm ────────────────────────────────────────
    def grad_norm(self) -> float:
        total = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                total += p.grad.data.norm(2).item() ** 2
        return total ** 0.5

    # ── training loop ────────────────────────────────────────
    def train(self):
        cfg       = self.cfg.training
        model     = self.model
        optimizer = self.optimizer
        scaler    = torch.amp.GradScaler("cuda", enabled=cfg.mixed_precision)

        model.train()
        grad_norm_val = 0.0

        self.stage_log.start("train")

        while self.step < cfg.total_steps:

            for x, y, mask in self.train_loader:

                x    = x.to(self.device, non_blocking=True)
                y    = y.to(self.device, non_blocking=True)
                mask = mask.to(self.device, non_blocking=True)

                # ── forward ─────────────────────────────────
                with torch.amp.autocast("cuda", enabled=cfg.mixed_precision):
                    logits = model(x)
                    loss   = self.masked_loss(logits, y, mask) / cfg.grad_accum

                # ── backward ────────────────────────────────
                scaler.scale(loss).backward()

                # ── optimizer step ──────────────────────────
                if (self.step + 1) % cfg.grad_accum == 0:
                    scaler.unscale_(optimizer)
                    grad_norm_val = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0
                    ).item()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                    # lr schedule
                    lr_mult = cosine_lr(self.step, cfg)
                    for g in optimizer.param_groups:
                        g["lr"] = cfg.lr * lr_mult

                # ── logging ─────────────────────────────────
                if self.step % 100 == 0:
                    lr = optimizer.param_groups[0]["lr"]
                    self.train_log.train(
                        self.step,
                        loss.item() * cfg.grad_accum,
                        lr,
                        grad_norm_val,
                    )

                # ── evaluation ──────────────────────────────
                if self.step % cfg.eval_interval == 0 and self.step != 0:
                    val_loss = self.evaluate()
                    self.train_log.eval(self.step, val_loss)

                    if val_loss < self.best_val:
                        self.best_val = val_loss
                        save_best(model, optimizer, self.step, val_loss, self.cfg)
                        self.train_log.checkpoint(self.step, val_loss)

                # ── periodic save ────────────────────────────
                if self.step % cfg.save_interval == 0 and self.step != 0:
                    save_checkpoint(model, optimizer, self.step, val_loss if self.step % cfg.eval_interval == 0 else float("inf"), self.cfg)

                self.step += 1
                self.progress.update(1)

                if self.step >= cfg.total_steps:
                    break

        self.progress.close()
        self.stage_log.end("train", {
            "total_steps": self.step,
            "best_val_loss": round(self.best_val, 4),
        })

    # ── evaluation ───────────────────────────────────────────
    @torch.no_grad()
    def evaluate(self) -> float:
        self.model.eval()
        losses = []

        for x, y, mask in self.val_loader:
            x    = x.to(self.device)
            y    = y.to(self.device)
            mask = mask.to(self.device)

            logits = self.model(x)
            loss   = self.masked_loss(logits, y, mask)
            losses.append(loss.item())

        self.model.train()
        return sum(losses) / max(len(losses), 1)