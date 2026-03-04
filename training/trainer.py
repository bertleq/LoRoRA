"""
Training pipeline for RoLoRA / LoRA fine-tuning.

Works with:
  - Tiny synthetic models (CPU, for unit tests)
  - Full HuggingFace models on GPU clusters (bfloat16, gradient checkpointing,
    gradient accumulation, torch.compile)

The Trainer expects the model to return an object with a ``.loss`` attribute
(standard HuggingFace convention), or you can supply ``compute_loss_fn``.

New GPU-cluster features vs the initial version:
  - dtype              : cast model to bfloat16 / float16 before training
  - gradient_checkpointing : enables HF gradient checkpointing
  - torch_compile      : wraps model with torch.compile
  - gradient_accumulation : multi-step gradient accumulation
  - output_hidden_states : automatically requested when token-sep reg is active
  - perplexity logging : exp(eval_loss) logged alongside raw loss
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from rolora.config import HFTrainingConfig, RoLoRAConfig, TrainingConfig
from rolora.layers import RoLoRALinear
from rolora.losses import compute_geometry_loss
from rolora.model import get_adapter_state_dict, print_trainable_params


# ─────────────────────────────────────────────────────────────────────────────
# LR scheduler
# ─────────────────────────────────────────────────────────────────────────────

def get_linear_warmup_cosine_decay(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
) -> LambdaLR:
    """Linear warm-up then cosine decay to 0."""

    def lr_lambda(step: int) -> float:
        if step < num_warmup_steps:
            return float(step) / max(1, num_warmup_steps)
        progress = (step - num_warmup_steps) / max(1, num_training_steps - num_warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# Training history
# ─────────────────────────────────────────────────────────────────────────────

class TrainingHistory:
    """Accumulates per-step and per-epoch metrics."""

    def __init__(self) -> None:
        self.steps:           List[int]   = []
        self.train_loss:      List[float] = []
        self.task_loss:       List[float] = []
        self.geometry_loss:   List[float] = []
        self.grad_norm:       List[float] = []
        self.lr:              List[float] = []
        self.tanh_saturation: List[float] = []
        self.update_norm:     List[float] = []

        self.eval_steps:  List[int]   = []
        self.eval_loss:   List[float] = []
        self.perplexity:  List[float] = []

    def log_step(
        self,
        step: int,
        train_loss: float,
        task_loss: float,
        geometry_loss: float,
        grad_norm: float,
        lr: float,
        tanh_sat: float = 0.0,
        update_norm: float = 0.0,
    ) -> None:
        self.steps.append(step)
        self.train_loss.append(train_loss)
        self.task_loss.append(task_loss)
        self.geometry_loss.append(geometry_loss)
        self.grad_norm.append(grad_norm)
        self.lr.append(lr)
        self.tanh_saturation.append(tanh_sat)
        self.update_norm.append(update_norm)

    def log_eval(self, step: int, eval_loss: float) -> None:
        self.eval_steps.append(step)
        self.eval_loss.append(eval_loss)
        self.perplexity.append(math.exp(min(eval_loss, 20.0)))  # cap to avoid overflow

    def to_dict(self) -> dict:
        return {
            "steps":           self.steps,
            "train_loss":      self.train_loss,
            "task_loss":       self.task_loss,
            "geometry_loss":   self.geometry_loss,
            "grad_norm":       self.grad_norm,
            "lr":              self.lr,
            "tanh_saturation": self.tanh_saturation,
            "update_norm":     self.update_norm,
            "eval_steps":      self.eval_steps,
            "eval_loss":       self.eval_loss,
            "perplexity":      self.perplexity,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    """
    Generic trainer for RoLoRA / LoRA fine-tuning.

    Compatible with both tiny synthetic models (CPU) and large
    HuggingFace models (GPU cluster).

    Parameters
    ----------
    model
        nn.Module with adapter layers already injected.
    train_loader
        DataLoader yielding batches of {'input_ids', 'attention_mask', 'labels'}.
    val_loader
        Optional DataLoader for evaluation.
    config
        TrainingConfig or HFTrainingConfig.
    rolora_config
        RoLoRAConfig instance (enables geometry losses).  Pass None for LoRA.
    compute_loss_fn
        Optional callable (model, batch) → (loss_tensor, hidden_states | None).
        Defaults to calling model(**batch) and reading .loss.
    device
        Target device.  Defaults to CUDA if available, else CPU.
    dtype
        Optional torch dtype to cast the model to (e.g. torch.bfloat16).
        Overrides HFTrainingConfig.dtype when both are set.
    gradient_checkpointing
        Call model.gradient_checkpointing_enable() before training.
    torch_compile
        Wrap model with torch.compile (Ampere+ GPU recommended).
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        config: TrainingConfig,
        rolora_config: Optional[RoLoRAConfig] = None,
        compute_loss_fn: Optional[Callable] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        gradient_checkpointing: bool = False,
        torch_compile: bool = False,
    ) -> None:
        # ── Resolve device & dtype ────────────────────────────────────────
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # dtype from explicit arg beats HFTrainingConfig.dtype
        if dtype is None and isinstance(config, HFTrainingConfig):
            dtype = config.torch_dtype()
        self.dtype = dtype

        # ── Apply model transformations ───────────────────────────────────
        if dtype is not None:
            model.to(dtype=dtype)

        if gradient_checkpointing or (
            isinstance(config, HFTrainingConfig) and config.gradient_checkpointing
        ):
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                print("  gradient checkpointing: enabled")

        model.to(device)

        _compile = torch_compile or (
            isinstance(config, HFTrainingConfig) and config.torch_compile
        )
        if _compile:
            print("  torch.compile: starting compilation (this takes ~1 min)…")
            model = torch.compile(model)

        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.rolora_config = rolora_config

        # ── Validate trainable params ────────────────────────────────────
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise ValueError(
                "No trainable parameters found.  "
                "Did you call inject_rolora() before creating the Trainer?"
            )

        # ── Optimiser ─────────────────────────────────────────────────────
        self.optimizer = AdamW(
            trainable,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # ── LR scheduler ──────────────────────────────────────────────────
        acc = getattr(config, "gradient_accumulation_steps", 1)
        steps_per_epoch = math.ceil(len(train_loader) / acc)
        total_steps = steps_per_epoch * config.num_epochs
        warmup_steps = max(1, int(total_steps * config.warmup_ratio))
        self.gradient_accumulation_steps = acc

        self.scheduler = get_linear_warmup_cosine_decay(
            self.optimizer, warmup_steps, total_steps
        )

        # ── AMP scaler ────────────────────────────────────────────────────
        amp_enabled = getattr(config, "use_amp", False) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        # ── Loss function ─────────────────────────────────────────────────
        self._custom_loss_fn = compute_loss_fn
        self.history = TrainingHistory()
        self.global_step = 0
        self._accum_step = 0   # within-accumulation counter

    # ── Loss computation ──────────────────────────────────────────────────

    def _default_loss_fn(
        self, model: nn.Module, batch: dict
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Call model(**batch) and return (loss, last_hidden_state).

        Requests output_hidden_states only when token_sep_reg is active,
        to avoid the memory overhead on every step when not needed.
        """
        needs_hs = (
            self.rolora_config is not None
            and (self.rolora_config.use_token_sep_reg or self.rolora_config.use_stp_reg)
        )
        if needs_hs:
            try:
                out = model(**batch, output_hidden_states=True)
                hs = out.hidden_states[-1] if out.hidden_states else None
            except TypeError:
                # Model doesn't accept output_hidden_states kwarg
                out = model(**batch)
                hs = getattr(out, "hidden_states", None)
        else:
            out = model(**batch)
            hs = getattr(out, "hidden_states", None)
            if isinstance(hs, (tuple, list)):
                hs = hs[-1]  # last layer
        return out.loss, hs

    def _compute_loss(
        self, batch: dict
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Run the forward pass and add geometry losses."""
        fn = self._custom_loss_fn or self._default_loss_fn
        task_loss, hidden_states = fn(self.model, batch)

        geo_loss = torch.zeros(1, device=self.device)
        if self.rolora_config is not None:
            geo_loss = compute_geometry_loss(
                self.model, self.rolora_config, hidden_states
            )

        return task_loss + geo_loss, task_loss, geo_loss

    # ── RoLoRA diagnostics ────────────────────────────────────────────────

    def _rolora_stats(self) -> Tuple[float, float]:
        """Mean tanh saturation fraction and mean update norm across RoLoRA layers."""
        sat, nrm = [], []
        for m in self.model.modules():
            if isinstance(m, RoLoRALinear):
                sat.append(m.tanh_saturation_fraction())
                nrm.append(m.update_norm())
        return (
            sum(sat) / len(sat) if sat else 0.0,
            sum(nrm) / len(nrm) if nrm else 0.0,
        )

    # ── Batch utilities ───────────────────────────────────────────────────

    def _to_device(self, batch: dict) -> dict:
        return {
            k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    # ── Training step (with optional gradient accumulation) ───────────────

    def train_step(self, batch: dict) -> Optional[Dict[str, float]]:
        """
        Process one batch.

        Returns a metrics dict only on optimiser steps (i.e. every
        ``gradient_accumulation_steps`` batches).  Returns None on
        intermediate accumulation steps.
        """
        self.model.train()
        batch = self._to_device(batch)
        self._accum_step += 1
        is_update_step = (self._accum_step % self.gradient_accumulation_steps == 0)

        amp_device = self.device.type if self.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=amp_device, enabled=self.scaler.is_enabled()):
            total_loss, task_loss, geo_loss = self._compute_loss(batch)
            # Scale by accumulation to keep gradient magnitude consistent
            scaled_loss = total_loss / self.gradient_accumulation_steps

        self.scaler.scale(scaled_loss).backward()

        if not is_update_step:
            return None

        # ── Gradient clipping & optimiser step ────────────────────────────
        self.scaler.unscale_(self.optimizer)
        grad_norm = float(
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

        return {
            "train_loss":    total_loss.item(),
            "task_loss":     task_loss.item(),
            "geometry_loss": geo_loss.item(),
            "grad_norm":     grad_norm,
            "lr":            self.scheduler.get_last_lr()[0],
        }

    # ── Evaluation ────────────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self) -> float:
        """Run full validation loop and return mean cross-entropy loss."""
        if self.val_loader is None:
            return float("nan")

        self.model.eval()
        total, count = 0.0, 0
        fn = self._custom_loss_fn or self._default_loss_fn
        for batch in self.val_loader:
            batch = self._to_device(batch)
            loss, _ = fn(self.model, batch)
            if loss is not None:
                total += loss.item()
                count += 1

        return total / max(1, count)

    # ── Main training loop ────────────────────────────────────────────────

    def train(self, verbose: bool = True) -> TrainingHistory:
        """
        Run the full training loop.

        Returns
        -------
        TrainingHistory  — all logged metrics for post-hoc analysis.
        """
        if verbose:
            print_trainable_params(self.model)
            eff_batch = self.config.batch_size * self.gradient_accumulation_steps
            print(
                f"\nTraining  epochs={self.config.num_epochs}  "
                f"batch={self.config.batch_size}×acc{self.gradient_accumulation_steps}"
                f"={eff_batch}  device={self.device}  dtype={self.dtype}\n"
            )

        t0 = time.time()
        self.optimizer.zero_grad(set_to_none=True)

        for epoch in range(self.config.num_epochs):
            for batch in self.train_loader:
                metrics = self.train_step(batch)

                if metrics is None:
                    continue   # accumulation step, no logging yet

                self.global_step += 1
                tanh_sat, upd_norm = self._rolora_stats()

                self.history.log_step(
                    step=self.global_step,
                    train_loss=metrics["train_loss"],
                    task_loss=metrics["task_loss"],
                    geometry_loss=metrics["geometry_loss"],
                    grad_norm=metrics["grad_norm"],
                    lr=metrics["lr"],
                    tanh_sat=tanh_sat,
                    update_norm=upd_norm,
                )

                if verbose and self.global_step % self.config.log_steps == 0:
                    ppl = math.exp(min(metrics["task_loss"], 20.0))
                    print(
                        f"  step {self.global_step:>5}  "
                        f"loss={metrics['train_loss']:.4f}  "
                        f"ppl={ppl:.2f}  "
                        f"geo={metrics['geometry_loss']:.4f}  "
                        f"‖g‖={metrics['grad_norm']:.3f}  "
                        f"sat={tanh_sat:.1%}  "
                        f"lr={metrics['lr']:.2e}  "
                        f"t={time.time()-t0:.0f}s"
                    )

                if self.global_step % self.config.eval_steps == 0:
                    eval_loss = self.evaluate()
                    self.history.log_eval(self.global_step, eval_loss)
                    ppl = math.exp(min(eval_loss, 20.0))
                    if verbose:
                        print(
                            f"  [eval] step={self.global_step}  "
                            f"val_loss={eval_loss:.4f}  ppl={ppl:.2f}"
                        )

                # Periodic adapter save
                save_steps = getattr(self.config, "save_steps", 0)
                if save_steps > 0 and self.global_step % save_steps == 0:
                    ckpt = os.path.join(self.config.output_dir, f"step-{self.global_step}")
                    self.save_adapter(ckpt, verbose=False)

            if verbose:
                print(f"  Epoch {epoch + 1}/{self.config.num_epochs} done.")

        # Final evaluation
        final_eval = self.evaluate()
        self.history.log_eval(self.global_step, final_eval)
        if verbose:
            ppl = math.exp(min(final_eval, 20.0))
            print(f"\nTraining complete.  val_loss={final_eval:.4f}  ppl={ppl:.2f}")

        return self.history

    # ── Checkpointing ─────────────────────────────────────────────────────

    def save_adapter(self, path: str, verbose: bool = True) -> None:
        """Save adapter-only parameters (much smaller than the full model)."""
        os.makedirs(path, exist_ok=True)
        state = get_adapter_state_dict(self.model)
        torch.save(state, os.path.join(path, "adapter_weights.pt"))

        if self.rolora_config is not None:
            with open(os.path.join(path, "rolora_config.json"), "w") as f:
                json.dump(asdict(self.rolora_config), f, indent=2)

        with open(os.path.join(path, "training_config.json"), "w") as f:
            cfg_dict = asdict(self.config) if hasattr(self.config, "__dataclass_fields__") else {}
            json.dump(cfg_dict, f, indent=2)

        if verbose:
            print(f"  Adapter checkpoint saved → {path}")

    def save_history(self, path: str) -> None:
        """Save training history as JSON for later analysis / plotting."""
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "history.json"), "w") as f:
            json.dump(self.history.to_dict(), f, indent=2)
