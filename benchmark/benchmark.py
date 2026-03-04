"""
Benchmarking pipeline: RoLoRA vs standard LoRA.

Two benchmark modes:

  run_benchmark()      — Synthetic TinyTransformer, CPU-only.  Used by unit
                         tests and quick sanity checks.

  run_hf_benchmark()   — Full HuggingFace model (default: Qwen 2.5 0.5B
                         Instruct) on a GPU cluster with a real JSON/JSONL
                         dataset.  Produces perplexity, gradient stability,
                         representation geometry, and weight-update metrics.

GPU cluster quick start
───────────────────────
    from benchmark import run_hf_benchmark, HFBenchmarkConfig

    cfg = HFBenchmarkConfig(
        model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",
        dataset_path="data/train.json",
        r=16,
        alpha=32,
        num_epochs=3,
    )
    results = run_hf_benchmark(cfg)
    results.print_summary()
    results.plot(save_path="benchmark.png")
"""

from __future__ import annotations

import gc
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rolora.config import (
    CrossLoRAConfig,
    GramLoRAConfig,
    HFTrainingConfig,
    LoRAConfig,
    NLLoRAConfig,
    QWEN25_ATTN_MODULES,
    QWEN25_ALL_MODULES,
    RoLoRAConfig,
    TrainingConfig,
)
from rolora.layers import CrossLoRALinear, GramLoRALinear, LoRALinear, NLLoRALinear, RoLoRALinear
from rolora.model import (
    inject_cross_lora,
    inject_gram_lora,
    inject_lora,
    inject_nl_lora,
    inject_rolora,
)
from training.trainer import Trainer
from training.dataset import make_lm_dataloaders, make_hf_dataloaders
from .metrics import compute_all_metrics, representation_isotropy, representation_spread


# ═══════════════════════════════════════════════════════════════════════════
# ── Synthetic TinyTransformer (unchanged — tests depend on this) ──────────
# ═══════════════════════════════════════════════════════════════════════════

class TinyAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = hidden_dim // num_heads
        self.q_proj  = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj  = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj  = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        def split(t):
            return t.view(B, S, H, Dh).transpose(1, 2)

        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        attn = (q @ k.transpose(-2, -1)) * (Dh ** -0.5)
        mask = torch.triu(torch.ones(S, S, device=x.device, dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, S, D)
        return self.out_proj(out)


class TinyFFN(nn.Module):
    def __init__(self, hidden_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.fc2 = nn.Linear(ffn_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TinyTransformerLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.attn  = TinyAttention(hidden_dim, num_heads)
        self.ffn   = TinyFFN(hidden_dim, ffn_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class TinyTransformerOutput:
    __slots__ = ["loss", "logits", "hidden_states"]

    def __init__(self, loss, logits, hidden_states):
        self.loss = loss
        self.logits = logits
        self.hidden_states = hidden_states


class TinyTransformer(nn.Module):
    """CPU-friendly causal transformer for tests and quick benchmarks."""

    def __init__(
        self,
        vocab_size: int = 256,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        ffn_dim: Optional[int] = None,
        max_seq_len: int = 64,
    ) -> None:
        super().__init__()
        ffn_dim = ffn_dim or hidden_dim * 4
        self.embedding     = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)
        self.layers        = nn.ModuleList([
            TinyTransformerLayer(hidden_dim, num_heads, ffn_dim)
            for _ in range(num_layers)
        ])
        self.norm    = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> TinyTransformerOutput:
        B, S = input_ids.shape
        pos  = torch.arange(S, device=input_ids.device).unsqueeze(0)
        h    = self.embedding(input_ids) + self.pos_embedding(pos)
        for layer in self.layers:
            h = layer(h)
        h      = self.norm(h)
        logits = self.lm_head(h)
        loss   = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        return TinyTransformerOutput(loss=loss, logits=logits, hidden_states=h)


# ═══════════════════════════════════════════════════════════════════════════
# ── Synthetic benchmark (unchanged API — tests use this) ──────────────────
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class BenchmarkConfig:
    vocab_size: int = 256
    hidden_dim: int = 64
    num_layers: int = 2
    num_heads:  int = 4
    max_seq_len: int = 32
    num_samples: int = 2000
    seq_len:     int = 32
    batch_size:  int = 16
    r: int = 4
    alpha: float = 4.0
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    num_epochs: int = 5
    learning_rate: float = 3e-4
    seed: int = 42
    use_spectral_reg:    bool = False
    use_orthogonal_reg:  bool = False
    use_token_sep_reg:   bool = False
    spectral_reg_weight:   float = 1e-4
    orthogonal_reg_weight: float = 1e-4
    token_sep_reg_weight:  float = 1e-3
    include_rolora_orthogonal_init: bool = True
    include_rolora_skew_symmetric:  bool = False
    include_cross_lora:             bool = True
    include_nl_lora:                bool = True
    include_gram_lora:              bool = True


class BenchmarkResults:
    """Holds per-method results and provides comparison utilities."""

    def __init__(self, config) -> None:
        self.config = config
        self.histories:     Dict[str, dict]          = {}
        self.metrics:       Dict[str, dict]          = {}
        self.runtimes:      Dict[str, float]         = {}
        self.hidden_states: Dict[str, torch.Tensor]  = {}

    def add_run(
        self,
        name: str,
        history: dict,
        metrics: dict,
        runtime: float,
        hidden_states: Optional[torch.Tensor] = None,
    ) -> None:
        self.histories[name] = history
        self.metrics[name]   = metrics
        self.runtimes[name]  = runtime
        if hidden_states is not None:
            self.hidden_states[name] = hidden_states

    def print_summary(self) -> None:
        col_w = 22
        keys = [
            ("convergence_auc",        "Conv. AUC ↓"),
            ("final_eval_loss",        "Val Loss ↓"),
            ("perplexity",             "Perplexity ↓"),
            ("grad_stability",         "Grad Stab ↓"),
            ("mean_update_norm",       "||ΔW|| ↓"),
            ("mean_effective_rank",    "Eff. Rank ↑"),
            ("representation_spread",  "Rep. Spread ↑"),
            ("representation_isotropy","Isotropy ↑"),
            ("n_trainable_params",     "Params"),
        ]
        methods = list(self.metrics.keys())
        header = f"{'Metric':<26}" + "".join(f"{m:<{col_w}}" for m in methods)
        sep = "=" * (26 + col_w * len(methods))
        print(f"\n{sep}\nBENCHMARK RESULTS\n{sep}")
        print(header)
        print("-" * (26 + col_w * len(methods)))

        for key, label in keys:
            row = f"{label:<26}"
            for m in methods:
                val = self.metrics[m].get(key, float("nan"))
                if key == "n_trainable_params":
                    row += f"{int(val):>{col_w},}"
                elif key == "perplexity":
                    # Compute from eval_loss if not stored directly
                    if math.isnan(val):
                        el = self.metrics[m].get("final_eval_loss", float("nan"))
                        val = math.exp(min(el, 20.0)) if not math.isnan(el) else float("nan")
                    row += f"{val:>{col_w}.2f}"
                else:
                    row += f"{val:>{col_w}.4f}"
            print(row)

        row = f"{'Runtime (s)':<26}"
        for m in methods:
            row += f"{self.runtimes[m]:>{col_w}.2f}"
        print(row)
        print(f"{sep}\n")

    def plot(self, save_path: Optional[str] = None) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed — run: pip install matplotlib")
            return

        methods = list(self.histories.keys())
        colors  = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4"]

        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        cfg_title = getattr(self.config, "model_name_or_path",
                            f"hidden={getattr(self.config,'hidden_dim','?')}")
        fig.suptitle(f"RoLoRA vs LoRA — {cfg_title}", fontsize=13)

        panels = [
            (axes[0, 0], "steps", "train_loss",      "Training Loss",       "Loss"),
            (axes[0, 1], "steps", "grad_norm",        "Gradient Norm",       "‖∇‖"),
            (axes[0, 2], "steps", "update_norm",      "Weight Update Norm",  "‖ΔW‖"),
            (axes[1, 0], "steps", "tanh_saturation",  "Tanh Saturation (RoLoRA)", "Frac |B|>2"),
            (axes[1, 1], "eval_steps", "eval_loss",   "Validation Loss",     "Loss"),
        ]
        for ax, x_key, y_key, title, ylabel in panels:
            for i, name in enumerate(methods):
                h = self.histories[name]
                xs = h.get(x_key, [])
                ys = h.get(y_key, [])
                if xs and ys and len(xs) == len(ys):
                    kw = {"marker": "o", "markersize": 3} if x_key == "eval_steps" else {}
                    ax.plot(xs, ys, label=name, color=colors[i % len(colors)], **kw)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Step")
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

        # Bar chart: representation spread
        ax = axes[1, 2]
        spread_key = "representation_spread"
        vals = [self.metrics[m].get(spread_key, 0.0) for m in methods]
        bars = ax.bar(methods, vals, color=colors[: len(methods)])
        ax.set_title("Representation Spread ↑", fontsize=10)
        ax.set_ylabel("Mean pairwise L2")
        ax.tick_params(axis="x", rotation=20)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Plot saved → {save_path}")
        else:
            plt.show()


def _save_adapter_marker(path: str, kind: str, adapter_cfg) -> None:
    """Save a small JSON marker so load.py can detect the adapter type."""
    from dataclasses import asdict
    import json

    if kind == "nl_lora":
        marker_path = os.path.join(path, "nlora_config.json")
        with open(marker_path, "w") as f:
            json.dump(asdict(adapter_cfg), f, indent=2)
    elif kind == "gram_lora":
        marker_path = os.path.join(path, "gram_lora_config.json")
        with open(marker_path, "w") as f:
            json.dump(asdict(adapter_cfg), f, indent=2)
    # rolora_config.json is written by Trainer.save_adapter(); cross_lora and lora
    # are detected from weight keys — no extra file needed.


def _make_cross_lora_cfg(cfg: BenchmarkConfig) -> CrossLoRAConfig:
    return CrossLoRAConfig(
        r=cfg.r,
        init_s=cfg.alpha / cfg.r,   # alpha/r mirrors LoRA's effective scale
        target_modules=cfg.target_modules,
    )


def _make_nl_lora_cfg(cfg: BenchmarkConfig) -> NLLoRAConfig:
    return NLLoRAConfig(r=cfg.r, alpha=cfg.alpha, target_modules=cfg.target_modules)


def _make_gram_lora_cfg(cfg: BenchmarkConfig) -> GramLoRAConfig:
    return GramLoRAConfig(
        r=cfg.r,
        init_s=cfg.alpha / cfg.r,
        target_modules=cfg.target_modules,
    )


def _make_rolora_cfg(cfg: BenchmarkConfig, **overrides) -> RoLoRAConfig:
    base = dict(
        r=cfg.r, alpha=cfg.alpha, target_modules=cfg.target_modules,
        use_spectral_reg=cfg.use_spectral_reg, use_orthogonal_reg=cfg.use_orthogonal_reg,
        use_token_sep_reg=cfg.use_token_sep_reg,
        spectral_reg_weight=cfg.spectral_reg_weight,
        orthogonal_reg_weight=cfg.orthogonal_reg_weight,
        token_sep_reg_weight=cfg.token_sep_reg_weight,
    )
    base.update(overrides)
    return RoLoRAConfig(**base)


def _make_training_cfg(cfg: BenchmarkConfig) -> TrainingConfig:
    steps_per_epoch = max(1, cfg.num_samples // cfg.batch_size)
    return TrainingConfig(
        learning_rate=cfg.learning_rate,
        num_epochs=cfg.num_epochs,
        batch_size=cfg.batch_size,
        log_steps=max(1, steps_per_epoch // 4),
        eval_steps=max(1, steps_per_epoch),
        seed=cfg.seed,
    )


@torch.no_grad()
def _collect_hs(model, loader, device, n=3):
    model.eval()
    parts = []
    for i, batch in enumerate(loader):
        if i >= n:
            break
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        out = model(**batch)
        if out.hidden_states is not None:
            parts.append(out.hidden_states.cpu())
    return torch.cat(parts, dim=0) if parts else None


@torch.no_grad()
def _baseline_loss(model, loader, device, n=5):
    model.eval()
    total, count = 0.0, 0
    for i, batch in enumerate(loader):
        if i >= n:
            break
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        out = model(**batch)
        if out.loss is not None:
            total += out.loss.item()
            count += 1
    return total / max(1, count)


def run_benchmark(
    config: Optional[BenchmarkConfig] = None,
    verbose: bool = True,
) -> BenchmarkResults:
    """Run the synthetic (CPU-only) benchmark.  Unchanged API — tests use this."""
    if config is None:
        config = BenchmarkConfig()

    torch.manual_seed(config.seed)
    device = torch.device("cpu")

    if verbose:
        print("=" * 60)
        print(f"Synthetic Benchmark  hidden={config.hidden_dim}  r={config.r}")
        print("=" * 60)

    train_loader, val_loader = make_lm_dataloaders(
        num_samples=config.num_samples, seq_len=config.seq_len,
        vocab_size=config.vocab_size, batch_size=config.batch_size, seed=config.seed,
    )
    training_cfg = _make_training_cfg(config)

    def make_base():
        torch.manual_seed(config.seed)
        return TinyTransformer(
            vocab_size=config.vocab_size, hidden_dim=config.hidden_dim,
            num_layers=config.num_layers, num_heads=config.num_heads,
            max_seq_len=config.max_seq_len,
        )

    base_model = make_base()
    baseline   = _baseline_loss(base_model, val_loader, device)
    if verbose:
        print(f"\nBaseline (untrained) val loss: {baseline:.4f}\n")

    results = BenchmarkResults(config)

    methods: List[Tuple[str, str, Any]] = [
        ("LoRA (baseline)",  "lora",       LoRAConfig(r=config.r, alpha=config.alpha, target_modules=config.target_modules)),
        ("RoLoRA (kaiming)", "rolora",     _make_rolora_cfg(config, init_lora_A="kaiming")),
    ]
    if config.include_rolora_orthogonal_init:
        methods.append(("RoLoRA (ortho init)", "rolora", _make_rolora_cfg(config, init_lora_A="orthogonal")))
    methods.append(("RoLoRA + ortho reg", "rolora", _make_rolora_cfg(config, use_orthogonal_reg=True, orthogonal_reg_weight=1e-3)))
    if config.include_rolora_skew_symmetric and config.hidden_dim <= 128:
        methods.append(("RoLoRA (skew-sym)", "rolora", _make_rolora_cfg(config, skew_symmetric=True)))
    if config.include_cross_lora:
        methods.append(("CrossLoRA", "cross_lora", _make_cross_lora_cfg(config)))
    if config.include_nl_lora:
        methods.append(("NLLoRA", "nl_lora", _make_nl_lora_cfg(config)))
    if config.include_gram_lora:
        methods.append(("GramLoRA", "gram_lora", _make_gram_lora_cfg(config)))

    for name, kind, adapter_cfg in methods:
        if verbose:
            print(f"\n{'─'*50}\n  {name}\n{'─'*50}")

        model = make_base()
        if kind == "rolora":
            inject_rolora(model, adapter_cfg)
            rolora_cfg_trainer = adapter_cfg
        elif kind == "cross_lora":
            inject_cross_lora(model, adapter_cfg)
            rolora_cfg_trainer = None
        elif kind == "nl_lora":
            inject_nl_lora(model, adapter_cfg)
            rolora_cfg_trainer = None
        elif kind == "gram_lora":
            inject_gram_lora(model, adapter_cfg)
            rolora_cfg_trainer = None
        else:
            inject_lora(model, adapter_cfg)
            rolora_cfg_trainer = None

        trainer = Trainer(
            model=model, train_loader=train_loader, val_loader=val_loader,
            config=training_cfg, rolora_config=rolora_cfg_trainer, device=device,
        )

        t0 = time.time()
        history = trainer.train(verbose=verbose)
        runtime = time.time() - t0

        hs = _collect_hs(model, val_loader, device)
        all_metrics = compute_all_metrics(
            history_dict=history.to_dict(), model=model,
            hidden_states=hs, baseline_loss=baseline,
        )
        if hs is not None:
            all_metrics["representation_spread"]   = representation_spread(hs)
            all_metrics["representation_isotropy"] = representation_isotropy(hs)

        results.add_run(name=name, history=history.to_dict(),
                        metrics=all_metrics, runtime=runtime, hidden_states=hs)
        if verbose:
            print(f"  Done {runtime:.1f}s  val_loss={all_metrics.get('final_eval_loss', float('nan')):.4f}")

    return results


# ═══════════════════════════════════════════════════════════════════════════
# ── HuggingFace (real model) benchmark ────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class HFBenchmarkConfig:
    """
    Configuration for a real-model benchmark on a GPU cluster.

    The benchmark loads ``model_name_or_path``, injects each adapter
    variant, trains on ``dataset_path``, and compares perplexity,
    gradient stability, and representation geometry.

    Qwen 2.5 0.5B defaults are used when no values are specified.
    """

    # ── Model ──────────────────────────────────────────────────────────────
    model_name_or_path: str = "Qwen/Qwen2.5-0.5B-Instruct"
    """HuggingFace model name or local path."""

    dtype: str = "bfloat16"
    """Compute dtype: 'bfloat16' | 'float16' | 'float32'."""

    attn_implementation: str = "eager"
    """Attention backend: 'eager' | 'sdpa' | 'flash_attention_2'."""

    gradient_checkpointing: bool = True
    """Enable gradient checkpointing to save GPU memory."""

    torch_compile: bool = False
    """Enable torch.compile for faster training on Ampere+ GPUs."""

    # ── Dataset ────────────────────────────────────────────────────────────
    dataset_path: str = ""
    """Path to the training JSON or JSONL file (required)."""

    val_dataset_path: Optional[str] = None
    """Optional separate validation file.  If None, val_fraction is split."""

    val_fraction: float = 0.1
    """Fraction of training data held out for validation."""

    max_length: int = 512
    """Maximum token sequence length."""

    prompt_key: str = "prompt"
    """JSON field name for the user prompt."""

    completion_key: str = "completion"
    """JSON field name for the model completion."""

    use_chat_template: bool = True
    """Apply tokenizer.apply_chat_template (recommended for instruct models)."""

    mask_prompt_loss: bool = True
    """Only train on completion tokens."""

    # ── Adapter ────────────────────────────────────────────────────────────
    r: int = 16
    alpha: float = 32.0
    """Effective scale = alpha / r.  With r=16, alpha=32 → scale = 2."""

    dropout: float = 0.05

    target_modules: List[str] = field(
        default_factory=lambda: list(QWEN25_ATTN_MODULES)
    )
    """Qwen 2.5 attention projections by default."""

    # ── Geometry regularisation ────────────────────────────────────────────
    use_orthogonal_reg: bool = False
    orthogonal_reg_weight: float = 1e-4

    use_token_sep_reg: bool = False
    token_sep_reg_weight: float = 1e-3

    # ── Training ───────────────────────────────────────────────────────────
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    """Effective batch size = batch_size × gradient_accumulation_steps."""

    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.05
    eval_steps: int = 100
    log_steps: int = 10
    save_steps: int = 500
    output_dir: str = "./hf_benchmark_output"

    num_workers: int = 4
    pin_memory: bool = True

    # ── Benchmark variants ─────────────────────────────────────────────────
    include_lora:              bool = True
    include_rolora_kaiming:    bool = True
    include_rolora_orthogonal: bool = True
    include_rolora_ortho_reg:  bool = True
    include_cross_lora:        bool = True
    include_nl_lora:           bool = True
    include_gram_lora:         bool = True

    cross_lora_init_s: float = 0.01
    """Initial value of the learnable scale s for CrossLoRA and GramLoRA."""

    seed: int = 42


# ─────────────────────────────────────────────────────────────────────────────
# HF benchmark helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_model_and_tokenizer(cfg: HFBenchmarkConfig):
    """
    Load a HuggingFace model and tokenizer from ``cfg.model_name_or_path``.

    Applies dtype and attention implementation.  Returns (model, tokenizer).
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        raise ImportError("transformers is required: pip install transformers")

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map.get(cfg.dtype, torch.bfloat16)

    print(f"  Loading tokenizer from {cfg.model_name_or_path} …")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"  Loading model ({cfg.dtype}) …")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name_or_path,
        torch_dtype=dtype,
        attn_implementation=cfg.attn_implementation,
        trust_remote_code=True,
    )
    return model, tokenizer



@torch.no_grad()
def _hf_baseline_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
    n_batches: int = 10,
) -> float:
    """Evaluate the frozen base model loss (no adapter)."""
    model.eval()
    model.to(device)
    total, count = 0.0, 0
    amp_ctx = torch.autocast(device_type=device.type, dtype=dtype) if dtype else torch.no_grad()
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        with amp_ctx:
            out = model(**batch)
        if out.loss is not None:
            total += out.loss.item()
            count += 1
    return total / max(1, count)


@torch.no_grad()
def _collect_hf_hidden_states(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_batches: int = 3,
) -> Optional[torch.Tensor]:
    """Collect last-layer hidden states from a few validation batches."""
    model.eval()
    parts = []
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        out = model(**batch, output_hidden_states=True)
        if out.hidden_states:
            parts.append(out.hidden_states[-1].cpu().float())
    return torch.cat(parts, dim=0) if parts else None


def _make_hf_cross_lora_cfg(cfg: HFBenchmarkConfig) -> CrossLoRAConfig:
    return CrossLoRAConfig(
        r=cfg.r,
        init_s=cfg.cross_lora_init_s,
        dropout=cfg.dropout,
        target_modules=cfg.target_modules,
    )


def _make_hf_nl_lora_cfg(cfg: HFBenchmarkConfig) -> NLLoRAConfig:
    return NLLoRAConfig(r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout,
                        target_modules=cfg.target_modules)


def _make_hf_gram_lora_cfg(cfg: HFBenchmarkConfig) -> GramLoRAConfig:
    return GramLoRAConfig(r=cfg.r, init_s=cfg.cross_lora_init_s, dropout=cfg.dropout,
                          target_modules=cfg.target_modules)


def _make_hf_rolora_cfg(cfg: HFBenchmarkConfig, **overrides) -> RoLoRAConfig:
    base = dict(
        r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout,
        target_modules=cfg.target_modules,
        use_orthogonal_reg=cfg.use_orthogonal_reg,
        orthogonal_reg_weight=cfg.orthogonal_reg_weight,
        use_token_sep_reg=cfg.use_token_sep_reg,
        token_sep_reg_weight=cfg.token_sep_reg_weight,
    )
    base.update(overrides)
    return RoLoRAConfig(**base)


def _make_hf_training_cfg(cfg: HFBenchmarkConfig) -> HFTrainingConfig:
    return HFTrainingConfig(
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        num_epochs=cfg.num_epochs,
        batch_size=cfg.batch_size,
        max_grad_norm=cfg.max_grad_norm,
        warmup_ratio=cfg.warmup_ratio,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        eval_steps=cfg.eval_steps,
        log_steps=cfg.log_steps,
        save_steps=cfg.save_steps,
        output_dir=cfg.output_dir,
        use_amp=True,
        dtype=cfg.dtype,
        gradient_checkpointing=cfg.gradient_checkpointing,
        torch_compile=cfg.torch_compile,
        max_length=cfg.max_length,
        prompt_key=cfg.prompt_key,
        completion_key=cfg.completion_key,
        use_chat_template=cfg.use_chat_template,
        mask_prompt_loss=cfg.mask_prompt_loss,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main HF benchmark runner
# ─────────────────────────────────────────────────────────────────────────────

def run_hf_benchmark(
    config: Optional[HFBenchmarkConfig] = None,
    verbose: bool = True,
) -> BenchmarkResults:
    """
    Full GPU benchmark: RoLoRA variants vs standard LoRA on a HF model.

    Strategy
    ────────
    For each adapter method:
      1. Load a FRESH copy of the base model (avoids state leakage between runs).
      2. Inject the adapter.
      3. Train with HFTrainingConfig.
      4. Evaluate on the validation set.
      5. Collect representation geometry metrics.

    Loading the model fresh each time is the safest approach on a cluster
    where each run may take significant wall-clock time regardless.

    Parameters
    ----------
    config  : HFBenchmarkConfig.  Uses Qwen 2.5 0.5B defaults if None.
    verbose : print progress and metrics.

    Returns
    -------
    BenchmarkResults  — call .print_summary() and .plot() on the result.
    """
    if config is None:
        config = HFBenchmarkConfig()

    if not config.dataset_path:
        raise ValueError(
            "HFBenchmarkConfig.dataset_path must be set to a JSON / JSONL file."
        )

    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map.get(config.dtype, torch.bfloat16)

    if verbose:
        print("=" * 70)
        print(f"HF Benchmark: {config.model_name_or_path}")
        print(f"  device={device}  dtype={config.dtype}")
        print(f"  dataset={config.dataset_path}")
        print(f"  r={config.r}  alpha={config.alpha}  epochs={config.num_epochs}")
        print(f"  batch={config.batch_size}×acc{config.gradient_accumulation_steps}"
              f" = effective {config.batch_size * config.gradient_accumulation_steps}")
        print("=" * 70)

    # ── Load tokenizer once ───────────────────────────────────────────────
    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise ImportError("pip install transformers")

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path, trust_remote_code=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # ── Build dataloaders ─────────────────────────────────────────────────
    if verbose:
        print("\nBuilding dataloaders …")
    train_loader, val_loader = make_hf_dataloaders(
        tokenizer=tokenizer,
        dataset_path=config.dataset_path,
        val_dataset_path=config.val_dataset_path,
        val_fraction=config.val_fraction,
        max_length=config.max_length,
        prompt_key=config.prompt_key,
        completion_key=config.completion_key,
        use_chat_template=config.use_chat_template,
        mask_prompt_loss=config.mask_prompt_loss,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory and device.type == "cuda",
        seed=config.seed,
    )

    training_cfg = _make_hf_training_cfg(config)
    results = BenchmarkResults(config)

    # ── Define methods ────────────────────────────────────────────────────
    methods: List[Tuple[str, str, Any]] = []

    if config.include_lora:
        lora_cfg = LoRAConfig(
            r=config.r, alpha=config.alpha, dropout=config.dropout,
            target_modules=config.target_modules,
        )
        methods.append(("LoRA (baseline)", "lora", lora_cfg))

    if config.include_rolora_kaiming:
        methods.append(("RoLoRA (kaiming)", "rolora",
                        _make_hf_rolora_cfg(config, init_lora_A="kaiming")))

    if config.include_rolora_orthogonal:
        methods.append(("RoLoRA (ortho init)", "rolora",
                        _make_hf_rolora_cfg(config, init_lora_A="orthogonal")))

    if config.include_rolora_ortho_reg:
        methods.append(("RoLoRA + ortho reg", "rolora",
                        _make_hf_rolora_cfg(config,
                                            use_orthogonal_reg=True,
                                            orthogonal_reg_weight=1e-3)))

    if config.include_cross_lora:
        methods.append(("CrossLoRA", "cross_lora", _make_hf_cross_lora_cfg(config)))
    if config.include_nl_lora:
        methods.append(("NLLoRA", "nl_lora", _make_hf_nl_lora_cfg(config)))
    if config.include_gram_lora:
        methods.append(("GramLoRA", "gram_lora", _make_hf_gram_lora_cfg(config)))

    # ── Measure baseline ──────────────────────────────────────────────────
    if verbose:
        print("\nMeasuring baseline (untrained model) val loss …")
    baseline_model, _ = load_model_and_tokenizer(config)
    baseline_loss = _hf_baseline_loss(baseline_model, val_loader, device, dtype)
    baseline_ppl  = math.exp(min(baseline_loss, 20.0))
    if verbose:
        print(f"  Baseline val loss: {baseline_loss:.4f}  ppl: {baseline_ppl:.2f}")

    # Free baseline model memory
    del baseline_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    # ── Run each method ───────────────────────────────────────────────────
    for method_name, method_type, adapter_cfg in methods:
        if verbose:
            print(f"\n{'─'*60}")
            print(f"  Method: {method_name}")
            print(f"{'─'*60}")

        # Fresh model for every run
        model, _ = load_model_and_tokenizer(config)

        if method_type == "rolora":
            inject_rolora(model, adapter_cfg)
            rolora_cfg_trainer = adapter_cfg
        elif method_type == "cross_lora":
            inject_cross_lora(model, adapter_cfg)
            rolora_cfg_trainer = None
        elif method_type == "nl_lora":
            inject_nl_lora(model, adapter_cfg)
            rolora_cfg_trainer = None
        elif method_type == "gram_lora":
            inject_gram_lora(model, adapter_cfg)
            rolora_cfg_trainer = None
        else:
            inject_lora(model, adapter_cfg)
            rolora_cfg_trainer = None

        run_output_dir = os.path.join(config.output_dir, method_name.replace(" ", "_"))

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=training_cfg,
            rolora_config=rolora_cfg_trainer,
            device=device,
            dtype=dtype,
            gradient_checkpointing=config.gradient_checkpointing,
            torch_compile=config.torch_compile,
        )

        t0 = time.time()
        history = trainer.train(verbose=verbose)
        runtime = time.time() - t0

        # Collect hidden states for geometry metrics
        try:
            hs = _collect_hf_hidden_states(model, val_loader, device)
        except Exception:
            hs = None

        all_metrics = compute_all_metrics(
            history_dict=history.to_dict(),
            model=model,
            hidden_states=hs,
            baseline_loss=baseline_loss,
        )
        if hs is not None:
            all_metrics["representation_spread"]   = representation_spread(hs)
            all_metrics["representation_isotropy"] = representation_isotropy(hs)
        if "final_eval_loss" in all_metrics:
            all_metrics["perplexity"] = math.exp(
                min(all_metrics["final_eval_loss"], 20.0)
            )

        # Save adapter checkpoint + adapter-type marker config
        trainer.save_adapter(run_output_dir)
        trainer.save_history(run_output_dir)
        _save_adapter_marker(run_output_dir, method_type, adapter_cfg)

        results.add_run(
            name=method_name,
            history=history.to_dict(),
            metrics=all_metrics,
            runtime=runtime,
            hidden_states=hs,
        )

        if verbose:
            el = all_metrics.get("final_eval_loss", float("nan"))
            ppl = all_metrics.get("perplexity", math.exp(min(el, 20.0)))
            print(f"  Done {runtime:.1f}s  |  val_loss={el:.4f}  ppl={ppl:.2f}")

        # Free GPU memory between runs
        del model, trainer
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    return results


