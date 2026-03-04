"""
Configuration dataclasses for RoLoRA and baseline LoRA.

RoLoRA formula:  output = W(I + alpha/r · A @ tanh(B)) x + bias
Standard LoRA:   output = (W + alpha/r · B_lora @ A_lora) x + bias

Key differences:
  - tanh bounds the low-rank update → numerical stability
  - Right-multiplication by (I + delta) has a rotation-like structure
  - A acts on the input space; the update is "aware" of W's column structure
  - Gradient through tanh provides automatic dampening when B saturates
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Qwen 2.5 target-module presets
# ─────────────────────────────────────────────────────────────────────────────

QWEN25_ATTN_MODULES: Tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj",
)
"""Attention-only target modules for Qwen 2.5 (safer, fewer params)."""

QWEN25_ALL_MODULES: Tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)
"""Attention + FFN target modules for Qwen 2.5 (more expressive)."""

# Default used by RoLoRAConfig / LoRAConfig when targeting Qwen 2.5
QWEN25_TARGET_MODULES: Tuple[str, ...] = QWEN25_ATTN_MODULES


# ─────────────────────────────────────────────────────────────────────────────
# Adapter configs
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RoLoRAConfig:
    """
    Configuration for RoLoRA: W(I + alpha/r · A @ tanh(B)).

    Key design differences from standard LoRA:
      - tanh activation bounds the low-rank update (stability)
      - Right-multiplication by (I + delta) is rotation-like
      - A acts on input space, preserving output structure
    """

    # ── Rank & scaling ──────────────────────────────────────────────────────
    r: int = 4
    """Low-rank dimension.  Larger r → more expressive but more parameters."""

    alpha: float = 1.0
    """Scaling numerator.  Effective scale = alpha / r."""

    dropout: float = 0.0
    """Dropout applied to the intermediate low-rank representation."""

    # ── Target modules ──────────────────────────────────────────────────────
    target_modules: List[str] = field(
        default_factory=lambda: list(QWEN25_ATTN_MODULES)
    )
    """Which nn.Linear module *names* to replace."""

    bias: str = "none"
    """Which biases to train: 'none' | 'all' | 'lora_only'."""

    # ── Skew-symmetric / rotational mode ───────────────────────────────────
    skew_symmetric: bool = False
    """Antisymmetrise A @ tanh(B) for a true Cayley-like rotation update.
    WARNING: materialises an (in × in) matrix — only use for small in_features."""

    # ── Geometry regularisation ─────────────────────────────────────────────
    use_spectral_reg: bool = False
    spectral_reg_weight: float = 1e-4
    """Penalise σ_max(A) · σ_max(tanh(B)) to bound the update's spectral norm."""

    use_orthogonal_reg: bool = False
    orthogonal_reg_weight: float = 1e-4
    """Penalise ||A^T A - I||_F² to keep A's columns orthonormal."""

    use_decorrelation_reg: bool = False
    decorrelation_reg_weight: float = 1e-4
    """Penalise off-diagonal entries of the column-normalised Gram matrix."""

    use_token_sep_reg: bool = False
    token_sep_reg_weight: float = 1e-3
    """Penalise high pairwise cosine similarity between token hidden states.
    Helps reduce hallucinations caused by token confusion."""

    use_stp_reg: bool = False
    stp_reg_weight: float = 1.0
    """Semantic Tube Prediction regulariser (STP, arXiv:2602.22617).
    Penalises 1 − cos(h_t − h_r, h_r − h_s) for random triplets s < r < t,
    forcing hidden-state trajectories to lie on locally-linear geodesics.
    Reduces trajectory collisions and improves data efficiency."""

    # ── Initialisation ──────────────────────────────────────────────────────
    init_lora_A: str = "kaiming"
    """How to initialise A: 'kaiming' | 'orthogonal' | 'gaussian'."""

    init_lora_B: str = "zeros"
    """How to initialise B: 'zeros' (recommended) | 'gaussian_small'."""

    def __post_init__(self) -> None:
        if self.r <= 0:
            raise ValueError(f"r must be positive, got {self.r}")
        if self.alpha <= 0:
            raise ValueError(f"alpha must be positive, got {self.alpha}")
        if self.bias not in ("none", "all", "lora_only"):
            raise ValueError(f"bias must be 'none', 'all', or 'lora_only'")
        if self.init_lora_A not in ("kaiming", "orthogonal", "gaussian"):
            raise ValueError(f"init_lora_A must be 'kaiming', 'orthogonal', or 'gaussian'")
        if self.init_lora_B not in ("zeros", "gaussian_small"):
            raise ValueError(f"init_lora_B must be 'zeros' or 'gaussian_small'")


@dataclass
class CrossLoRAConfig:
    """
    Configuration for CrossLoRA.

    Forward:
        output = W·x + s·A·σ(B·x/√r) + s²·(A·σ(B·x/√r) @ W) @ W^T

    s is a learnable scalar initialised to init_s.  The s² cross-term keeps
    W-amplification negligible early in training and grows as s is learned.
    """

    r: int = 16
    """Low-rank dimension."""

    init_s: float = 0.01
    """Initial value of the learnable scale s.  Keep small (0.001–0.1) so that
    s² is negligible at the start and the cross-term activates gradually."""

    dropout: float = 0.0

    target_modules: List[str] = field(
        default_factory=lambda: list(QWEN25_ATTN_MODULES)
    )

    bias: str = "none"

    def __post_init__(self) -> None:
        if self.r <= 0:
            raise ValueError(f"r must be positive, got {self.r}")
        if self.init_s <= 0:
            raise ValueError(f"init_s must be positive, got {self.init_s}")
        if self.bias not in ("none", "all", "lora_only"):
            raise ValueError(f"bias must be 'none', 'all', or 'lora_only'")


@dataclass
class GramLoRAConfig:
    """Configuration for GramLoRA: CrossLoRA without nonlinearity.

    Forward: W·x + s·lora_B·(lora_A·x/√r) + s²·(adapter @ W)@W^T

    Equivalent to LoRA (scaled by s/√r) plus a Gram-matrix-amplified cross-term
    that routes the update through W's learned feature directions.
    Same hyperparameters as CrossLoRAConfig.
    """

    r: int = 16
    init_s: float = 0.01
    dropout: float = 0.0
    target_modules: List[str] = field(
        default_factory=lambda: list(QWEN25_ATTN_MODULES)
    )
    bias: str = "none"

    def __post_init__(self) -> None:
        if self.r <= 0:
            raise ValueError(f"r must be positive, got {self.r}")
        if self.init_s <= 0:
            raise ValueError(f"init_s must be positive, got {self.init_s}")
        if self.bias not in ("none", "all", "lora_only"):
            raise ValueError(f"bias must be 'none', 'all', or 'lora_only'")


@dataclass
class LoRAConfig:
    """Configuration for standard LoRA (W + alpha/r · B_lora @ A_lora)."""

    r: int = 4
    alpha: float = 1.0
    dropout: float = 0.0
    target_modules: List[str] = field(
        default_factory=lambda: list(QWEN25_ATTN_MODULES)
    )
    bias: str = "none"

    def __post_init__(self) -> None:
        if self.r <= 0:
            raise ValueError(f"r must be positive, got {self.r}")
        if self.alpha <= 0:
            raise ValueError(f"alpha must be positive, got {self.alpha}")


@dataclass
class NLLoRAConfig:
    """Configuration for NLLoRA: W·x + (α/r)·lora_B·tanh(lora_A·x/√r).

    Same hyperparameters as LoRAConfig but with a tanh nonlinearity between
    the two low-rank matrices, making the update a nonlinear function of x.
    """

    r: int = 4
    alpha: float = 1.0
    dropout: float = 0.0
    target_modules: List[str] = field(
        default_factory=lambda: list(QWEN25_ATTN_MODULES)
    )
    bias: str = "none"

    def __post_init__(self) -> None:
        if self.r <= 0:
            raise ValueError(f"r must be positive, got {self.r}")
        if self.alpha <= 0:
            raise ValueError(f"alpha must be positive, got {self.alpha}")


# ─────────────────────────────────────────────────────────────────────────────
# Training configs
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    """Hyperparameters for the training pipeline (CPU-compatible baseline)."""

    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    num_epochs: int = 3
    batch_size: int = 8
    max_grad_norm: float = 1.0

    warmup_ratio: float = 0.1
    """Fraction of total steps used for linear LR warm-up."""

    gradient_accumulation_steps: int = 1
    """Accumulate gradients over N batches before stepping the optimiser.
    Effective batch size = batch_size × gradient_accumulation_steps."""

    eval_steps: int = 100
    log_steps: int = 10
    output_dir: str = "./output"
    seed: int = 42

    use_amp: bool = False
    """Automatic mixed-precision (requires CUDA fp16/bf16 support)."""


@dataclass
class HFTrainingConfig(TrainingConfig):
    """
    Training config for GPU-cluster fine-tuning of HuggingFace models.

    Inherits all fields from TrainingConfig and adds GPU-specific options.

    Recommended defaults for Qwen 2.5 0.5B on a modern GPU (A100/H100):
        dtype                  = "bfloat16"
        gradient_checkpointing = True
        batch_size             = 4
        gradient_accumulation_steps = 8   # effective batch = 32
        learning_rate          = 2e-4
        use_amp                = True
    """

    # ── Data ───────────────────────────────────────────────────────────────
    max_length: int = 512
    """Maximum token sequence length for input + completion."""

    prompt_key: str = "prompt"
    """JSON field name for the user prompt."""

    completion_key: str = "completion"
    """JSON field name for the model completion."""

    use_chat_template: bool = True
    """Apply the tokenizer's chat template (recommended for instruct models)."""

    mask_prompt_loss: bool = True
    """Only train on completion tokens (set prompt labels to -100)."""

    # ── Model ──────────────────────────────────────────────────────────────
    dtype: str = "bfloat16"
    """Model computation dtype: 'bfloat16' | 'float16' | 'float32'."""

    attn_implementation: str = "eager"
    """Attention backend: 'eager' | 'sdpa' | 'flash_attention_2'.
    flash_attention_2 requires pip install flash-attn and a Turing+ GPU."""

    gradient_checkpointing: bool = True
    """Trade compute for memory by recomputing activations on the backward pass."""

    torch_compile: bool = False
    """Wrap model with torch.compile for faster iteration on Ampere+ GPUs.
    Adds a one-time compilation overhead (~1 min) before training starts."""

    # ── Checkpointing ──────────────────────────────────────────────────────
    save_steps: int = 500
    """Save adapter checkpoint every N optimiser steps."""

    save_total_limit: int = 3
    """Maximum number of adapter checkpoints to keep."""

    # ── Evaluation ─────────────────────────────────────────────────────────
    report_perplexity: bool = True
    """Also log exp(loss) as perplexity during evaluation."""

    num_workers: int = 4
    """DataLoader worker processes."""

    pin_memory: bool = True
    """Pin tensors to page-locked memory (speeds GPU data transfer)."""

    def torch_dtype(self):
        """Return the torch dtype corresponding to the ``dtype`` string."""
        mapping = {
            "bfloat16": torch.bfloat16,
            "float16":  torch.float16,
            "float32":  torch.float32,
        }
        try:
            import torch
            return mapping.get(self.dtype, torch.bfloat16)
        except ImportError:
            return None


# Lazy import to avoid circular deps at module load
try:
    import torch  # noqa: F401 — needed for HFTrainingConfig.torch_dtype()
except ImportError:
    pass
