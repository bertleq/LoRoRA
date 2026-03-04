"""
RoLoRA — Rotational LoRA with tanh stabilisation.

    W_eff = W (I + α/r · A @ tanh(B))

Quick start (real model)
─────────────────────────
    from rolora import RoLoRAConfig, inject_rolora, QWEN25_TARGET_MODULES

    config = RoLoRAConfig(r=16, alpha=32, target_modules=list(QWEN25_TARGET_MODULES))
    model  = inject_rolora(my_model, config)

Quick start (synthetic / test)
───────────────────────────────
    from rolora import RoLoRAConfig, inject_rolora, print_trainable_params

    config = RoLoRAConfig(r=4, alpha=4, target_modules=["q_proj", "v_proj"])
    model  = inject_rolora(my_model, config)
    print_trainable_params(model)
"""

from .config import (
    CrossLoRAConfig,
    GramLoRAConfig,
    HFTrainingConfig,
    LoRAConfig,
    NLLoRAConfig,
    QWEN25_ALL_MODULES,
    QWEN25_ATTN_MODULES,
    QWEN25_TARGET_MODULES,
    RoLoRAConfig,
    TrainingConfig,
)
from .layers import CrossLoRALinear, GramLoRALinear, LoRALinear, NLLoRALinear, RoLoRALinear
from .losses import (
    compute_geometry_loss,
    decorrelation_reg,
    orthogonal_reg,
    representation_entropy_reg,
    semantic_tube_reg,
    spectral_reg,
    token_separation_reg,
)
from .load import load_adapter
from .model import (
    adapter_summary,
    get_adapter_state_dict,
    inject_cross_lora,
    inject_gram_lora,
    inject_lora,
    inject_nl_lora,
    inject_rolora,
    load_adapter_state_dict,
    merge_adapter_weights,
    print_trainable_params,
    unmerge_adapter_weights,
)

__all__ = [
    # Config
    "RoLoRAConfig",
    "LoRAConfig",
    "NLLoRAConfig",
    "CrossLoRAConfig",
    "GramLoRAConfig",
    "TrainingConfig",
    "HFTrainingConfig",
    # Qwen 2.5 presets
    "QWEN25_TARGET_MODULES",
    "QWEN25_ATTN_MODULES",
    "QWEN25_ALL_MODULES",
    # Layers
    "RoLoRALinear",
    "LoRALinear",
    "NLLoRALinear",
    "CrossLoRALinear",
    "GramLoRALinear",
    # Injection & loading
    "inject_rolora",
    "inject_lora",
    "inject_nl_lora",
    "inject_cross_lora",
    "inject_gram_lora",
    "merge_adapter_weights",
    "unmerge_adapter_weights",
    "load_adapter",
    # Diagnostics
    "print_trainable_params",
    "adapter_summary",
    "get_adapter_state_dict",
    "load_adapter_state_dict",
    # Losses
    "spectral_reg",
    "orthogonal_reg",
    "decorrelation_reg",
    "token_separation_reg",
    "representation_entropy_reg",
    "semantic_tube_reg",
    "compute_geometry_loss",
]
