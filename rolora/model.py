"""
Utilities for injecting RoLoRA / LoRA adapters into arbitrary nn.Module models.

Usage
─────
    from rolora.config import RoLoRAConfig
    from rolora.model import inject_rolora, print_trainable_params

    config = RoLoRAConfig(r=8, alpha=16, target_modules=["q_proj", "v_proj"])
    model  = inject_rolora(my_model, config)
    print_trainable_params(model)
"""

from __future__ import annotations

from typing import Union

import torch
import torch.nn as nn

from .config import CrossLoRAConfig, GramLoRAConfig, LoRAConfig, NLLoRAConfig, RoLoRAConfig
from .layers import CrossLoRALinear, GramLoRALinear, LoRALinear, NLLoRALinear, RoLoRALinear


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_parent_and_attr(model: nn.Module, full_name: str):
    """Given 'a.b.c', return (model.a.b, 'c')."""
    parts = full_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _name_matches(module_name: str, target_modules) -> bool:
    """True if any target string is contained in the module's full name."""
    return any(target in module_name for target in target_modules)


_ADAPTER_TYPES = (RoLoRALinear, LoRALinear, NLLoRALinear, CrossLoRALinear, GramLoRALinear)


def _set_bias_trainable(model: nn.Module, bias_mode: str) -> None:
    """Unfreeze biases according to mode: 'none' | 'all' | 'lora_only'."""
    if bias_mode == "none":
        return
    for name, param in model.named_parameters():
        if "bias" not in name:
            continue
        is_lora_bias = any(
            isinstance(m, _ADAPTER_TYPES)
            for m in model.modules()
            if hasattr(m, "bias") and m.bias is param
        )
        if bias_mode == "all":
            param.requires_grad_(True)
        elif bias_mode == "lora_only" and is_lora_bias:
            param.requires_grad_(True)


# ─────────────────────────────────────────────────────────────────────────────
# Public injection functions
# ─────────────────────────────────────────────────────────────────────────────

def inject_rolora(model: nn.Module, config: RoLoRAConfig) -> nn.Module:
    """
    Replace target nn.Linear modules with RoLoRALinear in-place.

    Steps
    ─────
    1. Freeze all parameters.
    2. Walk named_modules; replace matching nn.Linear layers.
    3. Apply bias training mode.

    Returns the modified model (same object, modified in place).
    """
    # Step 1: freeze everything
    for param in model.parameters():
        param.requires_grad_(False)

    # Step 2: replace matching linears
    replaced = 0
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not _name_matches(full_name, config.target_modules):
            continue

        parent, attr = _get_parent_and_attr(model, full_name)
        new_layer = RoLoRALinear.from_linear(
            module,
            r=config.r,
            alpha=config.alpha,
            dropout=config.dropout,
            skew_symmetric=config.skew_symmetric,
            init_A=config.init_lora_A,
            init_B=config.init_lora_B,
        )
        setattr(parent, attr, new_layer)
        replaced += 1

    if replaced == 0:
        import warnings
        warnings.warn(
            f"inject_rolora: no nn.Linear matched target_modules={config.target_modules}. "
            "Check that your module names are correct.",
            UserWarning,
            stacklevel=2,
        )

    # Step 3: bias mode
    _set_bias_trainable(model, config.bias)

    return model


def inject_cross_lora(model: nn.Module, config: CrossLoRAConfig) -> nn.Module:
    """
    Replace target nn.Linear modules with CrossLoRALinear in-place.

    CrossLoRA forward:
        output = W·x + s·A·σ(B·x/√r) + s²·(A·σ(B·x/√r) @ W) @ W^T

    Same API as inject_rolora / inject_lora for easy comparison.
    """
    for param in model.parameters():
        param.requires_grad_(False)

    replaced = 0
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not _name_matches(full_name, config.target_modules):
            continue

        parent, attr = _get_parent_and_attr(model, full_name)
        new_layer = CrossLoRALinear.from_linear(
            module,
            r=config.r,
            init_s=config.init_s,
            dropout=config.dropout,
        )
        setattr(parent, attr, new_layer)
        replaced += 1

    if replaced == 0:
        import warnings
        warnings.warn(
            f"inject_cross_lora: no nn.Linear matched target_modules={config.target_modules}.",
            UserWarning,
            stacklevel=2,
        )

    _set_bias_trainable(model, config.bias)
    return model


def inject_lora(model: nn.Module, config: LoRAConfig) -> nn.Module:
    """
    Replace target nn.Linear modules with LoRALinear (standard LoRA) in-place.

    Same API as inject_rolora for easy A/B comparison.
    """
    for param in model.parameters():
        param.requires_grad_(False)

    replaced = 0
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not _name_matches(full_name, config.target_modules):
            continue

        parent, attr = _get_parent_and_attr(model, full_name)
        new_layer = LoRALinear.from_linear(
            module,
            r=config.r,
            alpha=config.alpha,
            dropout=config.dropout,
        )
        setattr(parent, attr, new_layer)
        replaced += 1

    if replaced == 0:
        import warnings
        warnings.warn(
            f"inject_lora: no nn.Linear matched target_modules={config.target_modules}.",
            UserWarning,
            stacklevel=2,
        )

    _set_bias_trainable(model, config.bias)
    return model


def inject_nl_lora(model: nn.Module, config: NLLoRAConfig) -> nn.Module:
    """
    Replace target nn.Linear modules with NLLoRALinear in-place.

    NLLoRA = LoRA with tanh nonlinearity: W·x + (α/r)·B·tanh(A·x/√r).
    """
    for param in model.parameters():
        param.requires_grad_(False)

    replaced = 0
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not _name_matches(full_name, config.target_modules):
            continue

        parent, attr = _get_parent_and_attr(model, full_name)
        new_layer = NLLoRALinear.from_linear(
            module,
            r=config.r,
            alpha=config.alpha,
            dropout=config.dropout,
        )
        setattr(parent, attr, new_layer)
        replaced += 1

    if replaced == 0:
        import warnings
        warnings.warn(
            f"inject_nl_lora: no nn.Linear matched target_modules={config.target_modules}.",
            UserWarning,
            stacklevel=2,
        )

    _set_bias_trainable(model, config.bias)
    return model


def inject_gram_lora(model: nn.Module, config: GramLoRAConfig) -> nn.Module:
    """
    Replace target nn.Linear modules with GramLoRALinear in-place.

    GramLoRA = CrossLoRA without nonlinearity: W·x + s·B·(A·x/√r) + s²·W·W^T·adapter.
    """
    for param in model.parameters():
        param.requires_grad_(False)

    replaced = 0
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not _name_matches(full_name, config.target_modules):
            continue

        parent, attr = _get_parent_and_attr(model, full_name)
        new_layer = GramLoRALinear.from_linear(
            module,
            r=config.r,
            init_s=config.init_s,
            dropout=config.dropout,
        )
        setattr(parent, attr, new_layer)
        replaced += 1

    if replaced == 0:
        import warnings
        warnings.warn(
            f"inject_gram_lora: no nn.Linear matched target_modules={config.target_modules}.",
            UserWarning,
            stacklevel=2,
        )

    _set_bias_trainable(model, config.bias)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Merge / unmerge helpers
# ─────────────────────────────────────────────────────────────────────────────

def merge_adapter_weights(model: nn.Module) -> nn.Module:
    """Merge adapter weights into base weights (for inference).

    Only LoRALinear supports merging; all other adapter types will emit a warning
    and skip.
    """
    for module in model.modules():
        if isinstance(module, _ADAPTER_TYPES):
            module.merge_weights()
    return model


def unmerge_adapter_weights(model: nn.Module) -> nn.Module:
    """Unmerge all adapters (restores separate base + adapter weights)."""
    for module in model.modules():
        if isinstance(module, _ADAPTER_TYPES):
            module.unmerge_weights()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def print_trainable_params(model: nn.Module, verbose: bool = True) -> dict:
    """
    Count and optionally print trainable vs frozen parameters.

    Returns
    -------
    dict with keys 'trainable', 'total', 'fraction'.
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    fraction = trainable / total if total > 0 else 0.0

    if verbose:
        print(f"Trainable parameters : {trainable:>12,}")
        print(f"Total parameters     : {total:>12,}")
        print(f"Trainable fraction   : {fraction:>11.4%}")

    return {"trainable": trainable, "total": total, "fraction": fraction}


def get_adapter_state_dict(model: nn.Module) -> dict:
    """
    Extract only the adapter (trainable) parameters.

    Useful for saving checkpoints without the frozen base weights.
    """
    return {
        name: param.data.clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def load_adapter_state_dict(model: nn.Module, state_dict: dict) -> None:
    """Load adapter parameters from a previously saved state dict."""
    missing, unexpected = [], []
    model_params = dict(model.named_parameters())
    for key, value in state_dict.items():
        if key in model_params:
            model_params[key].data.copy_(value)
        else:
            unexpected.append(key)
    if unexpected:
        import warnings
        warnings.warn(f"Unexpected keys in adapter state dict: {unexpected}", UserWarning)


def adapter_summary(model: nn.Module) -> str:
    """
    Return a human-readable summary of all adapter layers.
    """
    _kind_map = {
        RoLoRALinear:   "RoLoRA",
        LoRALinear:     "LoRA",
        NLLoRALinear:   "NLLoRA",
        CrossLoRALinear:"CrossLoRA",
        GramLoRALinear: "GramLoRA",
    }
    lines = ["Adapter layer summary", "=" * 60]
    total_trainable = 0
    for name, module in model.named_modules():
        kind = _kind_map.get(type(module))
        if kind is None:
            continue
        counts = module.parameter_count()
        total_trainable += counts["trainable"]
        lines.append(
            f"  [{kind}] {name:<40}  "
            f"trainable={counts['trainable']:>7,}  "
            f"frozen={counts['frozen']:>10,}"
        )
    lines.append("=" * 60)
    lines.append(f"  Total trainable adapter params: {total_trainable:,}")
    return "\n".join(lines)
