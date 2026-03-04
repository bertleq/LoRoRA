"""
Load RoLoRA, LoRA, or CrossLoRA adapter checkpoints saved by the Trainer.

Checkpoint directory layout (produced by ``trainer.save_adapter(path)``):

    <checkpoint_dir>/
        adapter_weights.pt      — adapter-only state dict
        rolora_config.json      — present only for RoLoRA runs
        training_config.json    — training hyper-parameters

Adapter type is auto-detected from the checkpoint:
    rolora_config.json present  →  RoLoRA
    any key ending in ".scale"  →  CrossLoRA  (learnable scalar unique to CrossLoRA)
    otherwise                   →  LoRA

Usage
─────
    from rolora import load_adapter

    # Pass an already-loaded model
    model = load_adapter("benchmark_output/RoLoRA_(kaiming)/final", base_model=my_model)

    # Or let the loader fetch the base model from HuggingFace
    model = load_adapter(
        "benchmark_output/CrossLoRA/final",
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        dtype="bfloat16",
        device="cuda",
    )

    # Merge for inference — NOT supported for CrossLoRA (σ is input-dependent)
    model = load_adapter("benchmark_output/RoLoRA_(kaiming)/final", ..., merge=True)
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Union

import torch
import torch.nn as nn

from .config import CrossLoRAConfig, GramLoRAConfig, LoRAConfig, NLLoRAConfig, RoLoRAConfig
from .model import (
    inject_cross_lora,
    inject_gram_lora,
    inject_lora,
    inject_nl_lora,
    inject_rolora,
    load_adapter_state_dict,
    merge_adapter_weights,
)


def _load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _detect_adapter_type(checkpoint_dir: str, state_dict: dict) -> str:
    """
    Detect the adapter type from the checkpoint directory and weight keys.

    Priority (checked in order):
      1. rolora_config.json    →  "rolora"
      2. nlora_config.json     →  "nl_lora"
      3. gram_lora_config.json →  "gram_lora"
      4. any key ends ".scale" →  "cross_lora"  (CrossLoRA learnable scalar)
      5. otherwise             →  "lora"
    """
    if os.path.isfile(os.path.join(checkpoint_dir, "rolora_config.json")):
        return "rolora"
    if os.path.isfile(os.path.join(checkpoint_dir, "nlora_config.json")):
        return "nl_lora"
    if os.path.isfile(os.path.join(checkpoint_dir, "gram_lora_config.json")):
        return "gram_lora"
    if any(k.endswith(".scale") for k in state_dict):
        return "cross_lora"
    return "lora"


def _build_rolora_config(cfg: dict) -> RoLoRAConfig:
    known = set(RoLoRAConfig.__dataclass_fields__)
    return RoLoRAConfig(**{k: v for k, v in cfg.items() if k in known})


def _build_lora_config(weights: dict, training_cfg: dict) -> LoRAConfig:
    """Infer LoRAConfig from weight key shapes (no config file saved for LoRA)."""
    target_modules: list[str] = []
    r = 4

    for key in weights:
        if key.endswith(".lora_A"):
            leaf = key.split(".")[-2]
            if leaf not in target_modules:
                target_modules.append(leaf)
            r = weights[key].shape[0]   # lora_A: (r, in_features)

    alpha = training_cfg.get("alpha", float(r))
    return LoRAConfig(r=r, alpha=alpha, target_modules=target_modules)


def _build_nl_lora_config(weights: dict, cfg: dict) -> NLLoRAConfig:
    """Infer NLLoRAConfig from nlora_config.json and weight keys."""
    known = set(NLLoRAConfig.__dataclass_fields__)
    if cfg:
        return NLLoRAConfig(**{k: v for k, v in cfg.items() if k in known})
    # Fallback: infer from weights
    target_modules: list[str] = []
    r = 4
    for key in weights:
        if key.endswith(".lora_A"):
            leaf = key.split(".")[-2]
            if leaf not in target_modules:
                target_modules.append(leaf)
            r = weights[key].shape[0]
    return NLLoRAConfig(r=r, target_modules=target_modules)


def _build_gram_lora_config(weights: dict, cfg: dict) -> GramLoRAConfig:
    """Infer GramLoRAConfig from gram_lora_config.json and weight keys."""
    known = set(GramLoRAConfig.__dataclass_fields__)
    if cfg:
        return GramLoRAConfig(**{k: v for k, v in cfg.items() if k in known})
    # Fallback: infer from weights
    target_modules: list[str] = []
    r = 4
    init_s = 0.01
    for key in weights:
        if key.endswith(".lora_A"):
            leaf = key.split(".")[-2]
            if leaf not in target_modules:
                target_modules.append(leaf)
            r = weights[key].shape[0]
        elif key.endswith(".scale"):
            init_s = float(weights[key])
    return GramLoRAConfig(r=r, init_s=abs(init_s) or 0.01, target_modules=target_modules)


def _build_cross_lora_config(weights: dict) -> CrossLoRAConfig:
    """Infer CrossLoRAConfig from weight keys (no config file saved for CrossLoRA)."""
    target_modules: list[str] = []
    r = 4
    init_s = 0.01

    for key in weights:
        if key.endswith(".lora_A"):
            leaf = key.split(".")[-2]
            if leaf not in target_modules:
                target_modules.append(leaf)
            r = weights[key].shape[0]   # lora_A: (r, in_features)
        elif key.endswith(".scale"):
            # Restore the actual trained value of s as init_s
            init_s = float(weights[key])

    return CrossLoRAConfig(r=r, init_s=abs(init_s) or 0.01, target_modules=target_modules)


def load_adapter(
    checkpoint_dir: str,
    base_model: Union[str, nn.Module],
    *,
    device: Union[str, torch.device] = "cpu",
    dtype: str = "bfloat16",
    merge: bool = False,
) -> nn.Module:
    """
    Reconstruct a fine-tuned model from an adapter checkpoint.

    Parameters
    ----------
    checkpoint_dir
        Directory written by ``trainer.save_adapter()``.  Must contain
        ``adapter_weights.pt``; may also contain ``rolora_config.json`` and
        ``training_config.json``.
    base_model
        Either an HF model-name / local path (str) — the base model is then
        downloaded and loaded — or a pre-loaded ``nn.Module``.
    device
        Target device after loading.  Ignored when *base_model* is an
        ``nn.Module`` (move the model yourself beforehand).
    dtype
        Compute dtype used when loading the HF model from a string.
        One of ``"bfloat16"``, ``"float16"``, ``"float32"``.
    merge
        If ``True``, merge adapter weights into the base after loading.
        The returned model has no separate adapter layers and is ready for
        fast inference (or ``model.save_pretrained()``).

    Returns
    -------
    nn.Module — base model with adapter injected (and optionally merged).
    """
    checkpoint_dir = os.path.abspath(checkpoint_dir)

    # ── Validate checkpoint ───────────────────────────────────────────────
    weights_path = os.path.join(checkpoint_dir, "adapter_weights.pt")
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"No adapter_weights.pt found in {checkpoint_dir!r}.\n"
            "Expected a directory produced by trainer.save_adapter()."
        )

    # ── Load weights first (needed for type detection) ────────────────────
    state_dict: dict = torch.load(weights_path, map_location="cpu", weights_only=True)

    # ── Detect adapter type ───────────────────────────────────────────────
    adapter_type = _detect_adapter_type(checkpoint_dir, state_dict)

    rolora_cfg_path    = os.path.join(checkpoint_dir, "rolora_config.json")
    nlora_cfg_path     = os.path.join(checkpoint_dir, "nlora_config.json")
    gram_cfg_path      = os.path.join(checkpoint_dir, "gram_lora_config.json")
    training_cfg_path  = os.path.join(checkpoint_dir, "training_config.json")

    rolora_cfg_dict   = _load_json(rolora_cfg_path)   if os.path.isfile(rolora_cfg_path)   else {}
    nlora_cfg_dict    = _load_json(nlora_cfg_path)    if os.path.isfile(nlora_cfg_path)    else {}
    gram_cfg_dict     = _load_json(gram_cfg_path)     if os.path.isfile(gram_cfg_path)     else {}
    training_cfg_dict = _load_json(training_cfg_path) if os.path.isfile(training_cfg_path) else {}

    # Only LoRA supports merge; warn and skip for all others
    _no_merge_types = {"cross_lora", "nl_lora", "gram_lora", "rolora"}
    if merge and adapter_type in _no_merge_types:
        warnings.warn(
            f"merge=True is not supported for {adapter_type!r} (the forward pass is "
            "input-dependent — no closed-form ΔW exists).  Loading without merging.",
            UserWarning,
            stacklevel=2,
        )
        merge = False

    # Map to torch.dtype
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16":  torch.float16,
        "float32":  torch.float32,
    }
    torch_dtype = dtype_map.get(dtype, torch.bfloat16)
    device = torch.device(device)

    # ── Load or accept the base model ─────────────────────────────────────
    if isinstance(base_model, str):
        try:
            from transformers import AutoModelForCausalLM
        except ImportError:
            raise ImportError("pip install transformers")

        print(f"Loading base model {base_model!r} ({dtype}) …")
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        ).to(device)
    else:
        model = base_model

    # ── Build adapter config and inject ───────────────────────────────────
    if adapter_type == "rolora":
        adapter_cfg = _build_rolora_config(rolora_cfg_dict)
        inject_rolora(model, adapter_cfg)
        print(
            f"Injected RoLoRA  r={adapter_cfg.r}  "
            f"alpha={adapter_cfg.alpha}  "
            f"modules={adapter_cfg.target_modules}"
        )
    elif adapter_type == "nl_lora":
        adapter_cfg = _build_nl_lora_config(state_dict, nlora_cfg_dict)
        inject_nl_lora(model, adapter_cfg)
        print(
            f"Injected NLLoRA  r={adapter_cfg.r}  "
            f"alpha={adapter_cfg.alpha}  "
            f"modules={adapter_cfg.target_modules}"
        )
    elif adapter_type == "cross_lora":
        adapter_cfg = _build_cross_lora_config(state_dict)
        inject_cross_lora(model, adapter_cfg)
        print(
            f"Injected CrossLoRA  r={adapter_cfg.r}  "
            f"init_s={adapter_cfg.init_s}  "
            f"modules={adapter_cfg.target_modules}"
        )
    elif adapter_type == "gram_lora":
        adapter_cfg = _build_gram_lora_config(state_dict, gram_cfg_dict)
        inject_gram_lora(model, adapter_cfg)
        print(
            f"Injected GramLoRA  r={adapter_cfg.r}  "
            f"init_s={adapter_cfg.init_s}  "
            f"modules={adapter_cfg.target_modules}"
        )
    else:
        adapter_cfg = _build_lora_config(state_dict, training_cfg_dict)
        inject_lora(model, adapter_cfg)
        print(
            f"Injected LoRA  r={adapter_cfg.r}  "
            f"alpha={adapter_cfg.alpha}  "
            f"modules={adapter_cfg.target_modules}"
        )

    # ── Restore weights ───────────────────────────────────────────────────
    load_adapter_state_dict(model, state_dict)
    print(f"Loaded adapter weights from {checkpoint_dir!r}")

    # ── Optional merge ────────────────────────────────────────────────────
    if merge:
        merge_adapter_weights(model)
        print("Adapter merged into base weights (ready for deployment).")

    return model
