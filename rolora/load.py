"""
Load RoLoRA or LoRA adapter checkpoints saved by the Trainer.

Checkpoint directory layout (produced by ``trainer.save_adapter(path)``):

    <checkpoint_dir>/
        adapter_weights.pt      — adapter-only state dict
        rolora_config.json      — present only for RoLoRA runs
        training_config.json    — training hyper-parameters

Usage
─────
    from rolora import load_adapter

    # Pass an already-loaded model
    model = load_adapter("benchmark_output/RoLoRA_(kaiming)/final", base_model=my_model)

    # Or let the loader fetch the base model from HuggingFace
    model = load_adapter(
        "benchmark_output/RoLoRA_(kaiming)/final",
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        dtype="bfloat16",
        device="cuda",
        merge=False,     # keep adapter separate (default)
    )

    # Merge for inference (no adapter overhead)
    model = load_adapter(..., merge=True)
"""

from __future__ import annotations

import json
import os
from typing import Union

import torch
import torch.nn as nn

from .config import LoRAConfig, RoLoRAConfig
from .model import (
    inject_lora,
    inject_rolora,
    load_adapter_state_dict,
    merge_adapter_weights,
)


def _load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _detect_adapter_type(checkpoint_dir: str) -> str:
    """Return 'rolora' if rolora_config.json is present, else 'lora'."""
    if os.path.isfile(os.path.join(checkpoint_dir, "rolora_config.json")):
        return "rolora"
    return "lora"


def _build_rolora_config(cfg: dict) -> RoLoRAConfig:
    # Only pass fields that RoLoRAConfig actually accepts
    known = {f for f in RoLoRAConfig.__dataclass_fields__}
    return RoLoRAConfig(**{k: v for k, v in cfg.items() if k in known})


def _build_lora_config(weights: dict, training_cfg: dict) -> LoRAConfig:
    """
    LoRA checkpoints do not carry a separate config file.
    Infer r and target_modules from the saved weight keys.

    Weight keys look like:  "model.layers.0.self_attn.q_proj.lora_A"
    target_modules = unique leaf module names that carry a lora_A key.
    r = first lora_A weight's last dimension.
    """
    target_modules: list[str] = []
    r = 4
    alpha = 1.0

    for key in weights:
        if key.endswith(".lora_A"):
            # leaf module name is the second-to-last component
            parts = key.split(".")
            leaf = parts[-2]          # e.g. "q_proj"
            if leaf not in target_modules:
                target_modules.append(leaf)
            r = weights[key].shape[0]   # (r, in_features)  →  dim=0

    # alpha may have been stored in training_cfg (indirect)
    alpha = training_cfg.get("alpha", float(r))

    return LoRAConfig(r=r, alpha=alpha, target_modules=target_modules)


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

    # ── Load saved files ──────────────────────────────────────────────────
    adapter_type = _detect_adapter_type(checkpoint_dir)

    rolora_cfg_path    = os.path.join(checkpoint_dir, "rolora_config.json")
    training_cfg_path  = os.path.join(checkpoint_dir, "training_config.json")

    rolora_cfg_dict  = _load_json(rolora_cfg_path)  if os.path.isfile(rolora_cfg_path)  else {}
    training_cfg_dict = _load_json(training_cfg_path) if os.path.isfile(training_cfg_path) else {}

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

    # ── Load weights to determine layer shapes ────────────────────────────
    state_dict: dict = torch.load(weights_path, map_location="cpu", weights_only=True)

    # ── Build adapter config and inject ───────────────────────────────────
    if adapter_type == "rolora":
        adapter_cfg = _build_rolora_config(rolora_cfg_dict)
        inject_rolora(model, adapter_cfg)
        print(
            f"Injected RoLoRA  r={adapter_cfg.r}  "
            f"alpha={adapter_cfg.alpha}  "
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
