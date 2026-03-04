"""
Evaluation metrics for comparing RoLoRA vs LoRA.

Metrics
───────
convergence_auc        — area under the training-loss curve (lower = better)
final_loss             — last recorded training / eval loss
gradient_stability     — coefficient of variation of grad norms
update_magnitude       — mean Frobenius norm of weight deltas
representation_spread  — mean pairwise L2 distance of hidden states
effective_rank         — stable rank of the combined update matrix
parameter_efficiency   — performance improvement per trainable parameter
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from rolora.layers import (
    CrossLoRALinear,
    GramLoRALinear,
    LoRALinear,
    NLLoRALinear,
    RoLoRALinear,
)


# ─────────────────────────────────────────────────────────────────────────────
# Scalar metrics from training history
# ─────────────────────────────────────────────────────────────────────────────

def convergence_auc(losses: Sequence[float]) -> float:
    """
    Trapezoidal area under the loss curve (lower = faster convergence).

    Normalised by the number of steps so it's comparable across runs
    of different lengths.
    """
    if len(losses) < 2:
        return float(losses[0]) if losses else float("nan")
    total = sum(
        (losses[i] + losses[i + 1]) * 0.5
        for i in range(len(losses) - 1)
    )
    return total / (len(losses) - 1)


def gradient_stability(grad_norms: Sequence[float]) -> float:
    """
    Coefficient of variation of gradient norms: std / mean.

    Lower = more stable gradients.  Useful for catching explosion / vanishing.
    """
    if len(grad_norms) < 2:
        return 0.0
    mean = sum(grad_norms) / len(grad_norms)
    if mean == 0.0:
        return float("inf")
    var = sum((g - mean) ** 2 for g in grad_norms) / (len(grad_norms) - 1)
    return math.sqrt(var) / mean


def parameter_efficiency(
    loss_improvement: float,
    n_trainable_params: int,
) -> float:
    """
    Loss improvement per million trainable parameters.

    loss_improvement = baseline_loss - finetuned_loss  (positive = better).
    """
    return loss_improvement / max(1, n_trainable_params / 1e6)


# ─────────────────────────────────────────────────────────────────────────────
# Model-space metrics (require the adapted model)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def update_magnitude(model: nn.Module) -> Dict[str, float]:
    """
    Frobenius norm of each adapter's effective weight update.

    Returns a dict mapping layer names to ||ΔW||_F.
    """
    results = {}
    for name, module in model.named_modules():
        if isinstance(module, (RoLoRALinear, LoRALinear)):
            results[name] = module.update_norm()
    return results


@torch.no_grad()
def effective_rank(matrix: torch.Tensor, eps: float = 1e-5) -> float:
    """
    Stable rank: ||M||_F² / σ_max(M)².

    Ranges from 1 (rank-1 matrix) to min(m, n) (full rank).
    Stable rank avoids numerical issues from computing all singular values.
    """
    frob_sq = matrix.pow(2).sum().item()
    sigma_max = torch.linalg.svdvals(matrix).max().item()
    if sigma_max < eps:
        return 0.0
    return frob_sq / (sigma_max ** 2)


@torch.no_grad()
def adapter_effective_ranks(model: nn.Module) -> Dict[str, float]:
    """Return effective rank of the (approximate) delta W for every adapter layer.

    For LoRA the exact static ΔW is used.  For input-dependent adapters
    (RoLoRA, NLLoRA, CrossLoRA, GramLoRA) a linear proxy is computed:
        proxy = scaling * lora_B @ lora_A   (ignores nonlinearity / cross-term)
    This gives a lower bound on the effective rank of the learned transformation.
    """
    results = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            delta = module.get_delta_weight()          # (out, in) — exact
            results[name] = effective_rank(delta)
        elif isinstance(module, RoLoRALinear):
            # lora_A: (in, r),  lora_B: (r, in) → proxy: W @ A @ B  (out, in)
            proxy = module.scaling * (module.weight @ module.lora_A) @ module.lora_B
            results[name] = effective_rank(proxy)
        elif isinstance(module, (NLLoRALinear, CrossLoRALinear, GramLoRALinear)):
            # lora_A: (r, in), lora_B: (out, r) → proxy: scaling * B @ A  (out, in)
            scale = (
                module.scale.item()
                if hasattr(module, "scale")
                else module.scaling
            )
            proxy = scale * (module.lora_B @ module.lora_A)
            results[name] = effective_rank(proxy)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Representation-space metrics (require hidden states)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def representation_spread(hidden_states: torch.Tensor) -> float:
    """
    Mean pairwise L2 distance between token representations.

    hidden_states : (batch, seq_len, hidden_dim)

    Higher spread = more geometrically distinct tokens = less confusion
    between similar tokens (reduces hallucination risk).
    """
    B, S, D = hidden_states.shape
    h = hidden_states.reshape(B * S, D)          # (N, D)
    # Random subsample if N is large
    N = h.size(0)
    if N > 512:
        idx = torch.randperm(N)[:512]
        h = h[idx]

    # Pairwise squared distances
    dists_sq = torch.cdist(h.unsqueeze(0), h.unsqueeze(0)).squeeze(0)  # (N, N)
    # Upper triangle only (excluding diagonal)
    n = dists_sq.size(0)
    mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=h.device), diagonal=1)
    return dists_sq[mask].sqrt().mean().item()


@torch.no_grad()
def representation_isotropy(hidden_states: torch.Tensor, eps: float = 1e-8) -> float:
    """
    Isotropy score of the representation cloud in [0, 1].

    Computed as the ratio of the smallest to largest singular value
    of the centred data matrix — 1 = perfectly isotropic (sphere),
    0 = fully collapsed (line).

    A higher isotropy score means the model uses the representational
    space more uniformly, reducing the risk of token confusion.
    """
    B, S, D = hidden_states.shape
    h = hidden_states.reshape(B * S, D).float()
    h = h - h.mean(dim=0, keepdim=True)

    # Use economy SVD on the smaller dimension
    try:
        sv = torch.linalg.svdvals(h)               # (min(N,D),)
        sv = sv[sv > eps]
        if sv.numel() < 2:
            return 0.0
        return (sv.min() / sv.max()).item()
    except Exception:
        return float("nan")


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate summary
# ─────────────────────────────────────────────────────────────────────────────

def compute_all_metrics(
    history_dict: dict,
    model: nn.Module,
    hidden_states: Optional[torch.Tensor] = None,
    baseline_loss: float = 0.0,
) -> Dict[str, float]:
    """
    Compute the full suite of metrics from a training run.

    Parameters
    ----------
    history_dict   : dict from TrainingHistory.to_dict()
    model          : trained model (with adapter weights)
    hidden_states  : optional (B, S, D) for representation metrics
    baseline_loss  : untrained model loss (for efficiency calculation)

    Returns
    -------
    Flat dict of scalar metrics.
    """
    results: Dict[str, float] = {}

    # Convergence
    if history_dict.get("train_loss"):
        results["convergence_auc"] = convergence_auc(history_dict["train_loss"])
        results["final_train_loss"] = history_dict["train_loss"][-1]

    if history_dict.get("eval_loss"):
        results["final_eval_loss"] = history_dict["eval_loss"][-1]

    # Gradient stability
    if history_dict.get("grad_norm"):
        results["grad_stability"] = gradient_stability(history_dict["grad_norm"])
        results["mean_grad_norm"] = sum(history_dict["grad_norm"]) / len(history_dict["grad_norm"])

    # RoLoRA-specific
    if history_dict.get("tanh_saturation"):
        results["final_tanh_saturation"] = history_dict["tanh_saturation"][-1]

    # Model-space
    upd = update_magnitude(model)
    if upd:
        norms = list(upd.values())
        results["mean_update_norm"] = sum(norms) / len(norms)
        results["max_update_norm"] = max(norms)

    eff_ranks = adapter_effective_ranks(model)
    if eff_ranks:
        ranks = list(eff_ranks.values())
        results["mean_effective_rank"] = sum(ranks) / len(ranks)

    # Parameter count
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    results["n_trainable_params"] = float(n_trainable)

    # Parameter efficiency
    if baseline_loss > 0 and "final_eval_loss" in results:
        improvement = baseline_loss - results["final_eval_loss"]
        results["param_efficiency"] = parameter_efficiency(improvement, n_trainable)

    # Representation metrics
    if hidden_states is not None:
        results["representation_spread"] = representation_spread(hidden_states)
        results["representation_isotropy"] = representation_isotropy(hidden_states)

    return results
