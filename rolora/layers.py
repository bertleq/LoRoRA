"""
RoLoRA, LoRA, NLLoRA, CrossLoRA, and GramLoRA linear layers.

All adapters share the no-op guarantee: output delta = 0 at initialisation.

──────────────────────────────────────────────────────────────
Adapter formulas
──────────────────────────────────────────────────────────────
RoLoRA (Rotational LoRA):
    output = W·x  +  s · (W·A) · tanh(B·x / √r)
    A ∈ ℝ^{in×r}, B ∈ ℝ^{r×in}, s = α/r
    tanh is applied to the INPUT projection B·x — making the update
    a nonlinear function of x while preserving the W-column-space structure.
    No-op: B=0 → tanh(0)=0 → delta=0.  merge_weights: NOT supported.

LoRA (Standard LoRA, Hu et al. 2021):
    output = (W + α/r · B_lora @ A_lora) x + bias
    Linear, mergeable.

NLLoRA (Nonlinear LoRA):
    output = W·x  +  (α/r) · lora_B · tanh(lora_A · x / √r)
    Same shape as LoRA but with tanh nonlinearity between A and B.
    No-op: lora_B=0 → delta=0.  merge_weights: NOT supported.

CrossLoRA:
    output = W·x  +  s · lora_B · tanh(lora_A · x / √r)
                  +  s² · (adapter @ W) @ W^T
    tanh version (replaces softmax), with learnable scale s and W·W^T cross-term.
    No-op: lora_B=0 → delta=0.  merge_weights: NOT supported.

GramLoRA (Linear CrossLoRA):
    output = W·x  +  s · lora_B · (lora_A · x / √r)
                  +  s² · (adapter @ W) @ W^T
    CrossLoRA without nonlinearity. The LoRA + W·W^T Gram amplification.
    No-op: lora_B=0 → delta=0.  merge_weights: NOT supported.

──────────────────────────────────────────────────────────────
Parameter count (square layers, d_in ≈ d_out = d)
──────────────────────────────────────────────────────────────
    LoRA    : r(d_in + d_out) ≈ 2rd
    RoLoRA  : r(d_in + d_in)  = 2rd  (A and B both in input space)
    NLLoRA  : r(d_in + d_out) ≈ 2rd  (same as LoRA)
    CrossLoRA: r(d_in + d_out) ≈ 2rd + 1 (scale)
    GramLoRA : r(d_in + d_out) ≈ 2rd + 1 (scale)
"""

from __future__ import annotations

import math
import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# RoLoRA — input-dependent tanh, W-column-space structure
# ─────────────────────────────────────────────────────────────────────────────

class RoLoRALinear(nn.Module):
    """
    Linear layer with RoLoRA adaptation.

    Computes: W·x + (α/r) · (W·A) · tanh(B·x / √r)

    Unlike the original RoLoRA which applied tanh to the static matrix B,
    this version applies tanh to the projected input B·x, making the update
    a true nonlinear function of x (richer per-parameter expressivity).

    No-op at init: B=0 → tanh(0)=0 → delta=0.
    merge_weights: NOT supported (tanh(B·x/√r) is input-dependent).

    Attributes
    ----------
    weight   : frozen base weight, shape (out, in)
    lora_A   : trainable, shape (in, r)
    lora_B   : trainable, shape (r, in)
    scaling  : float scalar = alpha / r
    merged   : always False (merge not supported)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 4,
        alpha: float = 1.0,
        dropout: float = 0.0,
        skew_symmetric: bool = False,
        init_A: str = "kaiming",
        init_B: str = "zeros",
    ) -> None:
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.scaling = alpha / r
        self.skew_symmetric = skew_symmetric
        self.merged = False

        self.weight: nn.Parameter  # (out, in) — frozen
        self.bias: Optional[nn.Parameter]

        # lora_A: (in, r)  lora_B: (r, in)
        self.lora_A = nn.Parameter(torch.empty(in_features, r))
        self.lora_B = nn.Parameter(torch.empty(r, in_features))

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self._cached_delta: Optional[torch.Tensor] = None  # unused, kept for API compat

        self._init_parameters(init_A, init_B)

        if skew_symmetric and in_features > 512:
            warnings.warn(
                "skew_symmetric=True materialises an (in×in) matrix during forward. "
                f"in_features={in_features} may be slow.",
                UserWarning,
                stacklevel=2,
            )

    def _init_parameters(self, init_A: str, init_B: str) -> None:
        if init_A == "kaiming":
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        elif init_A == "orthogonal":
            nn.init.orthogonal_(self.lora_A)
        elif init_A == "gaussian":
            nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(self.r))

        if init_B == "zeros":
            nn.init.zeros_(self.lora_B)
        elif init_B == "gaussian_small":
            nn.init.normal_(self.lora_B, std=0.01)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        r: int = 4,
        alpha: float = 1.0,
        dropout: float = 0.0,
        skew_symmetric: bool = False,
        init_A: str = "kaiming",
        init_B: str = "zeros",
    ) -> "RoLoRALinear":
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            r=r,
            alpha=alpha,
            dropout=dropout,
            skew_symmetric=skew_symmetric,
            init_A=init_A,
            init_B=init_B,
        )
        layer.weight = nn.Parameter(linear.weight.data.clone(), requires_grad=False)
        layer.bias = (
            nn.Parameter(linear.bias.data.clone(), requires_grad=False)
            if linear.bias is not None else None
        )
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return F.linear(x, self.weight, self.bias)

        base_out = F.linear(x, self.weight, self.bias)

        if self.skew_symmetric:
            # Skew-symmetric mode uses the static tanh(B) formula
            # (input-dependent version cannot be skew-symmetrised).
            tb = torch.tanh(self.lora_B)               # (r, in)
            AtB = self.lora_A @ tb                     # (in, in)
            S = (AtB - AtB.T) * 0.5
            Sx = x @ S.T                               # (batch, in)
            lora_out = F.linear(Sx, self.weight)       # (batch, out)
        else:
            # Input-dependent: tanh(B·x / √r)
            # Step 1 — project x to r-dim with B, apply tanh
            mid = torch.tanh(
                F.linear(self.lora_dropout(x), self.lora_B) / math.sqrt(self.r)
            )   # (batch, ..., r)

            # Step 2 — project through (W·A)^T to output space
            wa = self.weight @ self.lora_A             # (out, r)
            lora_out = F.linear(mid, wa)               # (batch, ..., out)

        return base_out + self.scaling * lora_out

    def merge_weights(self) -> None:
        warnings.warn(
            "RoLoRALinear.merge_weights() is not supported: tanh(B·x/√r) is "
            "input-dependent — no closed-form ΔW exists.  Skipping.",
            UserWarning,
            stacklevel=2,
        )

    def unmerge_weights(self) -> None:
        pass  # nothing to unmerge

    def tanh_saturation_fraction(self) -> float:
        """Fraction of lora_B entries with |B_ij| > 2.

        Proxy for expected tanh saturation: when |B_ij| is large,
        the pre-activation B·x/√r is likely saturated for typical inputs.
        """
        with torch.no_grad():
            return (self.lora_B.abs() > 2.0).float().mean().item()

    def update_norm(self) -> float:
        """Proxy for ||ΔW||: s · ||W·A||_F · ||tanh(B)||_F / √r."""
        with torch.no_grad():
            wa = self.weight @ self.lora_A
            tb = torch.tanh(self.lora_B)
            return self.scaling * (wa.norm() * tb.norm() / math.sqrt(self.r)).item()

    def parameter_count(self) -> dict:
        frozen = self.weight.numel() + (self.bias.numel() if self.bias is not None else 0)
        return {"trainable": self.lora_A.numel() + self.lora_B.numel(), "frozen": frozen}

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"r={self.r}, scale={self.scaling:.4g}, skew_sym={self.skew_symmetric}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Standard LoRA (baseline)
# ─────────────────────────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    """
    Standard LoRA linear layer (Hu et al. 2021).

    Computes: (W + α/r · B_lora @ A_lora) x + bias

    Convention matching the original paper:
        A_lora ∈ ℝ^{r × in}   initialised with Kaiming Gaussian
        B_lora ∈ ℝ^{out × r}  initialised with zeros
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 4,
        alpha: float = 1.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.scaling = alpha / r
        self.merged = False

        self.weight: nn.Parameter
        self.bias: Optional[nn.Parameter]

        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self._cached_delta: Optional[torch.Tensor] = None

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        r: int = 4,
        alpha: float = 1.0,
        dropout: float = 0.0,
    ) -> "LoRALinear":
        layer = cls(linear.in_features, linear.out_features, r=r, alpha=alpha, dropout=dropout)
        layer.weight = nn.Parameter(linear.weight.data.clone(), requires_grad=False)
        layer.bias = (
            nn.Parameter(linear.bias.data.clone(), requires_grad=False)
            if linear.bias is not None else None
        )
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return F.linear(x, self.weight, self.bias)
        base_out = F.linear(x, self.weight, self.bias)
        mid = self.lora_dropout(F.linear(x, self.lora_A))   # (batch, r)
        lora_out = F.linear(mid, self.lora_B)               # (batch, out)
        return base_out + self.scaling * lora_out

    def get_delta_weight(self) -> torch.Tensor:
        return self.scaling * (self.lora_B @ self.lora_A)   # (out, in)

    def merge_weights(self) -> None:
        if self.merged:
            return
        with torch.no_grad():
            self._cached_delta = self.get_delta_weight()
            self.weight.data.add_(self._cached_delta)
        self.merged = True

    def unmerge_weights(self) -> None:
        if not self.merged:
            return
        with torch.no_grad():
            delta = self._cached_delta if self._cached_delta is not None else self.get_delta_weight()
            self.weight.data.sub_(delta)
            self._cached_delta = None
        self.merged = False

    def update_norm(self) -> float:
        with torch.no_grad():
            return self.get_delta_weight().norm().item()

    def parameter_count(self) -> dict:
        frozen = self.weight.numel() + (self.bias.numel() if self.bias is not None else 0)
        return {"trainable": self.lora_A.numel() + self.lora_B.numel(), "frozen": frozen}

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"r={self.r}, scale={self.scaling:.4g}, merged={self.merged}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# NLLoRA — LoRA with tanh nonlinearity
# ─────────────────────────────────────────────────────────────────────────────

class NLLoRALinear(nn.Module):
    """
    Nonlinear LoRA: standard LoRA with a tanh nonlinearity between the two
    low-rank matrices.

    Computes: W·x  +  (α/r) · lora_B · tanh(lora_A · x / √r)

    lora_A ∈ ℝ^{r × in}   (Kaiming init)  — input projection
    lora_B ∈ ℝ^{out × r}  (zeros  init)   — output projection → no-op at t=0

    The tanh makes the update a nonlinear function of x: unlike LoRA, NLLoRA
    cannot be expressed as a static ΔW, enabling strictly richer adaptation
    per parameter.

    merge_weights: NOT supported (tanh(lora_A·x/√r) is input-dependent).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 4,
        alpha: float = 1.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.in_features  = in_features
        self.out_features = out_features
        self.r = r
        self.scaling = alpha / r

        self.weight: nn.Parameter
        self.bias: Optional[nn.Parameter]

        self.lora_A = nn.Parameter(torch.empty(r, in_features))   # (r, in)
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))  # (out, r)

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        r: int = 4,
        alpha: float = 1.0,
        dropout: float = 0.0,
    ) -> "NLLoRALinear":
        layer = cls(linear.in_features, linear.out_features, r=r, alpha=alpha, dropout=dropout)
        layer.weight = nn.Parameter(linear.weight.data.clone(), requires_grad=False)
        layer.bias = (
            nn.Parameter(linear.bias.data.clone(), requires_grad=False)
            if linear.bias is not None else None
        )
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)

        # h = tanh(A·x / √r),  shape (..., r)
        h = torch.tanh(
            F.linear(self.lora_dropout(x), self.lora_A) / math.sqrt(self.r)
        )
        # output_delta = B·h,  shape (..., out)
        lora_out = F.linear(h, self.lora_B)

        return base_out + self.scaling * lora_out

    def merge_weights(self) -> None:
        warnings.warn(
            "NLLoRALinear.merge_weights() is not supported: tanh(lora_A·x/√r) "
            "is input-dependent — no closed-form ΔW exists.  Skipping.",
            UserWarning,
            stacklevel=2,
        )

    def unmerge_weights(self) -> None:
        pass

    def update_norm(self) -> float:
        """Proxy: s · ||lora_B @ lora_A||_F / r (using E[tanh] ≈ 0.5 heuristic)."""
        with torch.no_grad():
            return 0.5 * self.scaling * (self.lora_B @ self.lora_A).norm().item()

    def parameter_count(self) -> dict:
        frozen = self.weight.numel() + (self.bias.numel() if self.bias is not None else 0)
        return {"trainable": self.lora_A.numel() + self.lora_B.numel(), "frozen": frozen}

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"r={self.r}, scale={self.scaling:.4g}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# CrossLoRA — free adapter + W·W^T-amplified cross-term (tanh version)
# ─────────────────────────────────────────────────────────────────────────────

class CrossLoRALinear(nn.Module):
    """
    Linear layer with CrossLoRA adaptation (tanh nonlinearity).

    Forward
    ───────
        h       = tanh(B·x / √r)                 (batch, r)
        adapter = A · h                           (batch, out) free adapter output
        cross   = (adapter @ W) @ W^T             (batch, out) W·W^T amplification
        output  = W·x + s·adapter + s²·cross

    lora_A : (r, in_features)   input  projection B — Kaiming init
    lora_B : (out_features, r)  output projection A — zero   init → no-op at t=0
    scale  : learnable scalar, initialised to init_s

    Gradient flow
    ─────────────
    lora_B: gets gradient from step 1 (h ≠ 0 after init, as lora_A is kaiming)
    lora_A: gets gradient once lora_B ≠ 0

    Notes
    ─────
    • merge_weights() is NOT supported — tanh is input-dependent, no closed-form ΔW.
    • s² keeps the cross-term negligible early; both terms grow together as s is learned.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 4,
        init_s: float = 0.01,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.in_features  = in_features
        self.out_features = out_features
        self.r = r

        self.weight: nn.Parameter
        self.bias:   Optional[nn.Parameter]

        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.scale  = nn.Parameter(torch.tensor(float(init_s)))

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        r: int = 4,
        init_s: float = 0.01,
        dropout: float = 0.0,
    ) -> "CrossLoRALinear":
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            r=r,
            init_s=init_s,
            dropout=dropout,
        )
        layer.weight = nn.Parameter(linear.weight.data.clone(), requires_grad=False)
        layer.bias   = (
            nn.Parameter(linear.bias.data.clone(), requires_grad=False)
            if linear.bias is not None else None
        )
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)

        # h = tanh(B·x / √r),  shape (..., r)
        h = torch.tanh(
            F.linear(self.lora_dropout(x), self.lora_A) / math.sqrt(self.r)
        )

        # adapter = A·h,  shape (..., out)
        adapter = F.linear(h, self.lora_B)

        # cross = W·W^T · adapter via two matmuls (no large square materialisation)
        cross = (adapter @ self.weight) @ self.weight.T

        s = self.scale
        return base_out + s * adapter + s * s * cross

    def merge_weights(self) -> None:
        warnings.warn(
            "CrossLoRALinear.merge_weights() is not supported: tanh(lora_A·x/√r) "
            "is input-dependent — no closed-form ΔW exists.  Skipping.",
            UserWarning,
            stacklevel=2,
        )

    def unmerge_weights(self) -> None:
        pass

    def tanh_saturation_fraction(self) -> float:
        """Fraction of lora_A entries with |A_ij| > 2 (proxy for saturation)."""
        with torch.no_grad():
            return (self.lora_A.abs() > 2.0).float().mean().item()

    def update_norm(self) -> float:
        with torch.no_grad():
            s      = self.scale.abs().item()
            approx = self.lora_B @ self.lora_A / self.r
            free   = s   * approx.norm().item()
            cross  = s*s * self.weight.norm().item() * approx.norm().item()
            return free + cross

    def parameter_count(self) -> dict:
        frozen = self.weight.numel() + (self.bias.numel() if self.bias is not None else 0)
        return {"trainable": self.lora_A.numel() + self.lora_B.numel() + 1, "frozen": frozen}

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"r={self.r}, scale={self.scale.item():.4g}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# GramLoRA — CrossLoRA without nonlinearity (LoRA + W·W^T cross-term)
# ─────────────────────────────────────────────────────────────────────────────

class GramLoRALinear(nn.Module):
    """
    Linear GramLoRA: CrossLoRA without the tanh nonlinearity.

    Forward
    ───────
        h       = lora_A · x / √r                (batch, r)   linear projection
        adapter = lora_B · h                      (batch, out) ≡ (s/√r)·LoRA update
        cross   = (adapter @ W) @ W^T             (batch, out) W·W^T amplification
        output  = W·x + s·adapter + s²·cross

    Interpretation: standard LoRA (scaled by s/√r) plus a Gram-matrix-amplified
    cross-term that routes the adapter through W's learned feature directions.
    "Like a LoRA with an additional W·A·B term."

    lora_A : (r, in_features)   — Kaiming init
    lora_B : (out_features, r)  — zero   init → no-op at t=0
    scale  : learnable scalar, initialised to init_s

    merge_weights: NOT supported (s² cross-term involves W·W^T amplification;
    collapsing it to static ΔW requires materialising an (out×out) Gram matrix).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 4,
        init_s: float = 0.01,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.in_features  = in_features
        self.out_features = out_features
        self.r = r

        self.weight: nn.Parameter
        self.bias:   Optional[nn.Parameter]

        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.scale  = nn.Parameter(torch.tensor(float(init_s)))

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        r: int = 4,
        init_s: float = 0.01,
        dropout: float = 0.0,
    ) -> "GramLoRALinear":
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            r=r,
            init_s=init_s,
            dropout=dropout,
        )
        layer.weight = nn.Parameter(linear.weight.data.clone(), requires_grad=False)
        layer.bias   = (
            nn.Parameter(linear.bias.data.clone(), requires_grad=False)
            if linear.bias is not None else None
        )
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)

        # h = A·x / √r  (linear — no activation),  shape (..., r)
        h = F.linear(self.lora_dropout(x), self.lora_A) / math.sqrt(self.r)

        # adapter = B·h,  shape (..., out)
        adapter = F.linear(h, self.lora_B)

        # cross = W·W^T · adapter
        cross = (adapter @ self.weight) @ self.weight.T

        s = self.scale
        return base_out + s * adapter + s * s * cross

    def merge_weights(self) -> None:
        warnings.warn(
            "GramLoRALinear.merge_weights() is not supported: the s²·W·W^T cross-term "
            "requires materialising an (out×out) Gram matrix.  Skipping.",
            UserWarning,
            stacklevel=2,
        )

    def unmerge_weights(self) -> None:
        pass

    def update_norm(self) -> float:
        with torch.no_grad():
            s      = self.scale.abs().item()
            approx = self.lora_B @ self.lora_A / self.r
            free   = s   * approx.norm().item()
            cross  = s*s * self.weight.norm().item() * approx.norm().item()
            return free + cross

    def parameter_count(self) -> dict:
        frozen = self.weight.numel() + (self.bias.numel() if self.bias is not None else 0)
        return {"trainable": self.lora_A.numel() + self.lora_B.numel() + 1, "frozen": frozen}

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"r={self.r}, scale={self.scale.item():.4g}"
        )
