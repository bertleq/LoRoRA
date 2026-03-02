"""
RoLoRA, LoRA, and CrossLoRA linear layers.

RoLoRA forward (efficient):
    output = W·x  +  (α/r) · (W·A) · (tanh(B)·x)

Derivation of the efficient form
─────────────────────────────────
The closed-form weight is  W_eff = W (I + s·A·tanh(B))
where s = α/r, A ∈ ℝ^{in×r}, B ∈ ℝ^{r×in}.

W_eff · x  =  W·x + s · W·A·tanh(B)·x
           =  W·x + s · (W·A) · (tanh(B)·x)
                    ↑(out×r)   ↑(r,)

This avoids the (in × in) materialisation and runs in
O(batch · (in·r + r·out)) — identical complexity to standard LoRA.

Weight merge (for inference):
    W_merged = W + s · (W·A) · tanh(B)   [= (out×r)·(r×in) = out×in]

CrossLoRA forward:
    output = W·x  +  s · A · σ(B·x / √r)          ← free adapter
                  +  s² · W·A · σ(B·x / √r)        ← W-amplified cross-term

    B  ∈ ℝ^{r×in}   (lora_A in code)  Kaiming init
    A  ∈ ℝ^{out×r}  (lora_B in code)  zero  init  → no-op at init
    s               learnable scalar,  init_s
    σ               softmax over the r dimension

    Cross-term delivers two properties at once:
      • free A removes the column-space constraint that limited RoLoRA
      • W-amplification routes the adapter through W's learned features

    merge_weights() is NOT supported: σ is input-dependent, so there is no
    closed-form ΔW to fold into the base weight.

Parameter count comparison (square layers, d_in ≈ d_out = d):
    Standard LoRA : r(d_in + d_out) ≈ 2rd
    RoLoRA        : r(d_in + d_in)  = 2rd  ← same for square layers
    CrossLoRA     : r(d_in + d_out) ≈ 2rd  ← same as LoRA; +1 scalar (s)
    For FFN-up (d_out = 4d):
        Standard LoRA: 5rd   RoLoRA: 2rd   CrossLoRA: 5rd
"""

from __future__ import annotations

import math
import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# RoLoRA
# ─────────────────────────────────────────────────────────────────────────────

class RoLoRALinear(nn.Module):
    """
    Linear layer with RoLoRA adaptation.

    Computes: W(I + α/r · A @ tanh(B)) x + bias

    Attributes
    ----------
    weight   : frozen base weight, shape (out, in)
    lora_A   : trainable, shape (in, r)
    lora_B   : trainable, shape (r, in)
    scaling  : float scalar = alpha / r
    merged   : bool — True after merge_weights() is called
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

        # These are set by from_linear(); declare with dummy shapes for now
        self.weight: nn.Parameter  # (out, in) — frozen
        self.bias: Optional[nn.Parameter]  # (out,) or None — frozen

        # Trainable low-rank matrices
        self.lora_A = nn.Parameter(torch.empty(in_features, r))
        self.lora_B = nn.Parameter(torch.empty(r, in_features))

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self._cached_delta: Optional[torch.Tensor] = None  # saved at merge time

        self._init_parameters(init_A, init_B)

        if skew_symmetric and in_features > 512:
            warnings.warn(
                "skew_symmetric=True materialises an (in×in) matrix during forward. "
                f"in_features={in_features} may be slow. Consider using it only for small layers.",
                UserWarning,
                stacklevel=2,
            )

    # ── Initialisation ────────────────────────────────────────────────────

    def _init_parameters(self, init_A: str, init_B: str) -> None:
        if init_A == "kaiming":
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        elif init_A == "orthogonal":
            # Orthonormal columns: best geometric diversity from the start
            nn.init.orthogonal_(self.lora_A)
        elif init_A == "gaussian":
            nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(self.r))

        if init_B == "zeros":
            # Zero-init B → tanh(0)=0 → A@tanh(B)=0 → W_eff = W at step 0
            nn.init.zeros_(self.lora_B)
        elif init_B == "gaussian_small":
            nn.init.normal_(self.lora_B, std=0.01)

    # ── Factory ───────────────────────────────────────────────────────────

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
        """Build a RoLoRALinear by copying and freezing a nn.Linear."""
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
        if linear.bias is not None:
            layer.bias = nn.Parameter(linear.bias.data.clone(), requires_grad=False)
        else:
            layer.bias = None
        return layer

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return F.linear(x, self.weight, self.bias)

        # Base branch: W·x
        base_out = F.linear(x, self.weight, self.bias)

        if self.skew_symmetric:
            # Antisymmetrise the update so I + s·S is approximately orthogonal.
            # Materialises (in × in) — intended only for small layers.
            tb = torch.tanh(self.lora_B)               # (r, in)
            AtB = self.lora_A @ tb                     # (in, in)
            S = (AtB - AtB.T) * 0.5                    # skew-symmetric part
            # W·S·x  =  W·(S·x)
            Sx = F.linear(x, S)                        # (batch, in)  via x @ S.T = x @ (-S) — but S is skew, S.T = -S
            # Actually F.linear(x, S) = x @ S.T. For skew S, S.T = -S.
            # We want W @ S @ x = W @ (x @ S.T).T ... let's be explicit:
            Sx = x @ S.T                               # (batch, in)
            lora_out = F.linear(Sx, self.weight)       # (batch, out) = W @ Sx
        else:
            # Efficient: (W·A)·(tanh(B)·x)
            # Step 1 — apply tanh(B) to x: (batch, r)
            tb = torch.tanh(self.lora_B)               # (r, in)
            mid = self.lora_dropout(F.linear(x, tb))   # (batch, ..., r)

            # Step 2 — apply (W·A)^T to mid: (batch, out)
            # W·A  is (out, r).  F.linear(mid, W·A) = mid @ (W·A)^T = (batch, out).
            wa = self.weight @ self.lora_A             # (out, r)
            lora_out = F.linear(mid, wa)               # (batch, ..., out)

        return base_out + self.scaling * lora_out

    # ── Weight utilities ──────────────────────────────────────────────────

    def get_delta_weight(self) -> torch.Tensor:
        """Compute the effective weight increment: s · W·A·tanh(B) ∈ ℝ^{out×in}."""
        wa = self.weight @ self.lora_A                 # (out, r)
        return self.scaling * (wa @ torch.tanh(self.lora_B))   # (out, in)

    def merge_weights(self) -> None:
        """Fold the adaptation into the base weight for zero-overhead inference.

        The exact delta is cached so that unmerge_weights() can subtract it
        precisely — important because get_delta_weight() uses self.weight,
        which would be different (merged) at unmerge time.
        """
        if self.merged:
            return
        with torch.no_grad():
            self._cached_delta = self.get_delta_weight()
            self.weight.data.add_(self._cached_delta)
        self.merged = True

    def unmerge_weights(self) -> None:
        """Reverse merge_weights (useful for continued training after inference)."""
        if not self.merged:
            return
        if self._cached_delta is None:
            # Fallback: recompute from merged weight (less accurate)
            delta = self.scaling * (self.weight @ self.lora_A) @ torch.tanh(self.lora_B)
            # Need the original delta; solve: W_orig = W_merged - delta_orig
            # But W_merged = W_orig + s*W_orig@A@tanh(B) = W_orig(I + s*A*tanh(B))
            # So W_orig = W_merged @ inv(I + s*A@tanh(B)) — expensive.
            # We approximate by using W_merged in place of W_orig (small error).
            with torch.no_grad():
                self.weight.data.sub_(delta)
        else:
            with torch.no_grad():
                self.weight.data.sub_(self._cached_delta)
            self._cached_delta = None
        self.merged = False

    # ── Diagnostics ───────────────────────────────────────────────────────

    def tanh_saturation_fraction(self) -> float:
        """Fraction of B entries where |B_ij| > 2 (tanh gradient < 0.07).

        High saturation slows learning on B; a value > 0.3 suggests
        the learning rate on B is too large or alpha/r is too high.
        """
        with torch.no_grad():
            return (self.lora_B.abs() > 2.0).float().mean().item()

    def update_norm(self) -> float:
        """Frobenius norm of the weight update ||s·W·A·tanh(B)||_F."""
        with torch.no_grad():
            return self.get_delta_weight().norm().item()

    def parameter_count(self) -> dict:
        frozen = self.weight.numel() + (self.bias.numel() if self.bias is not None else 0)
        return {
            "trainable": self.lora_A.numel() + self.lora_B.numel(),
            "frozen": frozen,
        }

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"r={self.r}, scale={self.scaling:.4g}, "
            f"skew_sym={self.skew_symmetric}, merged={self.merged}"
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

        self.weight: nn.Parameter  # (out, in) — frozen
        self.bias: Optional[nn.Parameter]

        # A: (r, in)  B: (out, r)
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
            if linear.bias is not None
            else None
        )
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return F.linear(x, self.weight, self.bias)

        base_out = F.linear(x, self.weight, self.bias)
        mid = self.lora_dropout(F.linear(x, self.lora_A))   # (batch, r)
        lora_out = F.linear(mid, self.lora_B)                # (batch, out)
        return base_out + self.scaling * lora_out

    def get_delta_weight(self) -> torch.Tensor:
        return self.scaling * (self.lora_B @ self.lora_A)    # (out, in)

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
        return {
            "trainable": self.lora_A.numel() + self.lora_B.numel(),
            "frozen": frozen,
        }

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"r={self.r}, scale={self.scaling:.4g}, merged={self.merged}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# CrossLoRA — free adapter + W·W^T-amplified cross-term
# ─────────────────────────────────────────────────────────────────────────────

class CrossLoRALinear(nn.Module):
    """
    Linear layer with CrossLoRA adaptation.

    Forward
    ───────
        h       = σ(B·x / √r)                    (batch, r)   attention weights
        adapter = A · h                           (batch, out) free adapter output
        cross   = (adapter @ W) @ W.T             (batch, out) W·W^T amplification
        output  = W·x + s·adapter + s²·cross

    where σ = softmax over the r dimension.

    The cross-term (adapter @ W) @ W.T computes the output-space Gram matrix
    W·W^T applied to the adapter.  For square W this equals W applied twice; for
    rectangular W it projects through W^T then back through W, amplifying the
    directions in W's range.  Two sequential matmuls, no (out×out) materialisation.

    Parameters
    ----------
    lora_A : (r, in_features)   input  projection B — Kaiming init
    lora_B : (out_features, r)  output projection A — zero   init → no-op at t=0
    scale  : learnable scalar, initialised to init_s

    Gradient flow
    ─────────────
    lora_B: ∂L/∂B = s·(I + s·WW^T)^T·∇_out·h^T   — non-zero from step 1 (σ > 0 always)
    lora_A: ∂L/∂A ∝ B^T·…·∂σ/∂(Ax/√r)             — zero until B≠0, then step 2+

    Notes
    ─────
    • merge_weights() is NOT supported — σ is input-dependent, no closed-form ΔW.
    • s² keeps the cross-term negligible early in training; both terms grow together
      as s is learned.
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

        self.weight: nn.Parameter   # (out, in) — frozen, set by from_linear
        self.bias:   Optional[nn.Parameter]

        # Input projection B: (r, in) — Kaiming init
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        # Output projection A: (out, r) — zero init guarantees no-op at t=0
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        # Learnable scale s — starts small so s² cross-term is negligible
        self.scale  = nn.Parameter(torch.tensor(float(init_s)))

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    # ── Factory ───────────────────────────────────────────────────────────

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        r: int = 4,
        init_s: float = 0.01,
        dropout: float = 0.0,
    ) -> "CrossLoRALinear":
        """Build a CrossLoRALinear from an existing nn.Linear (frozen)."""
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

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)

        # h = σ(B·x / √r),  shape (..., r)
        h = F.softmax(
            F.linear(self.lora_dropout(x), self.lora_A) / math.sqrt(self.r),
            dim=-1,
        )

        # adapter = A·h,  shape (..., out)
        adapter = F.linear(h, self.lora_B)

        # cross = W·W^T · adapter via two matmuls (no large square materialisation)
        # Step 1: (..., out) @ (out, in) → (..., in)
        # Step 2: (..., in)  @ (in, out) → (..., out)
        cross = (adapter @ self.weight) @ self.weight.T

        s = self.scale
        return base_out + s * adapter + s * s * cross

    # ── Diagnostics ───────────────────────────────────────────────────────

    def softmax_peakedness(self) -> float:
        """
        Average maximum softmax probability using the lora_A self-similarity matrix.

        Range: [1/r, 1.0]
          1/r  → uniform routing (adapter not yet selective)
          ~1.0 → sparse routing  (each input maps to one dominant direction)
        """
        with torch.no_grad():
            gram = F.softmax(
                self.lora_A @ self.lora_A.T / math.sqrt(self.r), dim=-1,
            )  # (r, r)
            return gram.max(dim=-1).values.mean().item()

    def update_norm(self) -> float:
        """
        Proxy for ||ΔW||_F using the uniform-σ approximation  E[σ] ≈ 1/r.

        free  proxy : s   · ||lora_B @ lora_A||_F / r
        cross proxy : s²  · ||W^T · lora_B @ lora_A / r||_F   (applied via W^T)
        """
        with torch.no_grad():
            s      = self.scale.abs().item()
            approx = self.lora_B @ self.lora_A / self.r           # (out, in)
            free   = s   * approx.norm().item()
            # W^T·approx^T: (in, out) @ (out, in)^T = (in, in) — too big for large models.
            # Use ||W||_F as a spectral proxy instead.
            cross  = s*s * self.weight.norm().item() * approx.norm().item()
            return free + cross

    def parameter_count(self) -> dict:
        frozen = self.weight.numel() + (self.bias.numel() if self.bias is not None else 0)
        return {
            "trainable": self.lora_A.numel() + self.lora_B.numel() + 1,  # +1 for scale
            "frozen":    frozen,
        }

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"r={self.r}, scale={self.scale.item():.4g}"
        )
