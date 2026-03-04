"""
Geometry regularisation losses for RoLoRA and hidden-state regularisers.

These losses improve weight-update geometry and hidden-state structure,
reducing hallucinations and improving data efficiency.

Design rationale
────────────────
Hallucinations in language models are often correlated with collapsed
hidden-state geometry: nearby tokens end up with nearly identical
representations, causing the model to confuse them.  Five complementary
strategies address this:

1. spectral_reg           — bounds the magnitude of the weight update
2. orthogonal_reg         — keeps A's columns maximally distinct
3. decorrelation_reg      — penalises redundant update directions (softer)
4. token_separation_reg   — directly pushes apart token representations
5. semantic_tube_reg(STP) — forces hidden-state trajectories to follow
                            locally-linear geodesics on the semantic manifold
                            (arXiv:2602.22617 "Semantic Tube Prediction")

All losses return a scalar tensor with gradient.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from .layers import RoLoRALinear


# ─────────────────────────────────────────────────────────────────────────────
# Parameter-space regularisers (attached to a layer)
# ─────────────────────────────────────────────────────────────────────────────

def spectral_reg(layer: "RoLoRALinear", weight: float = 1e-4) -> torch.Tensor:
    """
    Penalise the upper bound on the spectral norm of the low-rank update:
        σ_max(A @ tanh(B)) ≤ σ_max(A) · σ_max(tanh(B))

    Why efficient: A is (in, r) and tanh(B) is (r, in), so each SVD
    operates on an (r,)-dimensional spectrum — O(in·r²) total.

    Effect: prevents the weight update from rotating representations
    by large angles in any direction, keeping the model close to its
    pre-trained geometry.
    """
    A = layer.lora_A                          # (in, r)
    tb = torch.tanh(layer.lora_B)             # (r, in)

    sv_A = torch.linalg.svdvals(A)            # (r,)
    sv_B = torch.linalg.svdvals(tb)           # (r,)

    return weight * sv_A.max() * sv_B.max()


def orthogonal_reg(layer: "RoLoRALinear", weight: float = 1e-4) -> torch.Tensor:
    """
    Penalise ||A^T A - I_r||_F² to encourage orthonormal columns in A.

    This ensures the r update directions are maximally spread out in
    the input space, which:
      - maximises the informational content of the low-rank adaptation
      - prevents two columns from updating the same subspace redundantly
      - stabilises gradient flow (well-conditioned A^T A)

    Cost: O(in·r + r²) — cheap.
    """
    A = layer.lora_A                          # (in, r)
    gram = A.T @ A                            # (r, r)
    I = torch.eye(layer.r, device=A.device, dtype=A.dtype)
    return weight * (gram - I).pow(2).mean()


def decorrelation_reg(layer: "RoLoRALinear", weight: float = 1e-4) -> torch.Tensor:
    """
    Penalise off-diagonal entries of the column-normalised Gram matrix:
        C = A_norm^T @ A_norm,   A_norm[:,i] = A[:,i] / ||A[:,i]||

    Softer than orthogonal_reg: allows columns to have different norms
    while discouraging them from pointing in the same direction.

    Particularly useful when A is initialised with Kaiming and the
    columns are not expected to be unit-normed.
    """
    A = layer.lora_A                          # (in, r)
    A_norm = F.normalize(A, dim=0)            # unit-normalise each column
    C = A_norm.T @ A_norm                     # (r, r), diagonal = 1
    # Zero out the diagonal before penalising
    off_diag = C - torch.diag(C.detach().diag())
    return weight * off_diag.pow(2).mean()


# ─────────────────────────────────────────────────────────────────────────────
# Representation-space regularisers (attached to hidden states)
# ─────────────────────────────────────────────────────────────────────────────

def token_separation_reg(
    hidden_states: torch.Tensor,
    weight: float = 1e-3,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Encourage distinct per-token representations in the hidden space.

    Args
    ----
    hidden_states : (batch, seq_len, hidden_dim) — intermediate activations.
    weight        : loss coefficient.
    temperature   : scale applied to similarities before squaring.
                    Higher T amplifies the penalty for near-duplicate tokens.

    How it works
    ────────────
    1. L2-normalise each token's hidden vector.
    2. Compute the (seq × seq) cosine-similarity matrix per batch element.
    3. Mask the diagonal (self-similarity = 1 by construction).
    4. Penalise the *squared* off-diagonal similarities.

    By encouraging large cosine distances between token representations,
    the model is less likely to confuse tokens that are semantically
    distinct but syntactically similar — a key driver of hallucinations.

    Returns a scalar loss that should be added to the main task loss.
    """
    # hidden_states: (B, S, D)
    h_norm = F.normalize(hidden_states, dim=-1)              # (B, S, D)
    sim = torch.bmm(h_norm, h_norm.transpose(1, 2))          # (B, S, S)

    # Mask diagonal
    S = sim.size(1)
    mask = torch.eye(S, device=sim.device, dtype=torch.bool).unsqueeze(0)
    sim = sim.masked_fill(mask, 0.0)

    # Penalise all positive similarities (push representations apart)
    return weight * (temperature * sim).clamp(min=0.0).pow(2).mean()


def representation_entropy_reg(
    hidden_states: torch.Tensor,
    weight: float = 1e-3,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Encourage a high-entropy distribution of hidden-state directions.

    Computes a normalised version of the token covariance matrix
    and penalises when its eigenvalue distribution is too peaked
    (i.e., the representations live in a low-dimensional subspace).

    This complements token_separation_reg by operating at the
    *population* level rather than pairwise:
      - token_separation_reg: push individual tokens apart
      - representation_entropy_reg: prevent collapse onto a subspace

    Args
    ----
    hidden_states : (batch, seq_len, hidden_dim)

    Returns a scalar loss.
    """
    B, S, D = hidden_states.shape
    # Flatten to (B*S, D) and centre
    h = hidden_states.reshape(B * S, D)
    h = h - h.mean(dim=0, keepdim=True)

    # Covariance (D, D) — use small-dim trick when S*B < D
    N = h.size(0)
    if N < D:
        # Compute via (N, N) Gram matrix instead
        G = h @ h.T / (D - 1 + eps)                         # (N, N)
        eigvals = torch.linalg.eigvalsh(G).clamp(min=eps)
    else:
        cov = h.T @ h / (N - 1 + eps)                       # (D, D)
        eigvals = torch.linalg.eigvalsh(cov).clamp(min=eps) # (min(N,D),)

    # Normalise to a probability distribution
    p = eigvals / eigvals.sum()

    # Penalise low entropy: loss = -H(p) = sum(p log p)
    entropy_loss = (p * p.log()).sum()
    return weight * entropy_loss


def semantic_tube_reg(
    hidden_states: torch.Tensor,
    weight: float = 1.0,
    num_triplets: int = 8,
) -> torch.Tensor:
    """
    Semantic Tube Prediction (STP) regulariser.

    From "Semantic Tube Prediction: Beating LLM Data Efficiency with JEPA"
    (arXiv:2602.22617).

    Geodesic hypothesis: token sequences trace locally-linear geodesics on the
    semantic manifold.  The STP loss penalises deviations from this linearity:

        ℒ_STP = 1 − cos(h_t − h_r, h_r − h_s)

    for random triplets (s, r, t) with s < r < t.  When the trajectory is
    a straight line (geodesic), the two successive-step direction vectors are
    parallel and cos → 1 → loss → 0.

    Empirically, minimising ℒ_STP improves signal-to-noise ratio in the
    hidden space and allows matching baseline accuracy with up to 16× less
    training data.

    Args
    ----
    hidden_states : (batch, seq_len, hidden_dim)
    weight        : loss coefficient λ (scales the whole term).
    num_triplets  : number of random triplets sampled per training step.

    Returns a scalar loss tensor.
    """
    B, S, D = hidden_states.shape
    if S < 3:
        return hidden_states.new_zeros(())

    # Sample num_triplets random ordered triplets (s, r, t)
    # Shape: (num_triplets, 3) sorted along dim=1
    idx = torch.randint(0, S, (num_triplets, 3), device=hidden_states.device)
    idx, _ = idx.sort(dim=1)          # ensure s <= r <= t

    # Filter out degenerate triplets (s == r or r == t)
    valid = (idx[:, 0] < idx[:, 1]) & (idx[:, 1] < idx[:, 2])
    idx = idx[valid]                  # (K, 3)

    if idx.numel() == 0:
        return hidden_states.new_zeros(())

    s_idx = idx[:, 0]   # (K,)
    r_idx = idx[:, 1]
    t_idx = idx[:, 2]

    # h_s, h_r, h_t: (K, B, D) — gather along sequence dimension
    h_s = hidden_states[:, s_idx, :].permute(1, 0, 2)   # (K, B, D)
    h_r = hidden_states[:, r_idx, :].permute(1, 0, 2)
    h_t = hidden_states[:, t_idx, :].permute(1, 0, 2)

    # Direction vectors for successive steps
    d1 = h_r - h_s   # s → r
    d2 = h_t - h_r   # r → t

    # Cosine similarity along the hidden-dim axis
    cos = F.cosine_similarity(d1, d2, dim=-1)   # (K, B)

    return weight * (1.0 - cos).mean()


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: collect all active losses from a model
# ─────────────────────────────────────────────────────────────────────────────

def compute_geometry_loss(
    model: torch.nn.Module,
    rolora_config,
    hidden_states: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Collect and sum all active geometry regularisation losses.

    Args
    ----
    model         : model containing RoLoRALinear modules.
    rolora_config : RoLoRAConfig instance with loss flags and weights.
    hidden_states : optional (B, S, D) tensor for token-level losses.

    Returns a scalar loss tensor (0.0 if all flags are off).
    """
    from .layers import RoLoRALinear

    device = next(model.parameters()).device
    total = torch.zeros(1, device=device)

    for module in model.modules():
        if not isinstance(module, RoLoRALinear):
            continue
        if rolora_config.use_spectral_reg:
            total = total + spectral_reg(module, rolora_config.spectral_reg_weight)
        if rolora_config.use_orthogonal_reg:
            total = total + orthogonal_reg(module, rolora_config.orthogonal_reg_weight)
        if rolora_config.use_decorrelation_reg:
            total = total + decorrelation_reg(module, rolora_config.decorrelation_reg_weight)

    if hidden_states is not None and rolora_config.use_token_sep_reg:
        total = total + token_separation_reg(hidden_states, rolora_config.token_sep_reg_weight)

    if hidden_states is not None and rolora_config.use_stp_reg:
        total = total + semantic_tube_reg(hidden_states, rolora_config.stp_reg_weight)

    return total.squeeze()
