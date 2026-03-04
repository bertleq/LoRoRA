"""
Unit tests for RoLoRA and LoRA layers.

All tests use tiny synthetic tensors (no model downloads, no GPU required).
Run with:  python -m pytest tests/test_layers.py -v
"""

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from rolora.layers import LoRALinear, RoLoRALinear


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

IN, OUT, R = 32, 16, 4
BATCH = 8


def make_linear(in_f=IN, out_f=OUT, bias=True):
    torch.manual_seed(0)
    return nn.Linear(in_f, out_f, bias=bias)


def make_rolora(in_f=IN, out_f=OUT, r=R, alpha=1.0, **kwargs):
    linear = make_linear(in_f, out_f)
    return RoLoRALinear.from_linear(linear, r=r, alpha=alpha, **kwargs)


def make_lora(in_f=IN, out_f=OUT, r=R, alpha=1.0):
    linear = make_linear(in_f, out_f)
    return LoRALinear.from_linear(linear, r=r, alpha=alpha)


# ─────────────────────────────────────────────────────────────────────────────
# RoLoRA: initialisation
# ─────────────────────────────────────────────────────────────────────────────

class TestRoLoRAInit:
    def test_zero_b_means_output_equals_base(self):
        """At init (B=0), tanh(0)=0 → A@tanh(B)=0 → W_eff=W → output matches base."""
        linear = make_linear()
        rolora = RoLoRALinear.from_linear(linear, r=R, alpha=1.0, init_B="zeros")

        x = torch.randn(BATCH, IN)
        with torch.no_grad():
            expected = linear(x)
            actual = rolora(x)

        assert torch.allclose(actual, expected, atol=1e-6), (
            f"At init, RoLoRA output should match base.  "
            f"Max diff: {(actual - expected).abs().max().item()}"
        )

    def test_shapes(self):
        rolora = make_rolora()
        assert rolora.lora_A.shape == (IN, R)
        assert rolora.lora_B.shape == (R, IN)
        assert rolora.weight.shape == (OUT, IN)

    def test_weight_frozen(self):
        rolora = make_rolora()
        assert not rolora.weight.requires_grad

    def test_lora_params_trainable(self):
        rolora = make_rolora()
        assert rolora.lora_A.requires_grad
        assert rolora.lora_B.requires_grad

    def test_kaiming_init_A(self):
        rolora = make_rolora(init_A="kaiming")
        assert not torch.all(rolora.lora_A == 0)

    def test_orthogonal_init_A(self):
        """Orthogonal init: A^T A should be close to I_r."""
        rolora = make_rolora(init_A="orthogonal")
        A = rolora.lora_A
        gram = A.T @ A
        I = torch.eye(R)
        assert torch.allclose(gram, I, atol=1e-5), "Orthogonal init: A^T A should be I"

    def test_bias_preserved(self):
        linear = make_linear(bias=True)
        rolora = RoLoRALinear.from_linear(linear, r=R, alpha=1.0)
        assert rolora.bias is not None
        assert torch.allclose(rolora.bias.data, linear.bias.data)

    def test_no_bias(self):
        linear = make_linear(bias=False)
        rolora = RoLoRALinear.from_linear(linear, r=R, alpha=1.0)
        assert rolora.bias is None


# ─────────────────────────────────────────────────────────────────────────────
# RoLoRA: forward pass correctness
# ─────────────────────────────────────────────────────────────────────────────

class TestRoLoRAForward:
    def test_output_shape(self):
        rolora = make_rolora()
        x = torch.randn(BATCH, IN)
        out = rolora(x)
        assert out.shape == (BATCH, OUT)

    def test_batched_input(self):
        rolora = make_rolora()
        # 3D input (batch, seq, in)
        x = torch.randn(4, 8, IN)
        out = rolora(x)
        assert out.shape == (4, 8, OUT)

    def test_forward_matches_formula_after_update(self):
        """After a B update, verify the new input-dependent formula:
        output = W·x + s·(W@A)·tanh(B·x/√r)"""
        import math
        torch.manual_seed(1)
        rolora = make_rolora(alpha=float(R))  # scaling = 1.0

        with torch.no_grad():
            nn.init.normal_(rolora.lora_B, std=0.5)   # non-zero B

        x = torch.randn(BATCH, IN)

        with torch.no_grad():
            # New formula: tanh applied to the projected input, not the static B
            mid = torch.tanh(F.linear(x, rolora.lora_B) / math.sqrt(R))  # (batch, r)
            wa  = rolora.weight @ rolora.lora_A                            # (out, r)
            expected = (
                F.linear(x, rolora.weight, rolora.bias)
                + rolora.scaling * F.linear(mid, wa)
            )
            actual = rolora(x)

        assert torch.allclose(actual, expected, atol=1e-5), (
            f"Forward pass doesn't match formula. Max diff: {(actual - expected).abs().max()}"
        )

    def test_merge_emits_warning(self):
        """merge_weights() should emit a UserWarning and leave the weight unchanged."""
        import warnings
        rolora = make_rolora()
        w_before = rolora.weight.data.clone()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rolora.merge_weights()
        assert any(issubclass(w.category, UserWarning) for w in caught), \
            "merge_weights() should emit a UserWarning"
        assert torch.allclose(rolora.weight.data, w_before), \
            "merge_weights() should NOT change the weight"


# ─────────────────────────────────────────────────────────────────────────────
# RoLoRA: merge / unmerge
# ─────────────────────────────────────────────────────────────────────────────

class TestRoLoRAMerge:
    def test_merge_is_idempotent(self):
        """Two merge_weights() calls both emit warnings; weight stays unchanged."""
        import warnings
        rolora = make_rolora()
        w_before = rolora.weight.data.clone()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rolora.merge_weights()
            rolora.merge_weights()
        n_warnings = sum(1 for w in caught if issubclass(w.category, UserWarning))
        assert n_warnings >= 2, "Each merge_weights() call should emit a UserWarning"
        assert torch.allclose(rolora.weight.data, w_before), \
            "merge_weights() must never modify the weight"

    def test_unmerge_restores_original(self):
        """unmerge_weights() is a silent no-op; weight unchanged after merge+unmerge."""
        import warnings
        rolora = make_rolora()
        w_original = rolora.weight.data.clone()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            rolora.merge_weights()
        rolora.unmerge_weights()
        assert torch.allclose(rolora.weight.data, w_original), \
            "Weight should be unchanged after merge+unmerge (both are no-ops)"

    def test_update_norm_nonzero_after_B_update(self):
        """update_norm() returns a positive value when lora_B is non-zero."""
        rolora = make_rolora()
        with torch.no_grad():
            nn.init.normal_(rolora.lora_B, std=0.3)
        assert rolora.update_norm() > 0.0


# ─────────────────────────────────────────────────────────────────────────────
# RoLoRA: gradient flow
# ─────────────────────────────────────────────────────────────────────────────

class TestRoLoRAGradients:
    def test_gradients_flow_to_A_and_B(self):
        """Gradients flow to both A and B when B is non-zero.

        Note: at init B=0 → tanh(B)=0 → mid=0 → ∂L/∂A = s·W^T·∇_out·x^T·tanh(B)^T = 0.
        This is mathematically correct — A only receives gradient when B ≠ 0
        (the two matrices are coupled through tanh).  Hence we set B non-zero here.
        """
        rolora = make_rolora()
        with torch.no_grad():
            nn.init.normal_(rolora.lora_B, std=0.5)   # non-zero so grad flows to A

        x = torch.randn(BATCH, IN)
        target = torch.randn(BATCH, OUT)

        loss = F.mse_loss(rolora(x), target)
        loss.backward()

        assert rolora.lora_A.grad is not None, "No gradient on lora_A"
        assert rolora.lora_B.grad is not None, "No gradient on lora_B"
        assert not torch.all(rolora.lora_A.grad == 0), "Zero gradient on lora_A"
        assert not torch.all(rolora.lora_B.grad == 0), "Zero gradient on lora_B"

    def test_no_gradient_on_frozen_weight(self):
        rolora = make_rolora()
        x = torch.randn(BATCH, IN)
        target = torch.randn(BATCH, OUT)

        loss = F.mse_loss(rolora(x), target)
        loss.backward()

        assert rolora.weight.grad is None, "Frozen weight should have no gradient"

    def test_tanh_dampens_B_gradient_when_saturated(self):
        """When |B| is large, sech²(B) ≈ 0, so grad on B should be small."""
        rolora = make_rolora()
        with torch.no_grad():
            rolora.lora_B.fill_(10.0)   # highly saturated

        x = torch.randn(BATCH, IN)
        target = torch.randn(BATCH, OUT)
        loss = F.mse_loss(rolora(x), target)
        loss.backward()

        grad_norm_B = rolora.lora_B.grad.norm().item()
        # Gradient should be very small due to tanh saturation
        assert grad_norm_B < 0.1, (
            f"Expected small gradient on saturated B, got norm={grad_norm_B:.6f}"
        )

    def test_gradient_different_from_lora(self):
        """RoLoRA and standard LoRA should have different gradient dynamics."""
        torch.manual_seed(42)
        rolora = make_rolora(in_f=IN, out_f=OUT, r=R)
        lora = make_lora(in_f=IN, out_f=OUT, r=R)

        # Set same lora_B / lora_A values for fair comparison
        with torch.no_grad():
            nn.init.normal_(rolora.lora_B, std=0.3)
            # LoRA's A is (r, in), RoLoRA's A is (in, r) — just check norms differ
            nn.init.normal_(lora.lora_A, std=0.3)

        x = torch.randn(BATCH, IN)
        target = torch.randn(BATCH, OUT)

        rolora_loss = F.mse_loss(rolora(x), target)
        rolora_loss.backward()
        rolora_grad_norm = rolora.lora_A.grad.norm().item()

        lora_loss = F.mse_loss(lora(x), target)
        lora_loss.backward()
        lora_grad_norm = lora.lora_B.grad.norm().item()

        # They should differ (different parameterisations)
        assert rolora_grad_norm != lora_grad_norm


# ─────────────────────────────────────────────────────────────────────────────
# RoLoRA: diagnostics
# ─────────────────────────────────────────────────────────────────────────────

class TestRoLoRADiagnostics:
    def test_tanh_saturation_zero_at_init(self):
        rolora = make_rolora(init_B="zeros")
        assert rolora.tanh_saturation_fraction() == 0.0

    def test_tanh_saturation_high_when_B_large(self):
        rolora = make_rolora()
        with torch.no_grad():
            rolora.lora_B.fill_(5.0)
        assert rolora.tanh_saturation_fraction() > 0.9

    def test_update_norm_zero_at_init(self):
        rolora = make_rolora(init_B="zeros")
        assert rolora.update_norm() == pytest.approx(0.0, abs=1e-8)

    def test_parameter_count(self):
        rolora = make_rolora()
        counts = rolora.parameter_count()
        assert counts["trainable"] == IN * R + R * IN   # lora_A + lora_B
        assert counts["frozen"] == OUT * IN + OUT        # weight + bias


# ─────────────────────────────────────────────────────────────────────────────
# Standard LoRA: baseline correctness
# ─────────────────────────────────────────────────────────────────────────────

class TestLoRABaseline:
    def test_zero_b_matches_base(self):
        """Standard LoRA: B=0 at init → output equals base."""
        linear = make_linear()
        lora = LoRALinear.from_linear(linear, r=R, alpha=1.0)
        x = torch.randn(BATCH, IN)
        with torch.no_grad():
            assert torch.allclose(lora(x), linear(x), atol=1e-6)

    def test_output_shape(self):
        lora = make_lora()
        assert lora(torch.randn(BATCH, IN)).shape == (BATCH, OUT)

    def test_merge_unmerge(self):
        torch.manual_seed(5)
        lora = make_lora()
        with torch.no_grad():
            nn.init.normal_(lora.lora_B, std=0.3)

        x = torch.randn(BATCH, IN)
        with torch.no_grad():
            out_before = lora(x).clone()
        w_original = lora.weight.data.clone()

        lora.merge_weights()
        with torch.no_grad():
            out_merged = lora(x)
        assert torch.allclose(out_merged, out_before, atol=1e-5)

        lora.unmerge_weights()
        assert torch.allclose(lora.weight.data, w_original, atol=1e-6)

    def test_gradient_flow(self):
        lora = make_lora()
        loss = F.mse_loss(lora(torch.randn(BATCH, IN)), torch.randn(BATCH, OUT))
        loss.backward()
        assert lora.lora_A.grad is not None
        assert lora.lora_B.grad is not None
        assert lora.weight.grad is None


# ─────────────────────────────────────────────────────────────────────────────
# Skew-symmetric mode
# ─────────────────────────────────────────────────────────────────────────────

class TestSkewSymmetricMode:
    def test_output_shape(self):
        linear = make_linear(in_f=16, out_f=16, bias=False)
        rolora = RoLoRALinear.from_linear(linear, r=4, alpha=1.0, skew_symmetric=True)
        x = torch.randn(4, 16)
        out = rolora(x)
        assert out.shape == (4, 16)

    def test_output_differs_from_normal_mode(self):
        """Skew-symmetric mode should produce different outputs than normal mode."""
        torch.manual_seed(10)
        linear = make_linear(in_f=16, out_f=16, bias=False)
        rolora_normal = RoLoRALinear.from_linear(linear, r=4, alpha=1.0, skew_symmetric=False)
        rolora_skew = RoLoRALinear.from_linear(linear, r=4, alpha=1.0, skew_symmetric=True)

        # Copy same A and B
        with torch.no_grad():
            rolora_skew.lora_A.copy_(rolora_normal.lora_A)
            rolora_skew.lora_B.copy_(rolora_normal.lora_B)
            nn.init.normal_(rolora_skew.lora_B, std=0.5)
            rolora_normal.lora_B.copy_(rolora_skew.lora_B)

        x = torch.randn(4, 16)
        with torch.no_grad():
            out_normal = rolora_normal(x)
            out_skew = rolora_skew(x)

        # Outputs should differ (skew-symmetric uses antisymmetrised update)
        assert not torch.allclose(out_normal, out_skew, atol=1e-5)
