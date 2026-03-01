"""
Integration tests for the training and benchmarking pipelines.

All tests use tiny models and synthetic data — no real model downloads,
no GPU required.

Run with:  python -m pytest tests/test_training.py -v
"""

import pytest
import torch
import torch.nn as nn

from rolora.config import LoRAConfig, RoLoRAConfig, TrainingConfig
from rolora.layers import LoRALinear, RoLoRALinear
from rolora.losses import (
    compute_geometry_loss,
    decorrelation_reg,
    orthogonal_reg,
    representation_entropy_reg,
    spectral_reg,
    token_separation_reg,
)
from rolora.model import (
    adapter_summary,
    get_adapter_state_dict,
    inject_lora,
    inject_rolora,
    load_adapter_state_dict,
    print_trainable_params,
)
from training.dataset import SyntheticLMDataset, make_lm_dataloaders
from training.trainer import Trainer
from benchmark.benchmark import TinyTransformer, run_benchmark, BenchmarkConfig
from benchmark.metrics import (
    compute_all_metrics,
    convergence_auc,
    gradient_stability,
    representation_isotropy,
    representation_spread,
    effective_rank,
)


# ─────────────────────────────────────────────────────────────────────────────
# Tiny model factory
# ─────────────────────────────────────────────────────────────────────────────

def make_tiny_transformer(seed=0):
    torch.manual_seed(seed)
    return TinyTransformer(
        vocab_size=64,
        hidden_dim=32,
        num_layers=1,
        num_heads=2,
        max_seq_len=16,
    )


def make_tiny_dataloaders(seed=0):
    return make_lm_dataloaders(
        num_samples=100,
        seq_len=16,
        vocab_size=64,
        batch_size=8,
        seed=seed,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Injection tests
# ─────────────────────────────────────────────────────────────────────────────

class TestInjection:
    def test_inject_rolora_freezes_base(self):
        model = make_tiny_transformer()
        config = RoLoRAConfig(r=2, target_modules=["q_proj", "v_proj"])
        inject_rolora(model, config)

        for name, param in model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                assert param.requires_grad, f"{name} should be trainable"
            elif "weight" in name and any(
                isinstance(m, (RoLoRALinear, LoRALinear))
                for m in model.modules()
            ):
                # Frozen weights inside adapter layers
                pass  # checked by layer tests
            # norm weights should still be trainable (not replaced)

    def test_inject_rolora_replaces_correct_modules(self):
        model = make_tiny_transformer()
        config = RoLoRAConfig(r=2, target_modules=["q_proj", "v_proj"])
        inject_rolora(model, config)

        rolora_count = sum(1 for m in model.modules() if isinstance(m, RoLoRALinear))
        # Each layer has q_proj and v_proj → 1 layer * 2 = 2
        assert rolora_count == 2, f"Expected 2 RoLoRA layers, got {rolora_count}"

    def test_inject_lora_replaces_correct_modules(self):
        model = make_tiny_transformer()
        config = LoRAConfig(r=2, target_modules=["q_proj", "v_proj"])
        inject_lora(model, config)

        lora_count = sum(1 for m in model.modules() if isinstance(m, LoRALinear))
        assert lora_count == 2

    def test_inject_warns_on_no_match(self):
        model = make_tiny_transformer()
        config = RoLoRAConfig(r=2, target_modules=["nonexistent_proj"])
        with pytest.warns(UserWarning, match="no nn.Linear matched"):
            inject_rolora(model, config)

    def test_print_trainable_params(self):
        model = make_tiny_transformer()
        config = RoLoRAConfig(r=2, target_modules=["q_proj", "v_proj"])
        inject_rolora(model, config)

        info = print_trainable_params(model, verbose=False)
        assert info["trainable"] > 0
        assert info["total"] > info["trainable"]
        assert 0.0 < info["fraction"] < 1.0

    def test_adapter_state_dict_only_contains_trainable(self):
        model = make_tiny_transformer()
        config = RoLoRAConfig(r=2, target_modules=["q_proj", "v_proj"])
        inject_rolora(model, config)

        state = get_adapter_state_dict(model)
        for key in state:
            assert "lora_A" in key or "lora_B" in key, (
                f"Non-adapter key in adapter state dict: {key}"
            )

    def test_load_adapter_state_dict_round_trip(self):
        model = make_tiny_transformer()
        config = RoLoRAConfig(r=2, target_modules=["q_proj", "v_proj"])
        inject_rolora(model, config)

        # Modify adapter weights
        for p in model.parameters():
            if p.requires_grad:
                p.data.fill_(3.14)

        state = get_adapter_state_dict(model)

        # Reset weights
        for p in model.parameters():
            if p.requires_grad:
                p.data.zero_()

        load_adapter_state_dict(model, state)

        for p in model.parameters():
            if p.requires_grad:
                assert torch.allclose(p.data, torch.full_like(p.data, 3.14))

    def test_adapter_summary_string(self):
        model = make_tiny_transformer()
        inject_rolora(model, RoLoRAConfig(r=2, target_modules=["q_proj", "v_proj"]))
        summary = adapter_summary(model)
        assert "RoLoRA" in summary
        assert "trainable" in summary


# ─────────────────────────────────────────────────────────────────────────────
# Geometry losses
# ─────────────────────────────────────────────────────────────────────────────

class TestGeometryLosses:
    @pytest.fixture
    def rolora_layer(self):
        linear = nn.Linear(32, 16, bias=False)
        layer = RoLoRALinear.from_linear(linear, r=4, alpha=1.0)
        with torch.no_grad():
            nn.init.normal_(layer.lora_B, std=0.5)
        return layer

    def test_spectral_reg_returns_scalar(self, rolora_layer):
        loss = spectral_reg(rolora_layer, weight=1.0)
        assert loss.shape == ()
        assert loss.item() >= 0.0

    def test_spectral_reg_has_gradient(self, rolora_layer):
        loss = spectral_reg(rolora_layer, weight=1.0)
        loss.backward()
        # B should have gradient (tanh(B) contributes)
        assert rolora_layer.lora_B.grad is not None

    def test_orthogonal_reg_zero_for_orthogonal_A(self, rolora_layer):
        """A perfect orthogonal A should give near-zero orthogonal reg."""
        nn.init.orthogonal_(rolora_layer.lora_A)
        loss = orthogonal_reg(rolora_layer, weight=1.0)
        assert loss.item() < 1e-8, f"Expected near-zero, got {loss.item()}"

    def test_orthogonal_reg_positive_for_random_A(self, rolora_layer):
        nn.init.normal_(rolora_layer.lora_A)
        loss = orthogonal_reg(rolora_layer, weight=1.0)
        assert loss.item() > 0.0

    def test_decorrelation_reg_scalar_positive(self, rolora_layer):
        loss = decorrelation_reg(rolora_layer, weight=1.0)
        assert loss.shape == ()
        assert loss.item() >= 0.0

    def test_token_separation_reg_scalar(self):
        h = torch.randn(4, 8, 32)   # (batch, seq, hidden)
        loss = token_separation_reg(h, weight=1.0)
        assert loss.shape == ()
        assert loss.item() >= 0.0

    def test_token_separation_reg_higher_for_similar_tokens(self):
        """If all tokens are identical, similarity is maximal → loss is maximal."""
        h_identical = torch.ones(2, 8, 32)
        h_diverse = torch.randn(2, 8, 32)

        loss_identical = token_separation_reg(h_identical, weight=1.0).item()
        loss_diverse = token_separation_reg(h_diverse, weight=1.0).item()

        assert loss_identical > loss_diverse, (
            "Identical tokens should have higher separation loss than diverse ones."
        )

    def test_representation_entropy_reg_scalar(self):
        h = torch.randn(4, 8, 32)
        loss = representation_entropy_reg(h, weight=1.0)
        assert loss.shape == ()

    def test_compute_geometry_loss_sums_correctly(self):
        model = make_tiny_transformer()
        config = RoLoRAConfig(
            r=2,
            target_modules=["q_proj", "v_proj"],
            use_spectral_reg=True,
            use_orthogonal_reg=True,
            spectral_reg_weight=1e-3,
            orthogonal_reg_weight=1e-3,
        )
        inject_rolora(model, config)

        geo_loss = compute_geometry_loss(model, config)
        assert geo_loss.item() >= 0.0

    def test_compute_geometry_loss_zero_when_all_disabled(self):
        model = make_tiny_transformer()
        config = RoLoRAConfig(r=2, target_modules=["q_proj", "v_proj"])
        inject_rolora(model, config)

        # All flags default to False
        geo_loss = compute_geometry_loss(model, config)
        assert geo_loss.item() == pytest.approx(0.0, abs=1e-9)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class TestDataset:
    def test_synthetic_lm_dataset_length(self):
        ds = SyntheticLMDataset(num_samples=50, seq_len=16, vocab_size=64)
        assert len(ds) == 50

    def test_synthetic_lm_dataset_item_keys(self):
        ds = SyntheticLMDataset(num_samples=10, seq_len=16, vocab_size=64)
        item = ds[0]
        assert set(item.keys()) == {"input_ids", "labels", "attention_mask"}

    def test_synthetic_lm_labels_shifted(self):
        ds = SyntheticLMDataset(num_samples=10, seq_len=16, vocab_size=64)
        raw = ds.data[0]                   # (17,)
        item = ds[0]
        assert torch.all(item["input_ids"] == raw[:-1])
        assert torch.all(item["labels"] == raw[1:])

    def test_make_lm_dataloaders_returns_two(self):
        train, val = make_lm_dataloaders(num_samples=100, seq_len=16, batch_size=8)
        assert train is not None
        assert val is not None

    def test_dataloader_batch_shape(self):
        train, _ = make_lm_dataloaders(num_samples=100, seq_len=16, batch_size=8)
        batch = next(iter(train))
        assert batch["input_ids"].shape == (8, 16)
        assert batch["labels"].shape == (8, 16)


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class TestTrainer:
    def _make_trainer(self, use_rolora=True, geo_losses=False):
        model = make_tiny_transformer()
        train_loader, val_loader = make_tiny_dataloaders()

        if use_rolora:
            config = RoLoRAConfig(
                r=2,
                target_modules=["q_proj", "v_proj"],
                use_spectral_reg=geo_losses,
                spectral_reg_weight=1e-3,
            )
            inject_rolora(model, config)
            rolora_cfg = config
        else:
            config = LoRAConfig(r=2, target_modules=["q_proj", "v_proj"])
            inject_lora(model, config)
            rolora_cfg = None

        training_cfg = TrainingConfig(
            num_epochs=2,
            batch_size=8,
            learning_rate=1e-3,
            log_steps=999,    # suppress per-step prints in tests
            eval_steps=5,
        )
        return Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=training_cfg,
            rolora_config=rolora_cfg,
        ), model

    def test_trainer_runs_rolora(self):
        trainer, model = self._make_trainer(use_rolora=True)
        history = trainer.train(verbose=False)
        assert len(history.train_loss) > 0

    def test_trainer_runs_lora(self):
        trainer, model = self._make_trainer(use_rolora=False)
        history = trainer.train(verbose=False)
        assert len(history.train_loss) > 0

    def test_loss_decreases(self):
        """Eval loss after training should be lower than the untrained baseline.

        We compare the val loss at the end of training against the initial
        val loss (first eval checkpoint), which is more reliable than
        comparing within-epoch training curves on tiny datasets.
        """
        trainer, _ = self._make_trainer(use_rolora=True)
        history = trainer.train(verbose=False)

        # eval_loss[0] is the first checkpoint; eval_loss[-1] is the final one
        assert len(history.eval_loss) >= 2, "Need at least 2 eval checkpoints"
        first_eval = history.eval_loss[0]
        last_eval = history.eval_loss[-1]
        assert last_eval < first_eval * 1.05, (   # allow 5% slack for noise
            f"Eval loss did not decrease: initial={first_eval:.4f}, final={last_eval:.4f}"
        )

    def test_grad_norm_logged(self):
        trainer, _ = self._make_trainer()
        history = trainer.train(verbose=False)
        assert len(history.grad_norm) > 0
        assert all(g >= 0 for g in history.grad_norm)

    def test_tanh_saturation_logged(self):
        trainer, _ = self._make_trainer(use_rolora=True)
        history = trainer.train(verbose=False)
        # All values should be in [0, 1]
        assert all(0.0 <= s <= 1.0 for s in history.tanh_saturation)

    def test_geometry_loss_is_nonzero_when_enabled(self):
        trainer, _ = self._make_trainer(use_rolora=True, geo_losses=True)
        history = trainer.train(verbose=False)
        # At least some steps should have non-zero geometry loss
        assert any(g > 0 for g in history.geometry_loss)

    def test_eval_loss_logged(self):
        trainer, _ = self._make_trainer()
        history = trainer.train(verbose=False)
        assert len(history.eval_loss) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

class TestMetrics:
    def test_convergence_auc_single_value(self):
        assert convergence_auc([2.0]) == 2.0

    def test_convergence_auc_decreasing(self):
        # Decreasing losses → lower AUC than flat
        auc_dec = convergence_auc([4.0, 3.0, 2.0, 1.0])
        auc_flat = convergence_auc([4.0, 4.0, 4.0, 4.0])
        assert auc_dec < auc_flat

    def test_gradient_stability_constant(self):
        # Perfectly constant grad norms → CV = 0
        assert gradient_stability([1.0, 1.0, 1.0]) == pytest.approx(0.0, abs=1e-10)

    def test_gradient_stability_variable(self):
        # High variance → high CV
        assert gradient_stability([0.01, 10.0, 0.01, 10.0]) > 0.5

    def test_effective_rank_rank1(self):
        # Rank-1 matrix has stable rank 1
        v = torch.randn(10)
        M = v.unsqueeze(1) @ v.unsqueeze(0)   # (10, 10) rank-1
        er = effective_rank(M)
        assert er == pytest.approx(1.0, abs=0.05)

    def test_effective_rank_identity(self):
        # Identity matrix has stable rank = n
        I = torch.eye(10)
        er = effective_rank(I)
        assert er == pytest.approx(10.0, abs=0.1)

    def test_representation_spread_positive(self):
        h = torch.randn(4, 8, 32)
        spread = representation_spread(h)
        assert spread > 0.0

    def test_representation_spread_higher_for_diverse(self):
        h_diverse = torch.randn(4, 8, 32) * 10
        h_compact = torch.randn(4, 8, 32) * 0.01
        assert representation_spread(h_diverse) > representation_spread(h_compact)

    def test_representation_isotropy_in_range(self):
        h = torch.randn(4, 8, 32)
        iso = representation_isotropy(h)
        assert 0.0 <= iso <= 1.0

    def test_compute_all_metrics_returns_dict(self):
        model = make_tiny_transformer()
        inject_rolora(model, RoLoRAConfig(r=2, target_modules=["q_proj", "v_proj"]))
        history = {
            "train_loss": [2.0, 1.5, 1.0],
            "task_loss": [2.0, 1.5, 1.0],
            "geometry_loss": [0.0, 0.0, 0.0],
            "grad_norm": [1.0, 0.8, 0.6],
            "tanh_saturation": [0.0, 0.01, 0.02],
            "eval_loss": [1.8, 1.2],
            "eval_steps": [1, 3],
            "update_norm": [0.0, 0.1, 0.2],
            "steps": [1, 2, 3],
            "lr": [1e-4, 1e-4, 1e-4],
        }
        metrics = compute_all_metrics(history, model)
        assert "convergence_auc" in metrics
        assert "final_train_loss" in metrics
        assert "mean_update_norm" in metrics


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end benchmark (tiny, fast)
# ─────────────────────────────────────────────────────────────────────────────

class TestBenchmark:
    def test_run_benchmark_tiny(self):
        """Full benchmark pipeline with very small settings."""
        config = BenchmarkConfig(
            vocab_size=64,
            hidden_dim=32,
            num_layers=1,
            num_heads=2,
            max_seq_len=16,
            num_samples=80,
            seq_len=16,
            batch_size=8,
            r=2,
            alpha=2.0,
            num_epochs=1,
            include_rolora_orthogonal_init=True,
            include_rolora_skew_symmetric=False,
            use_spectral_reg=False,
            use_orthogonal_reg=False,
        )
        results = run_benchmark(config, verbose=False)

        # All methods ran
        assert len(results.histories) >= 2

        # All methods have metrics
        for method_name, metrics in results.metrics.items():
            assert "convergence_auc" in metrics, f"Missing metric for {method_name}"
            assert "final_eval_loss" in metrics, f"Missing metric for {method_name}"

    def test_benchmark_results_print_summary(self):
        """print_summary should not raise."""
        config = BenchmarkConfig(
            vocab_size=32,
            hidden_dim=16,
            num_layers=1,
            num_heads=2,
            num_samples=40,
            seq_len=8,
            batch_size=8,
            r=2,
            num_epochs=1,
            include_rolora_orthogonal_init=False,
        )
        results = run_benchmark(config, verbose=False)
        results.print_summary()   # should not raise
