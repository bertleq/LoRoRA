"""
Benchmark RoLoRA variants against standard LoRA and CrossLoRA on Qwen 2.5 0.5B Instruct.

Two modes:

  Default — real HF model on a GPU cluster:
    python examples/benchmark_example.py \\
        --dataset      data/train.json   \\
        --val-dataset  data/val.json     \\
        --output-dir   ./benchmark_out   \\
        --r            16                \\
        --alpha        32                \\
        --epochs       3

  Synthetic — CPU-only TinyTransformer (no GPU, no dataset needed):
    python examples/benchmark_example.py --synthetic

Variants compared (HF mode):
  - LoRA (baseline)
  - RoLoRA with Kaiming init      (W·x + s·W@A·tanh(B·x/√r))
  - RoLoRA with orthogonal init
  - RoLoRA + orthogonality regularisation
  - CrossLoRA                     (W·x + s·B·tanh(A·x/√r) + s²·W·W^T·adapter)
  - NLLoRA                        (W·x + (α/r)·B·tanh(A·x/√r))
  - GramLoRA                      (W·x + s·B·(A·x/√r) + s²·W·W^T·adapter)

Metrics reported:
  - Convergence AUC (area under loss curve, lower = better)
  - Final validation loss  /  perplexity
  - Gradient stability (CV of grad norms, lower = more stable)
  - Mean weight update norm
  - Mean effective rank of ΔW
  - Representation spread  (higher = more distinct token representations)
  - Representation isotropy (higher = better-structured hidden space)
  - Trainable parameter count
  - Wall-clock runtime

Adapter checkpoints and training history are saved to --output-dir/<method>.
Pass --plot / --save-plot to produce a comparison figure.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from benchmark import (
    BenchmarkConfig,
    HFBenchmarkConfig,
    run_benchmark,
    run_hf_benchmark,
)
from rolora import QWEN25_ATTN_MODULES, QWEN25_ALL_MODULES


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Benchmark RoLoRA vs LoRA on Qwen 2.5 0.5B Instruct (or synthetic)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Mode ──────────────────────────────────────────────────────────────
    p.add_argument("--synthetic", action="store_true",
                   help="Run the lightweight CPU-only synthetic benchmark instead")

    # ── Data (HF mode) ────────────────────────────────────────────────────
    p.add_argument("--dataset",        default="",   help="Path to train JSON / JSONL (required for HF mode)")
    p.add_argument("--val-dataset",    default=None, help="Path to val JSON / JSONL (optional)")
    p.add_argument("--val-fraction",   type=float, default=0.1,
                   help="Val split fraction when --val-dataset is not provided")
    p.add_argument("--max-length",     type=int,   default=512,  help="Max sequence length")
    p.add_argument("--prompt-key",     default="prompt",     help="JSON key for the prompt")
    p.add_argument("--completion-key", default="completion", help="JSON key for the completion")
    p.add_argument("--no-chat-template", action="store_true",
                   help="Use simple concatenation instead of the chat template")

    # ── Model (HF mode) ───────────────────────────────────────────────────
    p.add_argument("--model",     default="Qwen/Qwen2.5-0.5B-Instruct",
                   help="HuggingFace model name or local path")
    p.add_argument("--dtype",     default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--attn-impl", default="eager",
                   choices=["eager", "sdpa", "flash_attention_2"])
    p.add_argument("--no-grad-ckpt", action="store_true",
                   help="Disable gradient checkpointing")
    p.add_argument("--compile",   action="store_true", help="Enable torch.compile")

    # ── Adapter ───────────────────────────────────────────────────────────
    p.add_argument("--r",      type=int,   default=16)
    p.add_argument("--alpha",  type=float, default=32.0)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--target",  default="attn",
                   choices=["attn", "all"],
                   help="'attn' = q/k/v/o_proj only.  'all' = + gate/up/down_proj")

    # ── Geometry regularisation ────────────────────────────────────────────
    p.add_argument("--ortho-reg",     type=float, default=0.0,
                   help="Orthogonality regularisation weight (0 = disabled)")
    p.add_argument("--token-sep-reg", type=float, default=0.0,
                   help="Token-separation regularisation weight (0 = disabled)")

    # ── Training ──────────────────────────────────────────────────────────
    p.add_argument("--epochs",      type=int,   default=3)
    p.add_argument("--batch-size",  type=int,   default=4)
    p.add_argument("--grad-accum",  type=int,   default=8)
    p.add_argument("--lr",          type=float, default=2e-4)
    p.add_argument("--warmup",      type=float, default=0.05)
    p.add_argument("--eval-steps",  type=int,   default=100)
    p.add_argument("--log-steps",   type=int,   default=10)
    p.add_argument("--save-steps",  type=int,   default=500)
    p.add_argument("--num-workers", type=int,   default=4)
    p.add_argument("--output-dir",  default="./benchmark_output")
    p.add_argument("--seed",        type=int,   default=42)

    # ── Benchmark variants ────────────────────────────────────────────────
    p.add_argument("--no-lora",        action="store_true", help="Skip LoRA baseline")
    p.add_argument("--no-kaiming",     action="store_true", help="Skip RoLoRA Kaiming variant")
    p.add_argument("--no-ortho-init",  action="store_true", help="Skip RoLoRA orthogonal-init variant")
    p.add_argument("--no-ortho-reg",   action="store_true", help="Skip RoLoRA + ortho-reg variant")
    p.add_argument("--no-cross-lora",  action="store_true", help="Skip CrossLoRA variant")
    p.add_argument("--no-nl-lora",     action="store_true", help="Skip NLLoRA variant")
    p.add_argument("--no-gram-lora",   action="store_true", help="Skip GramLoRA variant")
    p.add_argument("--cross-lora-init-s", type=float, default=0.01,
                   help="Initial value of the learnable scale s for CrossLoRA and GramLoRA")

    # ── Output ────────────────────────────────────────────────────────────
    p.add_argument("--plot",      action="store_true", help="Show matplotlib comparison plot")
    p.add_argument("--save-plot", default=None,         help="Save plot to this path (e.g. bench.png)")

    # ── Synthetic-mode overrides ───────────────────────────────────────────
    p.add_argument("--hidden-dim",  type=int, default=64,   help="[synthetic] TinyTransformer hidden dim")
    p.add_argument("--num-layers",  type=int, default=2,    help="[synthetic] TinyTransformer num layers")
    p.add_argument("--samples",     type=int, default=2000, help="[synthetic] Number of synthetic samples")

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Analysis helper
# ─────────────────────────────────────────────────────────────────────────────

def _print_analysis(results) -> None:
    import math

    print("\n" + "=" * 60)
    print("ANALYSIS")
    print("=" * 60)

    methods   = list(results.metrics.keys())
    lora_name = next((m for m in methods if "baseline" in m.lower()), methods[0])
    rolora_names = [m for m in methods if m != lora_name]

    lora_loss = results.metrics[lora_name].get("final_eval_loss", float("nan"))

    for rm in rolora_names:
        rm_loss = results.metrics[rm].get("final_eval_loss", float("nan"))
        if rm_loss < lora_loss:
            print(f"  ✓  {rm}: lower val loss than {lora_name}")
            print(f"      ({rm_loss:.4f} vs {lora_loss:.4f})")
        else:
            delta = rm_loss - lora_loss
            print(f"  ~  {rm}: val loss {delta:+.4f} vs {lora_name}")

        # Perplexity
        rm_ppl = results.metrics[rm].get("perplexity", float("nan"))
        if not math.isnan(rm_ppl):
            lora_ppl = results.metrics[lora_name].get(
                "perplexity",
                math.exp(min(lora_loss, 20.0)) if not math.isnan(lora_loss) else float("nan"),
            )
            if rm_ppl < lora_ppl:
                print(f"       perplexity: {rm_ppl:.2f} vs {lora_ppl:.2f} → better")

        # Representation geometry
        lora_spread = results.metrics[lora_name].get("representation_spread", 0.0)
        rm_spread   = results.metrics[rm].get("representation_spread", 0.0)
        if rm_spread > lora_spread * 1.05:
            print(f"  ✓  {rm}: wider token rep. spread "
                  f"({rm_spread:.4f} vs {lora_spread:.4f}) → less token confusion")

        lora_iso = results.metrics[lora_name].get("representation_isotropy", 0.0)
        rm_iso   = results.metrics[rm].get("representation_isotropy", 0.0)
        if rm_iso > lora_iso * 1.05:
            print(f"  ✓  {rm}: better isotropy "
                  f"({rm_iso:.4f} vs {lora_iso:.4f}) → more uniform hidden space")

    # Gradient stability comparison
    lora_gs = results.metrics[lora_name].get("grad_stability", float("nan"))
    for rm in rolora_names:
        rm_gs = results.metrics[rm].get("grad_stability", float("nan"))
        if rm_gs < lora_gs * 0.95:
            print(f"  ✓  {rm}: more stable gradients "
                  f"(CV={rm_gs:.4f} vs {lora_gs:.4f})")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    # ── Synthetic benchmark (no real model / no dataset needed) ───────────
    if args.synthetic:
        print("\nRunning synthetic CPU benchmark …")
        config = BenchmarkConfig(
            vocab_size=256,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_heads=4,
            max_seq_len=32,
            num_samples=args.samples,
            seq_len=32,
            batch_size=16,
            r=args.r,
            alpha=float(args.r),
            target_modules=["q_proj", "v_proj"],
            num_epochs=args.epochs,
            learning_rate=args.lr,
            seed=args.seed,
            include_rolora_orthogonal_init=not args.no_ortho_init,
            include_rolora_skew_symmetric=False,
            include_cross_lora=not args.no_cross_lora,
            include_nl_lora=not args.no_nl_lora,
            include_gram_lora=not args.no_gram_lora,
        )
        results = run_benchmark(config, verbose=True)

    # ── HF benchmark on Qwen 2.5 0.5B Instruct ────────────────────────────
    else:
        if not args.dataset:
            raise SystemExit(
                "ERROR: --dataset is required in HF mode.\n"
                "Pass --synthetic to run the CPU-only benchmark without a dataset."
            )

        target_modules = list(
            QWEN25_ALL_MODULES if args.target == "all" else QWEN25_ATTN_MODULES
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        config = HFBenchmarkConfig(
            # Model
            model_name_or_path=args.model,
            dtype=args.dtype,
            attn_implementation=args.attn_impl,
            gradient_checkpointing=not args.no_grad_ckpt,
            torch_compile=args.compile,

            # Data
            dataset_path=args.dataset,
            val_dataset_path=args.val_dataset,
            val_fraction=args.val_fraction,
            max_length=args.max_length,
            prompt_key=args.prompt_key,
            completion_key=args.completion_key,
            use_chat_template=not args.no_chat_template,
            mask_prompt_loss=True,

            # Adapter
            r=args.r,
            alpha=args.alpha,
            dropout=args.dropout,
            target_modules=target_modules,

            # Geometry regularisation
            use_orthogonal_reg=(args.ortho_reg > 0),
            orthogonal_reg_weight=args.ortho_reg if args.ortho_reg > 0 else 1e-4,
            use_token_sep_reg=(args.token_sep_reg > 0),
            token_sep_reg_weight=args.token_sep_reg if args.token_sep_reg > 0 else 1e-3,

            # Training
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            warmup_ratio=args.warmup,
            eval_steps=args.eval_steps,
            log_steps=args.log_steps,
            save_steps=args.save_steps,
            output_dir=args.output_dir,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            seed=args.seed,

            # Variants
            include_lora=not args.no_lora,
            include_rolora_kaiming=not args.no_kaiming,
            include_rolora_orthogonal=not args.no_ortho_init,
            include_rolora_ortho_reg=not args.no_ortho_reg,
            include_cross_lora=not args.no_cross_lora,
            include_nl_lora=not args.no_nl_lora,
            include_gram_lora=not args.no_gram_lora,
            cross_lora_init_s=args.cross_lora_init_s,
        )

        eff_batch = args.batch_size * args.grad_accum
        variants = []
        if not args.no_lora:        variants.append("LoRA")
        if not args.no_kaiming:     variants.append("RoLoRA (kaiming)")
        if not args.no_ortho_init:  variants.append("RoLoRA (ortho init)")
        if not args.no_ortho_reg:   variants.append("RoLoRA + ortho reg")
        if not args.no_cross_lora:  variants.append("CrossLoRA")
        if not args.no_nl_lora:     variants.append("NLLoRA")
        if not args.no_gram_lora:   variants.append("GramLoRA")
        print(f"\nDevice          : {device}")
        print(f"Model           : {args.model}")
        print(f"Target modules  : {target_modules}")
        print(f"r={args.r}  alpha={args.alpha}  dropout={args.dropout}")
        print(f"Effective batch : {args.batch_size} × {args.grad_accum} = {eff_batch}")
        print(f"Variants        : {', '.join(variants)}\n")

        results = run_hf_benchmark(config, verbose=True)

    # ── Summary table ─────────────────────────────────────────────────────
    results.print_summary()

    # ── Detailed per-method metrics ───────────────────────────────────────
    print("\nDetailed per-method metrics:")
    for method, metrics in results.metrics.items():
        print(f"\n  {method}")
        for k, v in sorted(metrics.items()):
            if k == "n_trainable_params":
                print(f"    {k:<32} {int(v):>12,}")
            else:
                print(f"    {k:<32} {v:>12.4f}")

    # ── Analysis commentary ───────────────────────────────────────────────
    _print_analysis(results)

    # ── Optional plot ─────────────────────────────────────────────────────
    if args.plot or args.save_plot:
        results.plot(save_path=args.save_plot)


if __name__ == "__main__":
    main()
