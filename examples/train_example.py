"""
Fine-tune Qwen 2.5 0.5B Instruct with RoLoRA, LoRA, or CrossLoRA on a JSON dataset.

Expected dataset format (JSON array or JSONL):
    [
        {"prompt": "What is 2+2?",  "completion": "4"},
        {"prompt": "Explain LoRA.", "completion": "LoRA is …"},
        ...
    ]

Run on a GPU cluster:
    python examples/train_example.py \\
        --dataset      data/train.json \\
        --val-dataset  data/val.json   \\
        --output-dir   ./outputs/run1  \\
        --adapter      rolora          \\
        --epochs       3               \\
        --batch-size   4               \\
        --grad-accum   8               \\
        --r            16              \\
        --alpha        32

Adapter types (--adapter):
  rolora      RoLoRA    W·x + s·W@A·tanh(B·x/√r)                        [default]
  lora        LoRA      (W + α/r·B@A)·x
  nl_lora     NLLoRA    W·x + (α/r)·B·tanh(A·x/√r)
  cross_lora  CrossLoRA W·x + s·B·tanh(A·x/√r) + s²·W·W^T·adapter
  gram_lora   GramLoRA  W·x + s·B·(A·x/√r) + s²·W·W^T·adapter   (linear CrossLoRA)

The adapter weights (~50 MB for r=16) are saved to --output-dir.
To merge them into the base model for deployment, pass --merge at the end.
(merge is not supported for CrossLoRA.)
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from rolora import (
    CrossLoRAConfig,
    GramLoRAConfig,
    HFTrainingConfig,
    LoRAConfig,
    NLLoRAConfig,
    QWEN25_ATTN_MODULES,
    QWEN25_ALL_MODULES,
    RoLoRAConfig,
    adapter_summary,
    inject_cross_lora,
    inject_gram_lora,
    inject_lora,
    inject_nl_lora,
    inject_rolora,
    merge_adapter_weights,
    print_trainable_params,
)
from training import Trainer, make_hf_dataloaders


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune Qwen 2.5 0.5B with RoLoRA / LoRA / CrossLoRA")

    # Data
    p.add_argument("--dataset",      required=True, help="Path to train JSON / JSONL")
    p.add_argument("--val-dataset",  default=None,  help="Path to val JSON / JSONL (optional)")
    p.add_argument("--val-fraction", type=float, default=0.1,
                   help="Val split fraction when --val-dataset is not provided")
    p.add_argument("--max-length",   type=int,   default=512,   help="Max sequence length")
    p.add_argument("--prompt-key",   default="prompt",     help="JSON key for the prompt")
    p.add_argument("--completion-key", default="completion", help="JSON key for the completion")
    p.add_argument("--no-chat-template", action="store_true",
                   help="Use simple concatenation instead of the chat template")

    # Model
    p.add_argument("--model",        default="Qwen/Qwen2.5-0.5B-Instruct",
                   help="HuggingFace model name or local path")
    p.add_argument("--dtype",        default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--attn-impl",    default="eager",
                   choices=["eager", "sdpa", "flash_attention_2"])
    p.add_argument("--no-grad-ckpt", action="store_true",
                   help="Disable gradient checkpointing")
    p.add_argument("--compile",      action="store_true", help="Enable torch.compile")

    # Adapter
    p.add_argument("--adapter",      default="rolora",
                   choices=["rolora", "lora", "nl_lora", "cross_lora", "gram_lora"],
                   help="Adapter type: rolora | lora | nl_lora | cross_lora | gram_lora")
    p.add_argument("--r",            type=int,   default=16)
    p.add_argument("--alpha",        type=float, default=32.0)
    p.add_argument("--dropout",      type=float, default=0.05)
    p.add_argument("--target",       default="attn",
                   choices=["attn", "all"],
                   help="'attn' = q/k/v/o_proj only.  'all' = + gate/up/down_proj")
    p.add_argument("--init",         default="orthogonal",
                   choices=["kaiming", "orthogonal", "gaussian"],
                   help="[rolora only] Initialisation strategy for lora_A")
    p.add_argument("--cross-lora-init-s", type=float, default=0.01,
                   help="[cross_lora only] Initial value of learnable scale s")

    # Geometry regularisation
    p.add_argument("--ortho-reg",    type=float, default=0.0,
                   help="Orthogonality regularisation weight (0 = disabled)")
    p.add_argument("--token-sep-reg", type=float, default=0.0,
                   help="Token-separation regularisation weight (0 = disabled)")

    # Training
    p.add_argument("--epochs",      type=int,   default=3)
    p.add_argument("--batch-size",  type=int,   default=4)
    p.add_argument("--grad-accum",  type=int,   default=8)
    p.add_argument("--lr",          type=float, default=2e-4)
    p.add_argument("--warmup",      type=float, default=0.05)
    p.add_argument("--eval-steps",  type=int,   default=100)
    p.add_argument("--log-steps",   type=int,   default=10)
    p.add_argument("--save-steps",  type=int,   default=500)
    p.add_argument("--num-workers", type=int,   default=4)
    p.add_argument("--output-dir",  default="./output")
    p.add_argument("--seed",        type=int,   default=42)

    # Post-training
    p.add_argument("--merge", action="store_true",
                   help="Merge adapter into base weights after training")

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # ── 1. Load model and tokenizer ───────────────────────────────────────
    print(f"\nLoading {args.model} …")
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        raise SystemExit("pip install transformers")

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch_dtype,
        attn_implementation=args.attn_impl,
        trust_remote_code=True,
    )
    total = sum(p.numel() for p in model.parameters())
    print(f"  Base model params: {total:,}  ({total/1e6:.1f} M)")

    # ── 2. Inject adapter ─────────────────────────────────────────────────
    target_modules = list(QWEN25_ALL_MODULES if args.target == "all" else QWEN25_ATTN_MODULES)
    rolora_config  = None   # only set for RoLoRA (used by Trainer for geometry losses)

    if args.adapter == "rolora":
        rolora_config = RoLoRAConfig(
            r=args.r,
            alpha=args.alpha,
            dropout=args.dropout,
            target_modules=target_modules,
            init_lora_A=args.init,
            init_lora_B="zeros",
            use_orthogonal_reg=(args.ortho_reg > 0),
            orthogonal_reg_weight=args.ortho_reg,
            use_token_sep_reg=(args.token_sep_reg > 0),
            token_sep_reg_weight=args.token_sep_reg,
        )
        print(f"\nInjecting RoLoRA (r={args.r}, alpha={args.alpha}, init={args.init}) …")
        inject_rolora(model, rolora_config)

    elif args.adapter == "lora":
        lora_config = LoRAConfig(
            r=args.r,
            alpha=args.alpha,
            dropout=args.dropout,
            target_modules=target_modules,
        )
        print(f"\nInjecting LoRA (r={args.r}, alpha={args.alpha}) …")
        inject_lora(model, lora_config)

    elif args.adapter == "nl_lora":
        nl_lora_config = NLLoRAConfig(
            r=args.r,
            alpha=args.alpha,
            dropout=args.dropout,
            target_modules=target_modules,
        )
        print(f"\nInjecting NLLoRA (r={args.r}, alpha={args.alpha}) …")
        inject_nl_lora(model, nl_lora_config)

    elif args.adapter == "cross_lora":
        cross_lora_config = CrossLoRAConfig(
            r=args.r,
            init_s=args.cross_lora_init_s,
            dropout=args.dropout,
            target_modules=target_modules,
        )
        print(f"\nInjecting CrossLoRA (r={args.r}, init_s={args.cross_lora_init_s}) …")
        inject_cross_lora(model, cross_lora_config)

    else:  # gram_lora
        gram_lora_config = GramLoRAConfig(
            r=args.r,
            init_s=args.cross_lora_init_s,
            dropout=args.dropout,
            target_modules=target_modules,
        )
        print(f"\nInjecting GramLoRA (r={args.r}, init_s={args.cross_lora_init_s}) …")
        inject_gram_lora(model, gram_lora_config)

    print_trainable_params(model)
    print("\n" + adapter_summary(model))

    # ── 3. Build dataloaders ──────────────────────────────────────────────
    print("\nBuilding dataloaders …")
    train_loader, val_loader = make_hf_dataloaders(
        tokenizer=tokenizer,
        dataset_path=args.dataset,
        val_dataset_path=args.val_dataset,
        val_fraction=args.val_fraction,
        max_length=args.max_length,
        prompt_key=args.prompt_key,
        completion_key=args.completion_key,
        use_chat_template=not args.no_chat_template,
        mask_prompt_loss=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        seed=args.seed,
    )

    # ── 4. Configure training ─────────────────────────────────────────────
    training_config = HFTrainingConfig(
        learning_rate=args.lr,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_grad_norm=1.0,
        warmup_ratio=args.warmup,
        eval_steps=args.eval_steps,
        log_steps=args.log_steps,
        save_steps=args.save_steps,
        output_dir=args.output_dir,
        use_amp=True,
        dtype=args.dtype,
        gradient_checkpointing=not args.no_grad_ckpt,
        torch_compile=args.compile,
        max_length=args.max_length,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        seed=args.seed,
    )

    eff_batch = args.batch_size * args.grad_accum
    print(f"\nEffective batch size: {args.batch_size} × {args.grad_accum} = {eff_batch}")

    # ── 5. Train ──────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        rolora_config=rolora_config,
        device=device,
        dtype=torch_dtype,
        gradient_checkpointing=not args.no_grad_ckpt,
        torch_compile=args.compile,
    )

    print("\nStarting training …\n")
    history = trainer.train(verbose=True)

    # ── 6. Save ───────────────────────────────────────────────────────────
    trainer.save_adapter(os.path.join(args.output_dir, "final"))
    trainer.save_history(args.output_dir)

    # ── 7. Post-training diagnostics ──────────────────────────────────────
    print("\n" + "=" * 50 + "\nPost-training diagnostics\n" + "=" * 50)

    if history.eval_loss:
        import math
        final_loss = history.eval_loss[-1]
        final_ppl  = math.exp(min(final_loss, 20.0))
        print(f"Final val loss : {final_loss:.4f}")
        print(f"Final ppl      : {final_ppl:.2f}")

    if args.adapter in ("rolora",) and history.tanh_saturation:
        sat = history.tanh_saturation[-1]
        print(f"Tanh saturation: {sat:.2%}", end="")
        if sat > 0.3:
            print("  ⚠  High — consider reducing lr on lora_B or alpha/r", end="")
        print()

    # ── 8. Merge (optional) ───────────────────────────────────────────────
    if args.merge:
        if args.adapter in ("cross_lora", "nl_lora", "gram_lora", "rolora"):
            print(f"\n⚠  --merge is not supported for {args.adapter} (input-dependent forward).  Skipping.")
        else:
            print("\nMerging adapter weights into base model …")
            merge_adapter_weights(model)
            merged_path = os.path.join(args.output_dir, "merged")
            model.save_pretrained(merged_path)
            tokenizer.save_pretrained(merged_path)
            print(f"  Merged model saved to {merged_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
