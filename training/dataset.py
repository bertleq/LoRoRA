"""
Datasets for RoLoRA / LoRA fine-tuning.

Two families:
  Synthetic  — Markov-chain LM, regression, classification.
               CPU-only, no downloads.  Used by unit tests.
  Real       — PromptCompletionDataset reads JSON / JSONL files with
               'prompt' and 'completion' columns and handles HuggingFace
               tokenisation, chat-template formatting, and prompt masking.

Real-dataset quick start
────────────────────────
    from transformers import AutoTokenizer
    from training.dataset import make_hf_dataloaders

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    train_loader, val_loader = make_hf_dataloaders(
        tokenizer=tok,
        dataset_path="data/train.json",
        batch_size=4,
        use_chat_template=True,
    )
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split


# ═══════════════════════════════════════════════════════════════════════════
# ── Synthetic datasets (kept for unit tests) ─────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

class SyntheticLMDataset(Dataset):
    """
    Markov-chain token sequences for causal next-token prediction.

    Each item: {'input_ids', 'labels', 'attention_mask'} — all (seq_len,).
    Labels are input_ids shifted by 1 (standard LM objective).
    """

    def __init__(
        self,
        num_samples: int = 1000,
        seq_len: int = 32,
        vocab_size: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        rng = torch.Generator().manual_seed(seed)
        T = torch.rand(vocab_size, vocab_size, generator=rng)
        T = T / T.sum(dim=1, keepdim=True)
        self._transition = T
        self.data = self._generate(num_samples, rng)

    def _generate(self, n: int, rng: torch.Generator) -> torch.Tensor:
        V, T = self.vocab_size, self._transition
        sequences = torch.zeros(n, self.seq_len + 1, dtype=torch.long)
        sequences[:, 0] = torch.randint(0, V, (n,), generator=rng)
        for t in range(1, self.seq_len + 1):
            probs = T[sequences[:, t - 1]]
            sequences[:, t] = torch.multinomial(probs, 1, generator=rng).squeeze(1)
        return sequences

    def __len__(self) -> int:
        return self.data.size(0)

    def __getitem__(self, idx: int) -> dict:
        seq = self.data[idx]
        return {
            "input_ids":      seq[:-1],
            "labels":         seq[1:],
            "attention_mask": torch.ones(self.seq_len, dtype=torch.bool),
        }


class SyntheticRegressionDataset(Dataset):
    """Low-rank linear regression with noise: y = X @ W_true + ε."""

    def __init__(
        self,
        num_samples: int = 1000,
        input_dim: int = 64,
        output_dim: int = 16,
        true_rank: int = 4,
        noise_std: float = 0.1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        U = torch.randn(input_dim, true_rank, generator=rng)
        V = torch.randn(true_rank, output_dim, generator=rng)
        W_true = (U @ V) / true_rank ** 0.5
        X = torch.randn(num_samples, input_dim, generator=rng)
        Y = X @ W_true + torch.randn(num_samples, output_dim, generator=rng) * noise_std
        self.X, self.Y, self.W_true = X, Y, W_true

    def __len__(self) -> int:
        return self.X.size(0)

    def __getitem__(self, idx: int) -> dict:
        return {"x": self.X[idx], "y": self.Y[idx]}


class SyntheticClassificationDataset(Dataset):
    """Gaussian-mixture classification."""

    def __init__(
        self,
        num_samples: int = 1000,
        num_classes: int = 10,
        input_dim: int = 64,
        class_std: float = 1.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        means = torch.randn(num_classes, input_dim, generator=rng) * 3.0
        labels = torch.randint(0, num_classes, (num_samples,), generator=rng)
        X = means[labels] + torch.randn(num_samples, input_dim, generator=rng) * class_std
        self.X, self.labels = X, labels

    def __len__(self) -> int:
        return self.X.size(0)

    def __getitem__(self, idx: int) -> dict:
        return {"x": self.X[idx], "label": self.labels[idx]}


def make_lm_dataloaders(
    num_samples: int = 2000,
    seq_len: int = 32,
    vocab_size: int = 256,
    batch_size: int = 16,
    val_fraction: float = 0.1,
    seed: int = 42,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Build train / validation DataLoaders for the synthetic LM dataset."""
    ds = SyntheticLMDataset(num_samples=num_samples, seq_len=seq_len,
                            vocab_size=vocab_size, seed=seed)
    n_val = max(1, int(len(ds) * val_fraction))
    train_ds, val_ds = random_split(
        ds, [len(ds) - n_val, n_val],
        generator=torch.Generator().manual_seed(seed),
    )
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers),
    )


# ═══════════════════════════════════════════════════════════════════════════
# ── Real dataset: JSON / JSONL with prompt + completion ───────────────────
# ═══════════════════════════════════════════════════════════════════════════

class PromptCompletionDataset(Dataset):
    """
    JSON / JSONL instruction-tuning dataset.

    Each record must have at minimum two string fields (configurable via
    ``prompt_key`` / ``completion_key``).  Tokenisation is performed at
    construction time so DataLoader workers do no Python-level work.

    Prompt masking
    ──────────────
    When ``mask_prompt_loss=True`` (default) the labels for all prompt
    tokens are set to -100 so they contribute nothing to the cross-entropy
    loss.  Only the completion tokens are trained on.

    Chat template
    ─────────────
    When ``use_chat_template=True`` the tokenizer's built-in chat template
    is applied (recommended for instruction models like Qwen 2.5 Instruct).
    The user turn becomes the prompt and the assistant turn becomes the
    completion.

    Simple concatenation mode
    ─────────────────────────
    When ``use_chat_template=False`` the raw strings are concatenated:
        full_text = prompt + completion + <eos>
    Prompt length is computed by tokenising ``prompt`` separately.

    Parameters
    ----------
    data_path        : path to .json (array) or .jsonl file.
    tokenizer        : HuggingFace tokenizer instance.
    max_length       : hard cap on sequence length (tokens).
    prompt_key       : field name for the user prompt.
    completion_key   : field name for the model completion.
    use_chat_template: apply tokenizer.apply_chat_template.
    mask_prompt_loss : set prompt-token labels to -100.
    add_eos_token    : append EOS after completion (simple-concat mode only).
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: Any,
        max_length: int = 512,
        prompt_key: str = "prompt",
        completion_key: str = "completion",
        use_chat_template: bool = True,
        mask_prompt_loss: bool = True,
        add_eos_token: bool = True,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.prompt_key = prompt_key
        self.completion_key = completion_key
        self.use_chat_template = use_chat_template
        self.mask_prompt_loss = mask_prompt_loss
        self.add_eos_token = add_eos_token

        # Ensure pad token is set (Qwen uses EOS as pad)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        raw = self._load(data_path)
        # Pre-tokenise everything at construction time
        self.samples: List[Dict[str, torch.Tensor]] = [
            self._tokenize(r[prompt_key], r[completion_key]) for r in raw
        ]
        # Filter out samples that were fully truncated (completion gone)
        n_before = len(self.samples)
        self.samples = [s for s in self.samples if s["labels"].ne(-100).any()]
        n_dropped = n_before - len(self.samples)
        if n_dropped > 0:
            import warnings
            warnings.warn(
                f"PromptCompletionDataset: dropped {n_dropped}/{n_before} samples "
                f"where the completion was fully truncated (max_length={max_length}).",
                UserWarning, stacklevel=2,
            )

    # ── I/O ────────────────────────────────────────────────────────────────

    @staticmethod
    def _load(path: str) -> List[dict]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            if path.endswith(".jsonl"):
                return [json.loads(line) for line in f if line.strip()]
            return json.load(f)

    # ── Tokenisation ───────────────────────────────────────────────────────

    def _tokenize(self, prompt: str, completion: str) -> Dict[str, torch.Tensor]:
        tok = self.tokenizer

        if self.use_chat_template:
            # Full conversation (prompt + completion)
            full_text = tok.apply_chat_template(
                [{"role": "user", "content": prompt},
                 {"role": "assistant", "content": completion}],
                tokenize=False,
                add_generation_prompt=False,
            )
            # Prompt-only text ends with the assistant-turn start token(s)
            # so we get the exact boundary where the completion begins.
            prompt_text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            eos = (tok.eos_token or "") if self.add_eos_token else ""
            full_text = prompt + completion + eos
            prompt_text = prompt

        # Tokenise full sequence
        full_enc = tok(
            full_text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors="pt",
            add_special_tokens=not self.use_chat_template,
        )
        input_ids      = full_enc["input_ids"].squeeze(0)       # (L,)
        attention_mask = full_enc["attention_mask"].squeeze(0)   # (L,)

        # Build labels — initially a copy of input_ids
        labels = input_ids.clone()

        if self.mask_prompt_loss:
            # Tokenise prompt separately to find the boundary
            prompt_enc = tok(
                prompt_text,
                max_length=self.max_length,
                truncation=True,
                padding=False,
                return_tensors="pt",
                add_special_tokens=not self.use_chat_template,
            )
            prompt_len = min(prompt_enc["input_ids"].shape[1], input_ids.shape[0])
            labels[:prompt_len] = -100   # ignore prompt tokens in loss

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
        }

    # ── Dataset interface ──────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


# ═══════════════════════════════════════════════════════════════════════════
# ── Collator ─────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

class PaddingCollator:
    """
    Dynamic right-padding collator for variable-length sequences.

    Pads each field within the batch to the maximum sequence length in
    that batch.  Uses 0 for attention_mask, -100 for labels, and the
    tokenizer's pad_token_id for input_ids.
    """

    def __init__(self, pad_token_id: int = 0) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(item["input_ids"].size(0) for item in batch)

        input_ids_list, attention_mask_list, labels_list = [], [], []
        for item in batch:
            pad = max_len - item["input_ids"].size(0)
            input_ids_list.append(
                F.pad(item["input_ids"], (0, pad), value=self.pad_token_id)
            )
            attention_mask_list.append(
                F.pad(item["attention_mask"].long(), (0, pad), value=0)
            )
            labels_list.append(
                F.pad(item["labels"], (0, pad), value=-100)
            )

        return {
            "input_ids":      torch.stack(input_ids_list),
            "attention_mask": torch.stack(attention_mask_list),
            "labels":         torch.stack(labels_list),
        }


# ═══════════════════════════════════════════════════════════════════════════
# ── DataLoader factories ─────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

def make_hf_dataloaders(
    tokenizer: Any,
    dataset_path: str,
    val_dataset_path: Optional[str] = None,
    val_fraction: float = 0.1,
    max_length: int = 512,
    prompt_key: str = "prompt",
    completion_key: str = "completion",
    use_chat_template: bool = True,
    mask_prompt_loss: bool = True,
    batch_size: int = 4,
    num_workers: int = 4,
    seed: int = 42,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Build train / validation DataLoaders for a real JSON/JSONL dataset.

    Parameters
    ----------
    tokenizer        : HuggingFace tokenizer (must already be loaded).
    dataset_path     : path to the training JSON / JSONL file.
    val_dataset_path : optional separate validation file.
                       If None, ``val_fraction`` of training data is held out.
    val_fraction     : fraction of training data to use as validation
                       (only used when val_dataset_path is None).
    max_length       : maximum token sequence length.
    prompt_key       : JSON field name for the prompt.
    completion_key   : JSON field name for the completion.
    use_chat_template: apply tokenizer.apply_chat_template.
    mask_prompt_loss : mask prompt tokens in the loss (-100 labels).
    batch_size       : samples per batch.
    num_workers      : DataLoader worker processes (set 0 for debugging).
    seed             : random seed for train/val split.
    pin_memory       : pin tensors to page-locked memory (speeds GPU transfers).

    Returns
    -------
    (train_loader, val_loader)
    """
    dataset_kwargs = dict(
        tokenizer=tokenizer,
        max_length=max_length,
        prompt_key=prompt_key,
        completion_key=completion_key,
        use_chat_template=use_chat_template,
        mask_prompt_loss=mask_prompt_loss,
    )
    collator = PaddingCollator(pad_token_id=tokenizer.pad_token_id or 0)

    train_ds = PromptCompletionDataset(data_path=dataset_path, **dataset_kwargs)

    if val_dataset_path is not None:
        val_ds = PromptCompletionDataset(data_path=val_dataset_path, **dataset_kwargs)
    else:
        n_val = max(1, int(len(train_ds) * val_fraction))
        n_train = len(train_ds) - n_val
        train_ds, val_ds = random_split(
            train_ds, [n_train, n_val],
            generator=torch.Generator().manual_seed(seed),
        )

    loader_kwargs = dict(
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **loader_kwargs)

    print(
        f"Dataset loaded — train: {len(train_ds):,} samples "
        f"({len(train_loader)} batches)  |  "
        f"val: {len(val_ds):,} samples ({len(val_loader)} batches)"
    )
    return train_loader, val_loader
