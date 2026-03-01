from .dataset import (
    # Synthetic (used by tests)
    SyntheticClassificationDataset,
    SyntheticLMDataset,
    SyntheticRegressionDataset,
    make_lm_dataloaders,
    # Real JSON/JSONL datasets
    PaddingCollator,
    PromptCompletionDataset,
    make_hf_dataloaders,
)
from .trainer import Trainer, TrainingHistory

__all__ = [
    # Trainer
    "Trainer",
    "TrainingHistory",
    # Synthetic
    "SyntheticLMDataset",
    "SyntheticRegressionDataset",
    "SyntheticClassificationDataset",
    "make_lm_dataloaders",
    # Real
    "PromptCompletionDataset",
    "PaddingCollator",
    "make_hf_dataloaders",
]
