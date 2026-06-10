from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .text_utils import build_pair_text


class PairwisePreferenceDataset(Dataset):
    def __init__(
        self,
        df,
        tokenizer,
        max_length: int,
        features: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
    ):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        text = build_pair_text(row["prompt"], row["response_a"], row["response_b"])
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        item = {k: torch.tensor(v, dtype=torch.long) for k, v in enc.items()}
        if self.features is not None:
            item["features"] = torch.tensor(self.features[idx], dtype=torch.float32)
        if self.labels is not None:
            item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


class DataCollatorWithFeatures:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        labels = None
        numeric_features = None
        if "labels" in features[0]:
            labels = torch.stack([f.pop("labels") for f in features])
        if "features" in features[0]:
            numeric_features = torch.stack([f.pop("features") for f in features])

        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        if numeric_features is not None:
            batch["features"] = numeric_features
        if labels is not None:
            batch["labels"] = labels
        return batch
