#!/usr/bin/env python
import argparse
import json
import os
import sys
from typing import List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.dataset import DataCollatorWithFeatures, PairwisePreferenceDataset
from src.features import build_feature_frame
from src.metrics import softmax_np
from src.modeling import LoraLLMSequenceClassifier, TransformerFeatureFusionClassifier
from src.train_utils import load_json, predict_probs


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_csv", type=str, required=True)
    parser.add_argument("--sample_submission", type=str, required=True)
    parser.add_argument("--model_dirs", type=str, nargs="+", required=True)
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--use_amp", action="store_true")
    return parser.parse_args()


def load_temperature(model_dir: str) -> float:
    path = os.path.join(model_dir, "temperature.json")
    if not os.path.exists(path):
        return 1.0
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return float(data.get("temperature", 1.0))


def predict_one_model(model_dir: str, test_df: pd.DataFrame, batch_size: int, use_amp: bool) -> np.ndarray:
    config = load_json(os.path.join(model_dir, "config.json"))
    model_type = config.get("model_type", "deberta_feature_fusion")
    model_name_or_path = config.get("model_name_or_path", model_dir)
    max_length = int(config.get("max_length", 1536))

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if model_type == "llm_lora_sequence_classifier":
        # For adapter-based LLM models, loading the exact adapter stack can vary
        # by backbone. This template assumes the full state dict was saved.
        dataset = PairwisePreferenceDataset(test_df, tokenizer, max_length, features=None, labels=None)
        collator = DataCollatorWithFeatures(tokenizer)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collator)
        model = LoraLLMSequenceClassifier(
            model_name_or_path=model_name_or_path,
            load_in_4bit=bool(config.get("load_in_4bit", False)),
            lora_r=int(config.get("lora_r", 16)),
            lora_alpha=int(config.get("lora_alpha", 32)),
            lora_dropout=float(config.get("lora_dropout", 0.05)),
            lora_target_modules=config.get("lora_target_modules", ["q_proj", "v_proj"]),
        )
    else:
        feature_df = build_feature_frame(test_df)
        features_raw = feature_df.values.astype("float32")
        mean = np.load(os.path.join(model_dir, "feature_mean.npy"))
        std = np.load(os.path.join(model_dir, "feature_std.npy"))
        features = (features_raw - mean) / std
        dataset = PairwisePreferenceDataset(test_df, tokenizer, max_length, features=features, labels=None)
        collator = DataCollatorWithFeatures(tokenizer)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collator, pin_memory=True)
        model = TransformerFeatureFusionClassifier(
            model_name_or_path=model_name_or_path,
            num_features=int(config["num_features"]),
            dropout=float(config.get("dropout", 0.1)),
            use_lora=bool(config.get("use_lora", False)),
            lora_r=int(config.get("lora_r", 16)),
            lora_alpha=int(config.get("lora_alpha", 32)),
            lora_dropout=float(config.get("lora_dropout", 0.05)),
            lora_target_modules=config.get("lora_target_modules", ["query_proj", "value_proj"]),
        )

    state = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu")
    model.load_state_dict(state, strict=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    temperature = load_temperature(model_dir)
    return predict_probs(model, loader, device=device, temperature=temperature, use_amp=use_amp)


def main():
    args = parse_args()
    test_df = pd.read_csv(args.test_csv)
    sample = pd.read_csv(args.sample_submission)

    probs_all: List[np.ndarray] = []
    for model_dir in args.model_dirs:
        print(f"predicting with: {model_dir}")
        probs_all.append(predict_one_model(model_dir, test_df, args.batch_size, args.use_amp))

    probs = np.mean(probs_all, axis=0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    sub = sample.copy()
    sub["winner_model_a"] = probs[:, 0]
    sub["winner_model_b"] = probs[:, 1]
    sub["winner_tie"] = probs[:, 2]
    sub.to_csv(args.output_csv, index=False)
    print(f"saved: {args.output_csv}")


if __name__ == "__main__":
    main()
