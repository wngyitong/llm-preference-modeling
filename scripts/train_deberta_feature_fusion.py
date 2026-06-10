#!/usr/bin/env python
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

# Allow running from package root or Kaggle working directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.dataset import DataCollatorWithFeatures, PairwisePreferenceDataset
from src.features import build_feature_frame, standardize_features
from src.modeling import TransformerFeatureFusionClassifier
from src.train_utils import (
    add_swap_augmentation,
    get_labels,
    run_train_loop,
    save_json,
    seed_everything,
    stratified_split,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_name_or_path", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--max_length", type=int, default=1536)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--valid_batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--valid_size", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--use_swap_aug", action="store_true")
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", type=str, default="query_proj,value_proj")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    seed_everything(args.seed)

    train_df = pd.read_csv(args.train_csv)
    labels = get_labels(train_df)
    base_train_df, valid_df = stratified_split(train_df, labels, args.valid_size, args.seed)

    if args.use_swap_aug:
        base_train_df = add_swap_augmentation(base_train_df)

    train_labels = get_labels(base_train_df)
    valid_labels = get_labels(valid_df)

    print(f"train rows: {len(base_train_df)} | valid rows: {len(valid_df)}")
    print("train label counts:", np.bincount(train_labels, minlength=3).tolist())
    print("valid label counts:", np.bincount(valid_labels, minlength=3).tolist())

    print("building numeric features...")
    train_feature_df = build_feature_frame(base_train_df)
    valid_feature_df = build_feature_frame(valid_df)
    train_features_raw = train_feature_df.values.astype("float32")
    valid_features_raw = valid_feature_df.values.astype("float32")
    train_features, valid_features, feature_mean, feature_std = standardize_features(
        train_features_raw, valid_features_raw
    )

    np.save(os.path.join(args.output_dir, "feature_mean.npy"), feature_mean.astype("float32"))
    np.save(os.path.join(args.output_dir, "feature_std.npy"), feature_std.astype("float32"))
    with open(os.path.join(args.output_dir, "feature_columns.json"), "w", encoding="utf-8") as f:
        json.dump(train_feature_df.columns.tolist(), f, indent=2)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = PairwisePreferenceDataset(
        base_train_df,
        tokenizer,
        args.max_length,
        features=train_features,
        labels=train_labels,
    )
    valid_dataset = PairwisePreferenceDataset(
        valid_df,
        tokenizer,
        args.max_length,
        features=valid_features,
        labels=valid_labels,
    )
    collator = DataCollatorWithFeatures(tokenizer)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=collator,
        pin_memory=True,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.valid_batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collator,
        pin_memory=True,
    )

    target_modules = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
    model = TransformerFeatureFusionClassifier(
        model_name_or_path=args.model_name_or_path,
        num_features=train_features.shape[1],
        dropout=args.dropout,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=target_modules,
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    args_dict = vars(args)
    args_dict["num_features"] = int(train_features.shape[1])
    args_dict["feature_columns"] = train_feature_df.columns.tolist()
    args_dict["model_type"] = "deberta_feature_fusion"
    save_json(os.path.join(args.output_dir, "config.json"), args_dict)
    tokenizer.save_pretrained(args.output_dir)

    best_loss, _, _ = run_train_loop(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        grad_accum_steps=args.grad_accum_steps,
        use_amp=args.use_amp,
        max_grad_norm=args.max_grad_norm,
        output_dir=args.output_dir,
    )
    print(f"best calibrated valid log loss: {best_loss:.6f}")


if __name__ == "__main__":
    main()
