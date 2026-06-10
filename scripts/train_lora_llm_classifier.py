#!/usr/bin/env python
"""Optional LoRA sequence-classification template for small decoder LLMs.

This script is intended as a diversity model for ensembling. It is heavier than
DeBERTa and may require a local Kaggle Dataset containing the pretrained model
when internet is disabled.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from tqdm.auto import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.dataset import DataCollatorWithFeatures, PairwisePreferenceDataset
from src.metrics import fit_temperature, multiclass_log_loss, softmax_np
from src.modeling import LoraLLMSequenceClassifier
from src.train_utils import (
    add_swap_augmentation,
    get_labels,
    predict_logits,
    save_json,
    seed_everything,
    stratified_split,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=1536)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--valid_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--valid_size", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--use_swap_aug", action="store_true")
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", type=str, default="q_proj,v_proj")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    seed_everything(args.seed)

    df = pd.read_csv(args.train_csv)
    labels = get_labels(df)
    train_df, valid_df = stratified_split(df, labels, args.valid_size, args.seed)
    if args.use_swap_aug:
        train_df = add_swap_augmentation(train_df)
    train_labels = get_labels(train_df)
    valid_labels = get_labels(valid_df)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = PairwisePreferenceDataset(train_df, tokenizer, args.max_length, features=None, labels=train_labels)
    valid_dataset = PairwisePreferenceDataset(valid_df, tokenizer, args.max_length, features=None, labels=valid_labels)
    collator = DataCollatorWithFeatures(tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=collator)
    valid_loader = DataLoader(valid_dataset, batch_size=args.valid_batch_size, shuffle=False, num_workers=2, collate_fn=collator)

    target_modules = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
    model = LoraLLMSequenceClassifier(
        model_name_or_path=args.model_name_or_path,
        load_in_4bit=args.load_in_4bit,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=target_modules,
    )
    # Ensure pad id is set for decoder classifiers.
    model.model.config.pad_token_id = tokenizer.pad_token_id

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.load_in_4bit:
        model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader) // args.grad_accum_steps)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)

    best_loss = float("inf")
    history = []
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        pbar = tqdm(train_loader, desc=f"llm train epoch {epoch + 1}/{args.epochs}")
        for step, batch in enumerate(pbar):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.cuda.amp.autocast(enabled=args.use_amp):
                out = model(**batch)
                loss = out["loss"] / args.grad_accum_steps
            scaler.scale(loss).backward()
            running += float(loss.item()) * args.grad_accum_steps
            if (step + 1) % args.grad_accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            pbar.set_postfix(loss=running / max(1, step + 1))

        valid_logits, valid_labels_np = predict_logits(model, valid_loader, device=device, use_amp=args.use_amp)
        temp = fit_temperature(valid_logits, valid_labels_np)
        raw_loss = multiclass_log_loss(valid_labels_np, softmax_np(valid_logits))
        cal_loss = multiclass_log_loss(valid_labels_np, softmax_np(valid_logits, temp))
        record = {"epoch": epoch + 1, "valid_log_loss": raw_loss, "calibrated_log_loss": cal_loss, "temperature": temp}
        history.append(record)
        print(record)
        if cal_loss < best_loss:
            best_loss = cal_loss
            torch.save(model.state_dict(), os.path.join(args.output_dir, "model.pt"))
            save_json(os.path.join(args.output_dir, "temperature.json"), {"temperature": temp})
            np.save(os.path.join(args.output_dir, "valid_logits.npy"), valid_logits)
            np.save(os.path.join(args.output_dir, "valid_labels.npy"), valid_labels_np)

    config = vars(args)
    config["model_type"] = "llm_lora_sequence_classifier"
    config["lora_target_modules"] = target_modules
    save_json(os.path.join(args.output_dir, "config.json"), config)
    save_json(os.path.join(args.output_dir, "history.json"), {"history": history, "best_loss": best_loss})
    tokenizer.save_pretrained(args.output_dir)
    print(f"best calibrated valid log loss: {best_loss:.6f}")


if __name__ == "__main__":
    main()
