import json
import os
import random
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

from .features import build_feature_frame, standardize_features
from .metrics import fit_temperature, multiclass_log_loss, softmax_np


def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_labels(df: pd.DataFrame) -> np.ndarray:
    cols = ["winner_model_a", "winner_model_b", "winner_tie"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing label columns: {missing}")
    return df[cols].values.argmax(axis=1).astype("int64")


def add_swap_augmentation(df: pd.DataFrame) -> pd.DataFrame:
    swapped = df.copy()
    swapped["response_a"] = df["response_b"]
    swapped["response_b"] = df["response_a"]
    if {"winner_model_a", "winner_model_b", "winner_tie"}.issubset(df.columns):
        swapped["winner_model_a"] = df["winner_model_b"]
        swapped["winner_model_b"] = df["winner_model_a"]
        swapped["winner_tie"] = df["winner_tie"]
    return pd.concat([df, swapped], ignore_index=True)


def stratified_split(df: pd.DataFrame, labels: np.ndarray, valid_size: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=valid_size, random_state=seed)
    train_idx, valid_idx = next(splitter.split(df, labels))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[valid_idx].reset_index(drop=True)


def save_json(path: str, data: Dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_train_loop(
    model,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    device,
    epochs: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
    grad_accum_steps: int,
    use_amp: bool,
    max_grad_norm: float,
    output_dir: str,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader) // max(1, grad_accum_steps))
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_loss = float("inf")
    best_logits = None
    best_labels = None
    history = []
    global_step = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"train epoch {epoch + 1}/{epochs}")
        for step, batch in enumerate(pbar):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(**batch)
                loss = out["loss"] / grad_accum_steps
            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * grad_accum_steps

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
            pbar.set_postfix(loss=running_loss / max(1, step + 1))

        valid_logits, valid_labels = predict_logits(model, valid_loader, device, use_amp)
        valid_probs = softmax_np(valid_logits)
        valid_loss = multiclass_log_loss(valid_labels, valid_probs)
        temperature = fit_temperature(valid_logits, valid_labels)
        calibrated_loss = multiclass_log_loss(valid_labels, softmax_np(valid_logits, temperature))
        record = {
            "epoch": epoch + 1,
            "valid_log_loss": valid_loss,
            "calibrated_log_loss": calibrated_loss,
            "temperature": temperature,
        }
        history.append(record)
        print(record)

        score_for_saving = calibrated_loss
        if score_for_saving < best_loss:
            best_loss = score_for_saving
            best_logits = valid_logits
            best_labels = valid_labels
            torch.save(model.state_dict(), os.path.join(output_dir, "model.pt"))
            save_json(os.path.join(output_dir, "temperature.json"), {"temperature": temperature})
            np.save(os.path.join(output_dir, "valid_logits.npy"), valid_logits)
            np.save(os.path.join(output_dir, "valid_labels.npy"), valid_labels)

    save_json(os.path.join(output_dir, "history.json"), {"history": history, "best_loss": best_loss})
    return best_loss, best_logits, best_labels


@torch.no_grad()
def predict_logits(model, loader: DataLoader, device, use_amp: bool = True):
    model.eval()
    logits_all = []
    labels_all = []
    for batch in tqdm(loader, desc="predict"):
        labels = batch.pop("labels", None)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = model(**batch)
        logits_all.append(out["logits"].detach().cpu().float().numpy())
        if labels is not None:
            labels_all.append(labels.numpy())
    logits = np.concatenate(logits_all, axis=0)
    labels = np.concatenate(labels_all, axis=0) if labels_all else None
    return logits, labels


@torch.no_grad()
def predict_probs(model, loader: DataLoader, device, temperature: float, use_amp: bool = True):
    logits, _ = predict_logits(model, loader, device, use_amp=use_amp)
    return softmax_np(logits, temperature=temperature)
