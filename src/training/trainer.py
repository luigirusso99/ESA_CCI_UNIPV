# src/training/trainer.py

import torch
from tqdm import tqdm
from typing import Dict, Optional
import os
import math

from src.training.metrics import (
    accuracy_fn,
    f1_macro_fn,
    miou_fn,
)


def train_one_epoch(
    model: torch.nn.Module,
    trainloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    device: torch.device,
    ignore_index: int,
) -> Dict[str, float]:
    """
    Train model for one epoch.
    """
    model.train()

    total_loss = 0.0
    total_acc = 0.0
    total_f1 = 0.0
    total_miou = 0.0

    for X, y in trainloader:
        X = X.to(device)
        y = y.to(device)

        targets = y.squeeze(1).long()
        valid_mask = targets != ignore_index

        if valid_mask.sum() == 0:
            continue

        logits = model(X)
        loss = loss_fn(logits, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc += accuracy_fn(logits, y.squeeze(1), ignore_index)
        total_f1 += f1_macro_fn(logits, y.squeeze(1), ignore_index)
        total_miou += miou_fn(logits, y.squeeze(1), ignore_index)

    n_batches = len(trainloader)

    return {
        "loss": total_loss / n_batches,
        "accuracy": total_acc / n_batches,
        "f1": total_f1 / n_batches,
        "miou": total_miou / n_batches,
    }


@torch.inference_mode()
def validate_one_epoch(
    model: torch.nn.Module,
    valloader: torch.utils.data.DataLoader,
    loss_fn,
    device: torch.device,
    ignore_index: int,
) -> Dict[str, float]:
    """
    Validate model for one epoch.
    """
    model.eval()

    total_loss = 0.0
    total_acc = 0.0
    total_f1 = 0.0
    total_miou = 0.0

    for X, y in valloader:
        X = X.to(device)
        y = y.to(device)

        targets = y.squeeze(1).long()
        valid_mask = targets != ignore_index

        if valid_mask.sum() == 0:
            continue

        logits = model(X)
        loss = loss_fn(logits, targets)

        total_loss += loss.item()
        total_acc += accuracy_fn(logits, y.squeeze(1), ignore_index)
        total_f1 += f1_macro_fn(logits, y.squeeze(1), ignore_index)
        total_miou += miou_fn(logits, y.squeeze(1), ignore_index)

    n_batches = len(valloader)

    return {
        "loss": total_loss / n_batches,
        "accuracy": total_acc / n_batches,
        "f1": total_f1 / n_batches,
        "miou": total_miou / n_batches,
    }


def train(
    model: torch.nn.Module,
    trainloader: torch.utils.data.DataLoader,
    valloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    scheduler,
    device: torch.device,
    cfg_train: dict,
    checkpoint_dir: Optional[str] = None,
) -> Dict[str, list]:
    """
    Full training loop driven by training.yaml.
    """
    epochs = cfg_train["training"]["epochs"]
    ignore_index = cfg_train["loss"]["ignore_index"]
    use_scheduler = cfg_train["scheduler"]["enabled"]

    # ---- TRAINING CONTROL CONFIG ----
    monitor_name = cfg_train["training"].get("monitor", "f1")
    if monitor_name.startswith("val_"):
        monitor_name = monitor_name.replace("val_", "")
    monitor_tag = f"val_{monitor_name}"

    mode = cfg_train["training"].get("mode", "max")

    es_cfg = cfg_train.get("early_stopping", {})
    es_enabled = es_cfg.get("enabled", False)
    es_patience = es_cfg.get("patience", 0)
    es_min_delta = es_cfg.get("min_delta", 0.0)
    es_warmup = es_cfg.get("warmup_epochs", 0)

    patience_counter = 0

    ckpt_cfg = cfg_train.get("checkpoint", {})
    save_ckpt = ckpt_cfg.get("enabled", False)

    if mode == "max":
        best_metric = -math.inf
        is_improvement = lambda cur, best: cur > best + es_min_delta
    else:
        best_metric = math.inf
        is_improvement = lambda cur, best: cur < best - es_min_delta

    results = {
        "train_loss": [],
        "train_accuracy": [],
        "train_f1": [],
        "train_miou": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_f1": [],
        "val_miou": [],
    }

    for epoch in range(epochs):

        print(f"\nEpoch {epoch + 1}/{epochs}")

        train_metrics = train_one_epoch(
            model=model,
            trainloader=trainloader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            ignore_index=ignore_index,
        )

        val_metrics = validate_one_epoch(
            model=model,
            valloader=valloader,
            loss_fn=loss_fn,
            device=device,
            ignore_index=ignore_index,
        )

        # ---- METRIC SELECTION (DYNAMIC) ----
        if monitor_name not in val_metrics:
            raise KeyError(
                f"Monitored metric '{monitor_name}' not found in val_metrics. "
                f"Available: {list(val_metrics.keys())}"
            )

        current_metric = val_metrics[monitor_name]

        # ---- IMPROVEMENT CHECK (ONCE PER EPOCH) ----
        improved = is_improvement(current_metric, best_metric)

        if improved:
            best_metric = current_metric
            patience_counter = 0

            # ---- CHECKPOINTING (BEST MODEL) ----
            if save_ckpt and checkpoint_dir is not None:
                ckpt_filename = f"best_model_{monitor_tag}.pt"
                ckpt_path = os.path.join(checkpoint_dir, ckpt_filename)
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_metric": best_metric,
                        "monitor": monitor_name,
                        "cfg_train": cfg_train,
                    },
                    ckpt_path,
                )
                print(
                    f"Checkpoint saved ({ckpt_filename}) "
                    f"(best {monitor_tag} = {best_metric:.4f})"
                )
        else:
            patience_counter += 1

        # ---- EARLY STOPPING LOGIC ----
        if es_enabled and (epoch + 1) > es_warmup:
            if patience_counter >= es_patience:
                print(
                    f"Early stopping triggered at epoch {epoch + 1} "
                    f"(best {monitor_name} = {best_metric:.4f})"
                )
                break

        if use_scheduler and scheduler is not None:
            scheduler.step()
            print(f"LR updated to {scheduler.get_last_lr()}")

        # ---- LOGGING ----
        print(
            f"Train | "
            f"Loss: {train_metrics['loss']:.4f} | "
            f"Acc: {train_metrics['accuracy']:.2f}% | "
            f"F1: {train_metrics['f1']:.3f}"
        )

        print(
            f"Val   | "
            f"Loss: {val_metrics['loss']:.4f} | "
            f"Acc: {val_metrics['accuracy']:.2f}% | "
            f"F1: {val_metrics['f1']:.3f}"
        )

        # ---- STORE ----
        for k, v in train_metrics.items():
            results[f"train_{k}"].append(v)

        for k, v in val_metrics.items():
            results[f"val_{k}"].append(v)

    return results