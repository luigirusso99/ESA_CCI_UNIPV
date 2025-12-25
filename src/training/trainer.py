# src/training/trainer.py

import torch
from tqdm import tqdm
from typing import Dict
import os

from src.training.metrics import (
    accuracy_fn,
    kappa_fn,
    f1_macro_fn,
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
    total_kappa = 0.0
    total_f1 = 0.0

    for X, y in tqdm(trainloader, desc="Train", leave=False):
        X = X.to(device)
        y = y.to(device)

        logits = model(X)
        loss = loss_fn(logits, y.squeeze(1).long())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc += accuracy_fn(logits, y.squeeze(1), ignore_index)
        total_kappa += kappa_fn(logits, y.squeeze(1), ignore_index)
        total_f1 += f1_macro_fn(logits, y.squeeze(1), ignore_index)

    n_batches = len(trainloader)

    return {
        "loss": total_loss / n_batches,
        "accuracy": total_acc / n_batches,
        "kappa": total_kappa / n_batches,
        "f1": total_f1 / n_batches,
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
    total_kappa = 0.0
    total_f1 = 0.0

    for X, y in tqdm(valloader, desc="Val", leave=False):
        X = X.to(device)
        y = y.to(device)

        logits = model(X)
        loss = loss_fn(logits, y.squeeze(1).long())

        total_loss += loss.item()
        total_acc += accuracy_fn(logits, y.squeeze(1), ignore_index)
        total_kappa += kappa_fn(logits, y.squeeze(1), ignore_index)
        total_f1 += f1_macro_fn(logits, y.squeeze(1), ignore_index)

    n_batches = len(valloader)

    return {
        "loss": total_loss / n_batches,
        "accuracy": total_acc / n_batches,
        "kappa": total_kappa / n_batches,
        "f1": total_f1 / n_batches,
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
) -> Dict[str, list]:
    """
    Full training loop driven by training.yaml.
    """
    epochs = cfg_train["training"]["epochs"]
    ignore_index = cfg_train["loss"]["ignore_index"]
    use_scheduler = cfg_train["scheduler"]["enabled"]

    # ---- CHECKPOINT CONFIG ----
    ckpt_cfg = cfg_train.get("checkpoint", {})
    save_ckpt = ckpt_cfg.get("enabled", False)
    ckpt_dir = ckpt_cfg.get("dir", "checkpoints")
    monitor_metric = ckpt_cfg.get("monitor", "val_f1")

    os.makedirs(ckpt_dir, exist_ok=True)

    best_metric = -float("inf")

    results = {
        "train_loss": [],
        "train_accuracy": [],
        "train_kappa": [],
        "train_f1": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_kappa": [],
        "val_f1": [],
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

        # ---- CHECKPOINTING (BEST VAL F1) ----
        current_metric = val_metrics["f1"]

        if save_ckpt and current_metric > best_metric:
            best_metric = current_metric

            ckpt_path = os.path.join(
                ckpt_dir,
                f"best_model.pt"
            )

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_f1": best_metric,
                    "cfg_train": cfg_train,
                },
                ckpt_path,
            )

            print(
                f"Checkpoint saved (best val F1 = {best_metric:.4f}) saved at: {ckpt_path}"
            )

        if use_scheduler:
            scheduler.step()
            print(f"LR updated to {scheduler.get_last_lr()}")

        # ---- LOGGING ----
        print(
            f"Train | "
            f"Loss: {train_metrics['loss']:.4f} | "
            f"Acc: {train_metrics['accuracy']:.2f}% | "
            f"Kappa: {train_metrics['kappa']:.3f} | "
            f"F1: {train_metrics['f1']:.3f}"
        )

        print(
            f"Val   | "
            f"Loss: {val_metrics['loss']:.4f} | "
            f"Acc: {val_metrics['accuracy']:.2f}% | "
            f"Kappa: {val_metrics['kappa']:.3f} | "
            f"F1: {val_metrics['f1']:.3f}"
        )

        # ---- STORE ----
        for k in train_metrics:
            results[f"train_{k}"].append(train_metrics[k])
            results[f"val_{k}"].append(val_metrics[k])

    return results