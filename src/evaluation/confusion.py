# src/evaluation/confusion.py

import torch
import numpy as np
from src.training.metrics import (
    accuracy_fn,
    f1_macro_fn,
    miou_fn,
    confusion_matrix_fn,
)


def evaluate_segmentation(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    class_labels: list,
):
    """
    Centralized evaluation for semantic segmentation.

    Parameters
    ----------
    logits : torch.Tensor
        Model outputs of shape (N, C, H, W)
    targets : torch.Tensor
        Ground truth labels of shape (N, H, W)
    ignore_index : int
        Label value to ignore (e.g., 0 for No Data)
    class_labels : list
        List of valid class ids (excluding ignore_index)

    Returns
    -------
    dict
        Dictionary with accuracy, macro-F1, mIoU and normalized confusion matrix
    """

    # --- Scalar metrics ---
    acc = accuracy_fn(logits, targets, ignore_index)
    f1 = f1_macro_fn(logits, targets, ignore_index)
    miou = miou_fn(
        logits,
        targets,
        ignore_index=ignore_index,
        labels=class_labels,
    )

    # --- Confusion matrix (normalized) ---
    cm_norm = confusion_matrix_fn(
        logits,
        targets,
        ignore_index=ignore_index,
        normalize=True,
        labels=class_labels,
    )

    return {
        "accuracy": acc,
        "f1_macro": f1,
        "miou": miou,
        "confusion_matrix": cm_norm,
    }