# src/training/metrics.py

import torch
from sklearn.metrics import cohen_kappa_score, f1_score
import numpy as np
from sklearn.metrics import confusion_matrix

def accuracy_fn(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 0,
) -> float:
    """
    Pixel-wise accuracy.

    Parameters
    ----------
    logits : torch.Tensor
        Shape (B, C, H, W)
    targets : torch.Tensor
        Shape (B, H, W)

    Returns
    -------
    float
        Accuracy in percentage.
    """
    with torch.no_grad():
        preds = torch.argmax(logits, dim=1)
        valid_mask = targets != ignore_index
        correct = (preds[valid_mask] == targets[valid_mask]).sum().item()
        total = valid_mask.sum().item()
        acc = (correct / total) * 100.0 if total > 0 else 0.0
    return acc


def kappa_fn(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 0,
) -> float:
    """
    Cohen's Kappa computed on valid pixels only (ignore no-data).

    logits: (B, C, H, W)
    targets: (B, H, W)
    """
    with torch.no_grad():
        preds = torch.argmax(logits, dim=1)

        valid_mask = targets != ignore_index
        if valid_mask.sum() == 0:
            return 0.0

        y_true = targets[valid_mask].cpu().numpy().ravel()
        y_pred = preds[valid_mask].cpu().numpy().ravel()

        kappa = cohen_kappa_score(y_true, y_pred)

        if kappa is None or not torch.isfinite(torch.tensor(kappa)):
            return None

        return float(kappa)


def f1_macro_fn(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 0,
) -> float:
    """
    Macro F1-score computed on valid pixels only (ignore no-data).

    logits: (B, C, H, W)
    targets: (B, H, W)
    """
    with torch.no_grad():
        preds = torch.argmax(logits, dim=1)

        valid_mask = targets != ignore_index
        if valid_mask.sum() == 0:
            return 0.0

        y_true = targets[valid_mask].cpu().numpy().ravel()
        y_pred = preds[valid_mask].cpu().numpy().ravel()

        return float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        )

def confusion_matrix_fn(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 0,
    normalize: bool = False,
    labels: list = None,
):
    """
    Confusion matrix computed on valid pixels only (ignore no-data).

    Parameters
    ----------
    logits : torch.Tensor
        Shape (B, C, H, W)
    targets : torch.Tensor
        Shape (B, H, W)
    normalize : bool
        If True, rows are normalized to sum to 1
    labels : list or None
        Explicit class labels (e.g. [1,2,...,10])

    Returns
    -------
    np.ndarray
        Confusion matrix (K x K)
    """
    with torch.no_grad():
        preds = torch.argmax(logits, dim=1)  # (B,H,W) or already flat

        # --- make shapes robust ---
        preds = preds.reshape(-1)
        targets = targets.reshape(-1)

        valid_mask = targets != ignore_index
        if valid_mask.sum() == 0:
            return None

        y_true = targets[valid_mask].cpu().numpy()
        y_pred = preds[valid_mask].cpu().numpy()

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=labels,
        )

        if normalize:
            row_sums = cm.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            cm = cm / row_sums

        return cm

def miou_fn(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 0,
    labels: list = None,
) -> float:
    """
    Mean Intersection over Union (mIoU) computed on valid pixels only.

    Returns
    -------
    float
        mIoU over classes present in labels
    """
    with torch.no_grad():
        preds = torch.argmax(logits, dim=1)

        valid_mask = targets != ignore_index
        if valid_mask.sum() == 0:
            return 0.0

        y_true = targets[valid_mask].cpu().numpy().ravel()
        y_pred = preds[valid_mask].cpu().numpy().ravel()

        if labels is None:
            labels = np.unique(y_true)

        ious = []
        for c in labels:
            tp = np.sum((y_true == c) & (y_pred == c))
            fp = np.sum((y_true != c) & (y_pred == c))
            fn = np.sum((y_true == c) & (y_pred != c))

            denom = tp + fp + fn
            if denom == 0:
                continue

            ious.append(tp / denom)

        if len(ious) == 0:
            return 0.0

        return float(np.mean(ious))