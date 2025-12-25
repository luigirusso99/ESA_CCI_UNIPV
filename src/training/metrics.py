# src/training/metrics.py

import torch
from sklearn.metrics import cohen_kappa_score, f1_score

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

        return float(cohen_kappa_score(y_true, y_pred))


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