# src/utils/normalization.py

import numpy as np


def norm_s1_values(arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Normalize SAR values using log-scaling and min-max normalization.

    Parameters
    ----------
    arr : np.ndarray
        Input SAR image (H, W).
    eps : float
        Small value to avoid log(0).

    Returns
    -------
    np.ndarray
        Normalized SAR image in [0, 1].
    """
    arr = arr.astype(np.float32)

    # Evita log(0) o valori negativi
    arr = np.maximum(arr, eps)

    # Log-scaling (fedele al notebook)
    arr = np.log10(arr)

    # Min-max normalization
    min_val = arr.min()
    max_val = arr.max()

    if max_val > min_val:
        arr = (arr - min_val) / (max_val - min_val)
    else:
        arr = np.zeros_like(arr)

    return arr