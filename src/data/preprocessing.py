# src/data/preprocessing.py
import numpy as np
import cv2
from typing import Dict, Tuple

def nan_to_zero(arr: np.ndarray) -> np.ndarray:
    if np.issubdtype(arr.dtype, np.floating):
        arr = arr.copy()
        arr[np.isnan(arr)] = 0
    return arr

def resize_nearest(arr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    return cv2.resize(arr, size, interpolation=cv2.INTER_NEAREST)

def remap_mask_values(mask: np.ndarray, raw_to_class: Dict[int, int]) -> np.ndarray:
    out = np.zeros_like(mask, dtype=np.int64)
    for raw_val, class_id in raw_to_class.items():
        out[mask == raw_val] = class_id
    return out

