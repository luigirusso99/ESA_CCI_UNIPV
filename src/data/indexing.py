# src/data/indexing.py
import os
from typing import List, Tuple

def list_files(root: str) -> List[str]:
    files = [
        os.path.join(root, f)
        for f in os.listdir(root)
        if not f.split("_")[0].startswith(".")
    ]
    # Consiglio: sorting per riproducibilità
    files.sort()
    return files

def build_pairs(root_s1: str, root_gt: str, t_len: int) -> List[Tuple[str, List[str]]]:
    s1_files = list_files(root_s1)
    gt_files = list_files(root_gt)

    if len(gt_files) * t_len != len(s1_files):
        raise ValueError(
            f"Mismatch: len(GT)={len(gt_files)}, T_LEN={t_len}, "
            f"len(S1)={len(s1_files)} (expected {len(gt_files)*t_len})."
        )

    pairs = []
    idx = 0
    for gt_path in gt_files:
        s1_series = s1_files[idx: idx + t_len]
        pairs.append((gt_path, s1_series))
        idx += t_len

    return pairs