# src/data/indexing.py
import os
from typing import List, Tuple

def list_files(root: str) -> List[str]:
    files = [
        os.path.join(root, f)
        for f in os.listdir(root)
        if not f.startswith(".")
        and f.lower().endswith((".tif", ".tiff"))
    ]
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

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root_s1", type=str, required=True)
    parser.add_argument("--root_gt", type=str, required=True)
    parser.add_argument("--t_len", type=int, required=True)
    parser.add_argument("--n", type=int, default=5, help="numero di tile da stampare")
    args = parser.parse_args()

    pairs = build_pairs(args.root_s1, args.root_gt, args.t_len)

    print(f"\nTotale tile: {len(pairs)}\n")

    for i, (gt, s1_list) in enumerate(pairs[: args.n]):
        print(f"[{i}] GT:", os.path.basename(gt))
        for t, s1 in enumerate(s1_list):
            print(f"    t={t}: {os.path.basename(s1)}")
        print("-" * 40)