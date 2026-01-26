# src/data/indexing.py
import os
import json
from typing import List, Tuple


def list_tif_files(root: str) -> List[str]:
    return [
        os.path.join(root, f)
        for f in os.listdir(root)
        if not f.startswith(".")
        and f.lower().endswith((".tif", ".tiff"))
    ]


def list_json_files(root: str) -> List[str]:
    return [
        os.path.join(root, f)
        for f in os.listdir(root)
        if not f.startswith(".")
        and f.lower().endswith(".json")
    ]


def build_pairs(
    root_s1: str,
    root_gt: str,
    root_labels: str,
    t_len: int,
) -> List[Tuple[str, List[str]]]:
    """
    Build (GT, ordered S1 list) pairs using JSON labels as source of truth.

    Expected:
      labels/<TILE>_<row>_<col>.json
      ground_reference/<TILE>_GT_<row>_<col>.tif
    """

    pairs = []

    json_files = sorted(list_json_files(root_labels))

    if len(json_files) == 0:
        raise RuntimeError(f"No JSON files found in {root_labels}")

    skipped_count = 0

    for json_path in json_files:
        try:
            json_name = os.path.basename(json_path)

            # Example: 20KPF_12_02.json
            stem = os.path.splitext(json_name)[0]
            tile_id, row, col = stem.split("_")

            gt_name = f"{tile_id}_GT_{row}_{col}.tif"
            gt_path = os.path.join(root_gt, gt_name)

            if not os.path.isfile(gt_path):
                raise FileNotFoundError(f"Missing GT: {gt_path}")

            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

            if "corresponding_s1" not in meta:
                raise KeyError(f"'corresponding_s1' not found in {json_name}")

            s1_names = meta["corresponding_s1"].split(";")
            if len(s1_names) != t_len:
                raise ValueError(
                    f"{json_name}: expected {t_len} S1 features, got {len(s1_names)}"
                )

            s1_paths = []
            for s1_name in s1_names:
                s1_path = os.path.join(root_s1, s1_name)
                if not os.path.isfile(s1_path):
                    raise FileNotFoundError(
                        f"{json_name}: missing S1 feature {s1_path}"
                    )
                s1_paths.append(s1_path)

            pairs.append((gt_path, s1_paths))

        except (ValueError, FileNotFoundError, KeyError, json.JSONDecodeError):
            skipped_count += 1
            continue

    total = len(json_files)
    valid = len(pairs)
    print(f"[INDEXING] JSON files: {total} | valid samples: {valid} | skipped: {skipped_count}")

    return pairs


if __name__ == "__main__":
    root_s1 = '/Volumes/PortableSSD/ESA_CCI_UNIPV/DATASET_LC_MAPPING_JSTARS/training/africa/s1'
    root_gt = '/Volumes/PortableSSD/ESA_CCI_UNIPV/DATASET_LC_MAPPING_JSTARS/training/africa/ground_reference'
    root_labels = '/Volumes/PortableSSD/ESA_CCI_UNIPV/DATASET_LC_MAPPING_JSTARS/training/africa/labels'
    t_len = 28
    n = 2

    pairs = build_pairs(root_s1, root_gt, root_labels, t_len)

    print(f"\nTotale tile: {len(pairs)}\n")

    for i, (gt, s1_list) in enumerate(pairs[: n]):
        print(f"[{i}] GT:", os.path.basename(gt))
        for t, s1 in enumerate(s1_list):
            print(f"    t={t}: {os.path.basename(s1)}")
        print("-" * 40)