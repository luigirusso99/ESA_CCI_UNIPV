"""
Run tile-based class-distribution clustering and train/validation split.

This script is meant to be executed ONCE per region.
It:
1. Reads dataset.yaml
2. Computes tile-level class statistics (if not existing)
3. Performs clustering-based tile split (if not existing)
4. Saves results under configs/splits/<region>/

If outputs already exist, it will NOT recompute them
unless `force=True` is set.
"""

import os
import json
from typing import List, Optional

from src.utils.config import load_config
from src.data.legend import load_legend
from src.data.tile_stats import compute_all_tile_stats
from src.data.tile_split import create_tile_split

import numpy as np


def compute_class_weights_from_tile_stats(
    tile_stats: dict,
    train_tiles: list,
    epsilon: float = 1e-6,
    ignore_class_ids: Optional[List[int]] = None,
):
    """
    Compute class weights from tile-level class distributions
    using inverse square-root frequency.
    Classes not present in training tiles get weight = 0.
    Classes in ignore_class_ids are excluded from optimization and get weight = 0.
    """
    import numpy as np

    train_vectors = np.array([tile_stats[t] for t in train_tiles])
    p_c = train_vectors.mean(axis=0)

    if ignore_class_ids is not None:
        for cid in ignore_class_ids:
            p_c[cid] = 0.0

    weights = np.zeros_like(p_c, dtype=np.float32)

    present_mask = p_c > 0
    weights[present_mask] = 1.0 / np.sqrt(p_c[present_mask] + epsilon)

    if ignore_class_ids is not None:
        for cid in ignore_class_ids:
            weights[cid] = 0.0

    # normalize only over active classes
    mean_active = weights[present_mask].mean()
    if mean_active > 0:
        weights[present_mask] /= mean_active

    return weights.tolist()


def run_tile_split(
    dataset_cfg_path: str = "configs/dataset.yaml",
    legend_cfg_path: str = "configs/legend.yaml",
    force: bool = False,
):
    # --------------------------------------------------
    # Load configs
    # --------------------------------------------------
    cfg = load_config(dataset_cfg_path)
    legend = load_legend(legend_cfg_path)
    train_cfg = load_config("configs/training.yaml")

    # --------------------------------------------------
    # Determine regions list (handle legacy single region)
    # --------------------------------------------------
    if "regions" in cfg["dataset"]:
        regions = cfg["dataset"]["regions"]
    elif "region" in cfg["dataset"]:
        regions = [cfg["dataset"]["region"]]
    else:
        raise ValueError("No 'region' or 'regions' key found in dataset config")

    ignore_class_ids = train_cfg["loss"].get("ignore_class_ids", [train_cfg["loss"].get("ignore_index", 0)])

    # --------------------------------------------------
    # Loop over regions
    # --------------------------------------------------
    for region in regions:
        print(f"[run_tile_split] Processing region: {region}")

        # --------------------------------------------------
        # Resolve dataset paths
        # --------------------------------------------------
        base_path = cfg["dataset"]["base_path"]
        root_gt = os.path.join(base_path, region, "ground_reference")

        # --------------------------------------------------
        # Resolve derived-data paths
        # --------------------------------------------------
        splits_base = cfg["derived"]["splits_base_dir"]
        region_split_dir = os.path.join(splits_base, region)

        os.makedirs(region_split_dir, exist_ok=True)

        tile_stats_path = os.path.join(
            region_split_dir,
            cfg["derived"]["tile_stats_file"],
        )

        tile_split_path = os.path.join(
            region_split_dir,
            cfg["derived"]["tile_split_file"],
        )

        # --------------------------------------------------
        # Tile statistics
        # --------------------------------------------------
        if not os.path.exists(tile_stats_path) or force:
            print(f"[run_tile_split] Computing tile statistics for region {region}...")
            compute_all_tile_stats(
                root_gt=root_gt,
                legend=legend,
                save_path=tile_stats_path,
            )
        else:
            print(f"[run_tile_split] Tile stats already exist for region {region}: {tile_stats_path}")

        # --------------------------------------------------
        # Tile clustering + split
        # --------------------------------------------------
        if not os.path.exists(tile_split_path) or force:
            print(f"[run_tile_split] Creating tile-based train/val split for region {region}...")

            create_tile_split(
                tile_stats_path=tile_stats_path,
                n_clusters=cfg["tile_split"]["clustering"]["n_clusters"],
                val_fraction=cfg["tile_split"]["split"]["val_fraction"],
                random_state=cfg["tile_split"]["clustering"]["random_state"],
                save_path=tile_split_path,
            )
        else:
            print(f"[run_tile_split] Tile split already exists for region {region}: {tile_split_path}")

        # --------------------------------------------------
        # Summary
        # --------------------------------------------------
        with open(tile_split_path, "r") as f:
            split = json.load(f)

        # --------------------------------------------------
        # Compute & save class weights (train tiles only)
        # --------------------------------------------------
        weights_path = os.path.join(region_split_dir, "class_weights.json")

        if not os.path.exists(weights_path) or force:
            print(f"[run_tile_split] Computing class weights from training tiles for region {region}...")

            with open(tile_stats_path, "r") as f:
                stats = json.load(f)

            weights = compute_class_weights_from_tile_stats(
                tile_stats=stats,
                train_tiles=split["train_tiles"],
                ignore_class_ids=ignore_class_ids,
            )

            with open(weights_path, "w") as f:
                json.dump(
                    {
                        "method": "inverse_sqrt",
                        "epsilon": 1e-6,
                        "weights": weights,
                        "num_classes": len(weights),
                        "computed_on": "train_tiles_only",
                        "ignored_classes": ignore_class_ids,
                    },
                    f,
                    indent=2,
                )

            print(f"[run_tile_split] Class weights saved to: {weights_path}")
        else:
            print(f"[run_tile_split] Class weights already exist for region {region}: {weights_path}")

        print(f"\n[tile split summary for region {region}]")
        print(f"Region        : {region}")
        print(f"Total tiles   : {split['n_tiles']}")
        print(f"Clusters      : {split['n_clusters']}")
        print(f"Train tiles   : {len(split['train_tiles'])}")
        print(f"Val tiles     : {len(split['val_tiles'])}")
        print(f"Saved to      : {tile_split_path}")


if __name__ == "__main__":
    run_tile_split()