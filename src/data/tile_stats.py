# src/data/tile_stats.py

import os
import json
import numpy as np
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from src.utils.raster_io import read_raster
from src.data.preprocessing import nan_to_zero, remap_mask_values
from src.data.legend import Legend, load_legend
from src.utils.config import load_config


def compute_tile_class_distribution(
    gt_path: str,
    legend: Legend,
) -> np.ndarray:
    """
    Compute normalized class distribution vector for ONE tile.

    Returns:
        p (np.ndarray): shape (num_classes,)
    """
    gt, _ = read_raster(gt_path)

    if gt.ndim == 3:
        gt = gt[0]  # (H, W)

    gt = nan_to_zero(gt)
    gt = remap_mask_values(gt, legend.raw_to_class)

    gt_flat = gt.reshape(-1)

    valid_mask = gt_flat != legend.ignore_index
    gt_valid = gt_flat[valid_mask]

    p = np.zeros(legend.num_classes, dtype=np.float32)

    if gt_valid.size == 0:
        return p  # tile completamente no-data

    for c in range(legend.num_classes):
        p[c] = np.sum(gt_valid == c)

    p /= p.sum()
    return p


def compute_all_tile_stats(
    root_gt: str,
    legend: Legend,
    tile_list: Optional[List[str]] = None,
    save_path: Optional[str] = None,
) -> Dict[str, List[float]]:
    """
    Compute class distribution vectors for ALL tiles in root_gt.

    Returns:
        stats: dict {tile_name: [p_c1, ..., p_cK]}
    """
    stats = {}

    gt_files = sorted([
        f for f in os.listdir(root_gt)
        if not f.startswith(".")
    ])

    if tile_list is not None:
        gt_files = [f for f in gt_files if f in tile_list]

    for fname in gt_files:
        tile_id = os.path.splitext(fname)[0]
        gt_path = os.path.join(root_gt, fname)

        p = compute_tile_class_distribution(
            gt_path=gt_path,
            legend=legend,
        )

        stats[tile_id] = p.tolist()

    if save_path is not None:
        with open(save_path, "w") as f:
            json.dump(stats, f, indent=2)

    return stats


def choose_val_fraction(
    stats: Dict[str, List[float]],
    min_tiles_per_class: int,
    high_fraction: float = 0.3,
    low_fraction: float = 0.2,
) -> float:
    """
    Decide validation fraction based on how many tiles contain each class.

    Rule:
    - For each class c, count tiles where p_c > 0
    - If ANY class appears in fewer than 2 * min_tiles_per_class tiles,
      return high_fraction (more robust validation)
    - Otherwise return low_fraction
    """
    if not stats:
        return low_fraction  # default if no stats

    num_classes = len(next(iter(stats.values())))
    class_tile_counts = [0] * num_classes

    for p_list in stats.values():
        for c in range(num_classes):
            if p_list[c] > 0:
                class_tile_counts[c] += 1

    for count in class_tile_counts:
        if count < 2 * min_tiles_per_class:
            return high_fraction

    return low_fraction


# --------------------------------------------------
# Visualization utilities (for publication-quality plots)
# --------------------------------------------------

def plot_tile_clustering(
    stats: Dict[str, List[float]],
    n_clusters: int,
    save_path: str,
    title: str = "Tile clustering based on class distribution",
):
    """
    Reduce class-distribution vectors with PCA and plot KMeans clusters.
    """
    tile_ids = list(stats.keys())
    X = np.array([stats[t] for t in tile_ids])

    # PCA to 2D for visualization
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X)

    # Clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(X)

    # Plot
    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=cluster_ids,
        cmap="tab10",
        s=60,
        edgecolor="k",
        alpha=0.85,
    )

    plt.xlabel("PCA component 1", fontsize=12)
    plt.ylabel("PCA component 2", fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.4)

    cbar = plt.colorbar(scatter, ticks=range(n_clusters))
    cbar.set_label("Cluster ID", fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# --------------------------------------------------
# Main (one-shot analysis & plotting)
# --------------------------------------------------
if __name__ == "__main__":
    """
    Example usage:
    python -m src.data.tile_stats
    """

    cfg = load_config("configs/dataset.yaml")
    legend = load_legend("configs/legend.yaml")

    base_path = cfg["dataset"]["base_path"]
    region = cfg["dataset"]["region"]

    root_gt = os.path.join(base_path, region, "ground_reference")

    split_dir = os.path.join(
        cfg["derived"]["splits_base_dir"],
        region,
    )
    os.makedirs(split_dir, exist_ok=True)

    stats_path = os.path.join(
        split_dir,
        cfg["derived"]["tile_stats_file"],
    )

    fig_path = os.path.join(split_dir, "tile_clustering_pca.png")

    print("[tile_stats] Computing tile statistics...")
    stats = compute_all_tile_stats(
        root_gt=root_gt,
        legend=legend,
        save_path=stats_path,
    )

    min_tiles_per_class = cfg["tile_split"]["min_tiles_per_class"]
    chosen_val_fraction = choose_val_fraction(stats, min_tiles_per_class)

    # Compute class_tile_counts for saving
    num_classes = len(next(iter(stats.values()))) if stats else 0
    class_tile_counts = {str(c): 0 for c in range(num_classes)}
    for p_list in stats.values():
        for c in range(num_classes):
            if p_list[c] > 0:
                class_tile_counts[str(c)] += 1

    split_summary = {
        "region": region,
        "num_tiles": len(stats),
        "chosen_val_fraction": chosen_val_fraction,
        "min_tiles_per_class": min_tiles_per_class,
        "class_tile_counts": class_tile_counts,
    }

    summary_path = os.path.join(split_dir, "tile_split_summary.json")
    with open(summary_path, "w") as f:
        json.dump(split_summary, f, indent=2)

    print("[tile_stats] Plotting clustering visualization...")
    plot_tile_clustering(
        stats=stats,
        n_clusters=cfg["tile_split"]["clustering"]["n_clusters"],
        save_path=fig_path,
        title=f"{region.capitalize()} tiles clustered by class distribution",
    )

    print(f"[tile_stats] Stats saved to: {stats_path}")
    print(f"[tile_stats] Figure saved to: {fig_path}")