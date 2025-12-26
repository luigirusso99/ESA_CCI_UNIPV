import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
# src/data/tile_split.py

import json
import numpy as np
from typing import Dict, List, Tuple

from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedShuffleSplit


def load_tile_stats(path: str) -> Tuple[List[str], np.ndarray]:
    """
    Load tile statistics from JSON.

    Returns:
        tile_ids: list of tile names
        P: array shape (n_tiles, n_classes)
    """
    with open(path, "r") as f:
        stats = json.load(f)

    tile_ids = list(stats.keys())
    P = np.array([stats[t] for t in tile_ids], dtype=np.float32)

    return tile_ids, P


def cluster_tiles(
    P: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
) -> np.ndarray:
    """
    Cluster tiles based on class distribution vectors.
    """
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
    )
    cluster_ids = kmeans.fit_predict(P)
    return cluster_ids


def merge_singleton_clusters(
    P: np.ndarray,
    cluster_ids: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    """
    Merge clusters that have fewer than 2 tiles by assigning their tiles
    to the nearest non-singleton cluster based on Euclidean distance.

    Args:
        P: Feature array of shape (n_tiles, n_classes)
        cluster_ids: Array of cluster assignments for each tile
        n_clusters: Number of clusters

    Returns:
        Updated cluster_ids with singletons merged.
    """
    cluster_ids = cluster_ids.copy()
    unique, counts = np.unique(cluster_ids, return_counts=True)
    cluster_sizes = dict(zip(unique, counts))

    # Identify singleton clusters
    singleton_clusters = [c for c, size in cluster_sizes.items() if size < 2]
    if not singleton_clusters:
        return cluster_ids  # No singletons to merge

    # Compute centroids of non-singleton clusters
    non_singleton_clusters = [c for c in unique if c not in singleton_clusters]
    centroids = {}
    for c in non_singleton_clusters:
        centroids[c] = P[cluster_ids == c].mean(axis=0)

    # For each tile in singleton clusters, reassign to nearest non-singleton cluster
    for singleton_cluster in singleton_clusters:
        singleton_indices = np.where(cluster_ids == singleton_cluster)[0]
        for idx in singleton_indices:
            tile_vec = P[idx]
            # Compute distances to centroids
            dists = np.array([np.linalg.norm(tile_vec - centroids[c]) for c in non_singleton_clusters])
            nearest_cluster = non_singleton_clusters[np.argmin(dists)]
            cluster_ids[idx] = nearest_cluster

    print(f"[merge_singleton_clusters] Merged {len(singleton_clusters)} singleton clusters.")
    return cluster_ids


def split_tiles_stratified(
    tile_ids: List[str],
    cluster_ids: np.ndarray,
    val_fraction: float,
    random_state: int = 42,
) -> Tuple[List[str], List[str]]:
    """
    Stratified split of tiles based on cluster IDs.
    """
    sss = StratifiedShuffleSplit(
        n_splits=1,
        test_size=val_fraction,
        random_state=random_state,
    )

    indices = np.arange(len(tile_ids))
    train_idx, val_idx = next(
        sss.split(indices, cluster_ids)
    )

    train_tiles = [tile_ids[i] for i in train_idx]
    val_tiles = [tile_ids[i] for i in val_idx]

    return train_tiles, val_tiles


# --- Visualization function for clustering ---
def plot_tile_clustering(
    features: np.ndarray,
    tile_ids: List[str],
    cluster_labels: np.ndarray,
    save_path: str,
    title: str = "Tile clustering based on class distributions",
):
    """
    Publication-ready PCA visualization of tile clustering.

    Notes:
    - PCA is used only for 2D visualization; clustering is done in the original feature space.
    - If cluster_labels is None, labels are computed with KMeans using up to 10 clusters
      (or fewer if number of tiles is smaller), to provide a quick visual diagnostic.
      Prefer passing cluster_labels from your actual clustering for consistency.
    """
    if features.ndim != 2:
        raise ValueError(f"features must be 2D (n_tiles, n_classes). Got: {features.shape}")

    n_tiles = features.shape[0]

    # If labels aren't provided, compute quick diagnostic clusters
    if cluster_labels is None:
        n_clusters = min(10, n_tiles) if n_tiles > 0 else 1
        kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
        cluster_labels = kmeans.fit_predict(features)

    pca = PCA(n_components=2, random_state=0)
    emb = pca.fit_transform(features)

    plt.figure(figsize=(7, 6))
    sc = plt.scatter(
        emb[:, 0],
        emb[:, 1],
        c=cluster_labels,
        cmap="tab10",
        s=60,
        alpha=0.85,
        edgecolors="k",
        linewidths=0.4,
    )

    plt.xlabel("PCA-1", fontsize=12)
    plt.ylabel("PCA-2", fontsize=12)
    plt.title(title, fontsize=13)

    cbar = plt.colorbar(sc)
    cbar.set_label("Cluster ID", fontsize=11)

    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def create_tile_split(
    tile_stats_path: str,
    n_clusters: int,
    val_fraction: float,
    random_state: int,
    save_path: str,
):
    """
    Full pipeline:
    - load stats
    - cluster tiles
    - stratified split
    - save split to JSON
    """
    tile_ids, P = load_tile_stats(tile_stats_path)

    cluster_ids = cluster_tiles(
        P=P,
        n_clusters=n_clusters,
        random_state=random_state,
    )

    cluster_ids = merge_singleton_clusters(
        P=P,
        cluster_ids=cluster_ids,
        n_clusters=n_clusters,
    )

    train_tiles, val_tiles = split_tiles_stratified(
        tile_ids=tile_ids,
        cluster_ids=cluster_ids,
        val_fraction=val_fraction,
        random_state=random_state,
    )

    split = {
        "n_tiles": len(tile_ids),
        "n_clusters": n_clusters,
        "val_fraction": val_fraction,
        "train_tiles": train_tiles,
        "val_tiles": val_tiles,
    }

    with open(save_path, "w") as f:
        json.dump(split, f, indent=2)

    print(f"[tile_split] Saved split to: {save_path}")
    print(f"[tile_split] Train tiles: {len(train_tiles)}")
    print(f"[tile_split] Val tiles: {len(val_tiles)}")