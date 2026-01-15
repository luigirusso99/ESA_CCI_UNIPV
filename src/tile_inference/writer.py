# src/tile_inference/writer.py
import os
import rasterio
import numpy as np

def write_prediction_tile(
    out_path: str,
    pred: np.ndarray,              # (H, W) uint8
    reference_profile: dict,
):
    """
    Write predicted class map to GeoTIFF.
    """

    profile = reference_profile.copy()
    profile.update(
        count=1,
        dtype=rasterio.uint8,
        compress="lzw",
        nodata=0,
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(pred.astype(np.uint8), 1)

    print(f"[WRITER] Class prediction written to: {out_path}")


def write_probability_tile(
    out_path: str,
    prob: np.ndarray,              # (K, H, W) float32
    reference_profile: dict,
):
    """
    Write per-class probability maps to a multi-band GeoTIFF.

    Each band corresponds to one class probability.
    """

    assert prob.ndim == 3, "prob must have shape (K, H, W)"

    K, H, W = prob.shape

    profile = reference_profile.copy()
    profile.update(
        count=K,
        dtype=rasterio.float32,
        compress="lzw",
        nodata=None,
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with rasterio.open(out_path, "w", **profile) as dst:
        for k in range(K):
            dst.write(prob[k].astype(np.float32), k + 1)

    print(f"[WRITER] Probability cube written to: {out_path}")