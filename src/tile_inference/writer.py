# src/tile_inference/writer.py
import os
import rasterio
import numpy as np
import json 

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

def write_posteriors_tif(out_path, prob, reference_profile):
    """
    Write posterior probability maps to GeoTIFF.

    Parameters
    ----------
    prob : np.ndarray
        Array of shape (K, H, W) with float32 probabilities.
    """
    profile = reference_profile.copy()
    profile.update(
        count=prob.shape[0],
        dtype=rasterio.float32,
        compress="lzw",
        tiled=True,
        blockxsize=256,
        blockysize=256,
        BIGTIFF="IF_NEEDED",
        nodata=None,
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with rasterio.open(out_path, "w", **profile) as dst:
        for k in range(prob.shape[0]):
            dst.write(prob[k].astype(np.float32), k + 1)

    print(f"[WRITER] Posteriors written to: {out_path}")

def write_posteriors_json(path, meta: dict):
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)