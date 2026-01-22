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

def write_posteriors_uint8_tif(
    out_path: str,
    prob_u8: np.ndarray,          # (K, H, W) uint8
    reference_profile: dict,
):
    """
    Write posterior probability maps (uint8) to GeoTIFF.
    Values are expected in [1,255], nodata=0.
    """

    profile = reference_profile.copy()
    profile.update(
        count=prob_u8.shape[0],
        dtype=rasterio.uint8,
        nodata=0,
        compress="deflate",
        predictor=2,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        BIGTIFF="IF_NEEDED",
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with rasterio.open(out_path, "w", **profile) as dst:
        for k in range(prob_u8.shape[0]):
            dst.write(prob_u8[k], k + 1)

    print(f"[WRITER] Posteriors (uint8) written to: {out_path}")

def write_posteriors_json(path, meta: dict):
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)