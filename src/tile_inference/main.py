# src/tile_inference/main.py

# NOTE:
# This script assumes that all feature GeoTIFFs for the target tile have already been:
#   - reprojected to the same UTM zone,
#   - resampled to a 10 m pixel spacing,
#   - aligned on an identical grid with size 10980 × 10980 pixels.
#
# If this preprocessing has not been performed yet, please run:
#   "wgs_to_utm_reprojection_s2_V2.py"
# on each feature GeoTIFF belonging to the target tile before launching tile inference.

import os
import torch

from src.tile_inference.config import load_inference_config
from src.tile_inference.window_reader import FeatureWindowReader
from src.tile_inference.tile_inference_engine import run_sliding_window_inference
from src.tile_inference.writer import (
    write_prediction_tile,
    write_probability_tile,
)

from src.data.legend import load_legend


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():

    # --------------------------------------------------
    # CONFIG & DEVICE
    # --------------------------------------------------
    cfg = load_inference_config("src/tile_inference/inference.yaml")
    device = get_device()
    print(f"[MAIN] Device: {device}")

    legend = load_legend("configs/legend.yaml")

    feature_dir = cfg["tile"]["feature_dir"]
    out_dir = cfg["tile"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    # --------------------------------------------------
    # MODEL
    # --------------------------------------------------
    from src.models.swin_unetr import build_swin_unetr

    model = build_swin_unetr(
        img_size=int(cfg["patching"]["patch_size"]),
        in_channels=int(cfg["n_channels"]),
        out_channels=legend.num_classes,
        feature_size=int(cfg["model"]["feature_size"]),
        spatial_dims=2,
        device=device,
    )

    ckpt = cfg["model"]["checkpoint"]
    print(f"[MAIN] Loading checkpoint: {ckpt}")

    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(
        state["model_state_dict"] if "model_state_dict" in state else state
    )

    model.to(device).eval()

    # --------------------------------------------------
    # FEATURE READER + INFERENCE
    # --------------------------------------------------
    with FeatureWindowReader(
        feature_dir=feature_dir,
        n_features=int(cfg["n_features"]),
    ) as reader:

        print(f"[MAIN] Tile size: {reader.H} x {reader.W}")
        print(
            f"[MAIN] Mode: {cfg['polarization_mode']} | "
            f"bands={cfg['bands']} | "
            f"channels={cfg['n_channels']}"
        )

        pred, prob = run_sliding_window_inference(
            reader=reader,
            model=model,
            cfg=cfg,
            device=device,
            out_dir=out_dir,
        )

        # --------------------------------------------------
        # WRITE OUTPUTS
        # --------------------------------------------------
        pred_path = os.path.join(out_dir, "pred_classes.tif")
        prob_path = os.path.join(out_dir, "probabilities.tif")

        write_prediction_tile(
            out_path=pred_path,
            pred=pred,
            reference_profile=reader.profile,
        )

        write_probability_tile(
            out_path=prob_path,
            prob=prob,
            reference_profile=reader.profile,
        )

        print("[DONE] Tile inference completed")
        print(f"  → classes: {pred_path}")
        print(f"  → probs:   {prob_path}")


if __name__ == "__main__":
    main()