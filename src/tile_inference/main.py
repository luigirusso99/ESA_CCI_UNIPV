# src/tile_inference/main.py
import os
import torch
import numpy as np
from typing import Optional

from src.tile_inference.config import load_inference_config
from src.tile_inference.window_reader import FeatureWindowReader
from src.tile_inference.tile_inference_engine import run_sliding_window_inference
from src.tile_inference.writer import (
    write_prediction_tile,
    write_posteriors_uint8_tif,
    write_posteriors_json,
)
from src.tile_inference.rescale_probabilities_to_uint8 import (
    rescale_probabilities_to_uint8
)

from src.data.legend import load_legend


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main(cfg_override: Optional[dict] = None):

    # --------------------------------------------------
    # CONFIG & DEVICE
    # --------------------------------------------------
    if cfg_override is None:
        cfg = load_inference_config("src/tile_inference/inference.yaml")
    else:
        cfg = cfg_override
    device = get_device()
    print(f"[MAIN] Device: {device}")

    legend = load_legend("configs/legend.yaml")

    # --------------------------------------------------
    # FORCE CLI/PARSER OVERRIDES ON OUTPUT IDENTIFIERS
    # --------------------------------------------------
    # Support both legacy YAML structure and parser-overridden flat structure.
    # If `output.identifiers` exists (YAML), merge it into `output` only for
    # missing keys. CLI overrides passed via cfg_override must always win.
    if "output" in cfg and isinstance(cfg["output"], dict):
        identifiers = cfg["output"].get("identifiers", {})
        for k, v in identifiers.items():
            # Do NOT overwrite values already injected by CLI/parser
            cfg["output"].setdefault(k, v)

        # remove nested block to avoid ambiguity downstream
        if "identifiers" in cfg["output"]:
            del cfg["output"]["identifiers"]

    # --------------------------------------------------
    # OUTPUT PATH (rigid structure)
    # --------------------------------------------------
    out_base_dir = cfg['output']['base_dir']
    out_cfg = cfg["output"]

    out_dir = os.path.join(
        out_base_dir,
        out_cfg["type"],
        str(out_cfg["year"]),
        out_cfg["area"],
        out_cfg["tile"],
        out_cfg["source"],
    )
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

    pol = cfg["polarization_mode"]
    ckpt = cfg["model"]["checkpoints"][pol]

    print(f"[MAIN] Loading checkpoint ({pol}): {ckpt}")

    if not os.path.isfile(ckpt):
        raise FileNotFoundError(
            f"Checkpoint not found for polarization {pol}: {ckpt}"
        )

    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(
        state["model_state_dict"] if "model_state_dict" in state else state
    )
    model.to(device).eval()

    # --------------------------------------------------
    # FEATURE READER + INFERENCE
    # --------------------------------------------------
    with FeatureWindowReader(
        feature_dir=cfg["data"]["tile"]["feature_dir"],
        n_features=int(cfg["data"]["n_features"]),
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
        # RESCALE POSTERIORS TO UINT8 (FINAL DELIVERABLE, IN-MEMORY)
        # --------------------------------------------------
        prob_u8 = rescale_probabilities_to_uint8(prob)

        # Free float probabilities to reduce memory footprint
        del prob

    # --------------------------------------------------
    # OUTPUT FILENAMES
    # --------------------------------------------------
    src = out_cfg["source"]
    tile = out_cfg["tile"]
    year = out_cfg["year"]

    classified_name = f"{src}_{tile}_{year}_classified.tif"
    posteriors_name = f"{src}_{tile}_{year}_posteriors.tif"
    json_name = f"{src}_{tile}_{year}_posteriors.json"

    classified_path = os.path.join(out_dir, classified_name)
    posteriors_path = os.path.join(out_dir, posteriors_name)
    json_path = os.path.join(out_dir, json_name)

    # --------------------------------------------------
    # WRITE OUTPUTS
    # --------------------------------------------------
    write_prediction_tile(
        out_path=classified_path,
        pred=pred,
        reference_profile=reader.profile,
        feature_dir=cfg["data"]["tile"]["feature_dir"],
    )

    write_posteriors_uint8_tif(
        out_path=posteriors_path,
        prob_u8=prob_u8,
        reference_profile=reader.profile,
        feature_dir=cfg["data"]["tile"]["feature_dir"],
    )

    # --------------------------------------------------
    # POSTERIORS JSON
    # --------------------------------------------------
    # The posteriors contain one band per class in the legend,
    # regardless of their presence in the final argmax map
    all_classes = list(range(legend.num_classes))

    json_meta = {
        "year": year,
        "area": out_cfg["area"],
        "tile": tile,
        "type": out_cfg["type"],
        "source": src,
        "file_name": posteriors_name,
        "SAR_class": all_classes,
        "channel_num": legend.num_classes,
    }

    write_posteriors_json(json_path, json_meta)

    print("[DONE] Tile inference completed")
    print(f"  → classified : {classified_path}")
    print(f"  → posteriors : {posteriors_path}")
    print(f"  → json       : {json_path}")

    return {
        "classified": classified_path,
        "posteriors": posteriors_path,
        "json": json_path,
        "out_dir": out_dir,
    }


if __name__ == "__main__":
    main()