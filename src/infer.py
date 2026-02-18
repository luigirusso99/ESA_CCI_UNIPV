#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
pipeline.py

Unified pipeline for:
1) SAR tile inference with Deep Learning
2) Merging DL posteriors with external water products
   - seasonality
   - no seasonality

The pipeline is driven by inference.yaml with optional CLI overrides.
"""

import argparse
import copy
import os
import sys
import subprocess
import shutil

from src.tile_inference.config import load_inference_config
from src.tile_inference.SAR_class_map import remap_geotiff_and_json, update_json_classes_from_classified


# --------------------------------------------------
# CLI
# --------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Run DL tile inference and merge posteriors with water products"
    )

    # --- Optional overrides (fallback to YAML) ---
    p.add_argument("--feature-dir", type=str, help="Path to SAR feature directory")
    p.add_argument(
        "--polarization",
        type=str,
        choices=["VH", "VV", "VH_VV"],
        help="Polarization mode to use (overrides data.polarization_mode in YAML)"
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        help="Path to model checkpoint to use (overrides model.checkpoints[polarization])"
    )
    p.add_argument("--output-base-dir", type=str, help="Base output directory")

    p.add_argument("--type", type=str, choices=["static", "historical"])
    p.add_argument("--year", type=int)
    p.add_argument("--area", type=str)
    p.add_argument("--tile", type=str)
    p.add_argument("--source", type=str)

    # --- Execution switches ---
    p.add_argument("--run-seasonality", action="store_true", help="Run seasonality merging")
    p.add_argument("--run-no-seasonality", action="store_true", help="Run no-seasonality merging")

    # --- Config ---
    p.add_argument(
        "-c", "--config",
        default="configs/inference.yaml",
        help="Inference YAML config (default: inference.yaml)"
    )

    p.add_argument(
        "--seasonality-config",
        type=str,
        help="Path to merge_config.json for seasonality merging (overrides YAML)"
    )
    p.add_argument(
        "--no-seasonality-config",
        type=str,
        help="Path to merge_config.json for no-seasonality merging (overrides YAML)"
    )

    return p.parse_args()


# --------------------------------------------------
# Config override helper
# --------------------------------------------------
def override_cfg(cfg: dict, args) -> dict:
    cfg = copy.deepcopy(cfg)

    # Tile / input
    if args.feature_dir:
        cfg["data"]["tile"]["feature_dir"] = args.feature_dir

    # Polarization override
    if args.polarization:
        cfg["data"]["polarization_mode"] = args.polarization

    # Model checkpoint override
    if args.checkpoint:
        pol = cfg["data"]["polarization_mode"]
        if "model" not in cfg:
            raise KeyError("Missing 'model' section in config")
        if "checkpoints" not in cfg["model"]:
            raise KeyError("Missing 'model.checkpoints' section in config")
        cfg["model"]["checkpoints"][pol] = args.checkpoint

    # Output structure
    if args.output_base_dir:
        cfg["output"]["base_dir"] = args.output_base_dir
    if args.type:
        cfg["output"]["identifiers"]["type"] = args.type
    if args.year:
        cfg["output"]["identifiers"]["year"] = args.year
    if args.area:
        cfg["output"]["identifiers"]["area"] = args.area
    if args.tile:
        cfg["output"]["identifiers"]["tile"] = args.tile
    if args.source:
        cfg["output"]["identifiers"]["source"] = args.source

    if args.seasonality_config:
        cfg["water"]["seasonality"]["merge_config"] = args.seasonality_config
    if args.no_seasonality_config:
        cfg["water"]["no_seasonality"]["merge_config"] = args.no_seasonality_config

    return cfg


def enforce_output_identifiers_from_cli(cfg: dict, args) -> dict:
    """
    Ensure that output.identifiers values provided via CLI
    always override YAML values.
    """
    ids = cfg.get("output", {}).get("identifiers", {})

    cli_map = {
        "type": args.type,
        "year": args.year,
        "area": args.area,
        "tile": args.tile,
        "source": args.source,
    }

    for key, value in cli_map.items():
        if value is not None:
            ids[key] = value

    cfg["output"]["identifiers"] = ids
    return cfg


# --------------------------------------------------
# Paths
# --------------------------------------------------
def build_base_output_dir(cfg: dict) -> str:
    o = cfg["output"]
    return os.path.join(
        o["base_dir"],
        o["identifiers"]["type"],
        str(o["identifiers"]["year"]),
        o["identifiers"]["area"],
        o["identifiers"]["tile"],
        o["identifiers"]["source"],
    )


def build_intermediate_dir(base_out: str) -> str:
    return os.path.join(base_out, "_intermediate")


# --------------------------------------------------
# DL inference (wrapper)
# --------------------------------------------------
def run_dl_inference(cfg: dict, intermediate_dir: str):
    os.makedirs(intermediate_dir, exist_ok=True)

    # Force DL outputs to intermediate dir
    cfg = copy.deepcopy(cfg)
    cfg["output"]["base_dir"] = intermediate_dir

    print("[PIPELINE] Running DL inference...")
    from src.tile_inference.main import main as dl_main

    outputs = dl_main(cfg_override=cfg)

    return outputs

# --------------------------------------------------
# Merging
# --------------------------------------------------
def run_merging(
    mode: str,
    dl_outputs: dict,
    cfg: dict,
    base_out: str,
):
    """
    mode: 'seasonality' | 'no_seasonality'
    """
    water_cfg = cfg["water"][mode]
    merge_cfg = water_cfg["merge_config"]

    out_dir = os.path.join(base_out, mode)
    os.makedirs(out_dir, exist_ok=True)

    print(f"[PIPELINE] Running merging ({mode})...")

    cmd = [
        sys.executable,
        "-m", "src.tile_merging.merge_posteriors_DL_final",
        "-i", dl_outputs["posteriors"],
        "-ci", dl_outputs["classified"],
        "-j", dl_outputs["json"],
        "-o", out_dir,
        "-c", merge_cfg,
    ]

    subprocess.run(cmd, check=True)


# --------------------------------------------------
# MAIN
# --------------------------------------------------
def main():
    args = parse_args()

    # --- Load config ---
    cfg = load_inference_config(args.config)

    # --------------------------------------------------
    # BACKWARD-COMPATIBILITY ALIASES (required by legacy loaders)
    # --------------------------------------------------
    if "data" in cfg:
        cfg["polarization_mode"] = cfg["data"].get("polarization_mode")
        cfg["pol_map"] = cfg["data"].get("pol_map")
        cfg["band_mapping"] = cfg["data"].get("band_mapping")
        cfg["n_features"] = cfg["data"].get("n_features")
        cfg["tile"] = cfg["data"].get("tile")

    if "preprocessing" in cfg:
        cfg["normalization"] = cfg["preprocessing"].get("normalization")

    if "output" in cfg and "identifiers" in cfg["output"]:
        cfg["output_legacy"] = {
            "base_dir": cfg["output"].get("base_dir"),
            "type": cfg["output"]["identifiers"].get("type"),
            "year": cfg["output"]["identifiers"].get("year"),
            "area": cfg["output"]["identifiers"].get("area"),
            "tile": cfg["output"]["identifiers"].get("tile"),
            "source": cfg["output"]["identifiers"].get("source"),
        }

    # --- Override with CLI ---
    cfg = override_cfg(cfg, args)
    cfg = enforce_output_identifiers_from_cli(cfg, args)

    # --------------------------------------------------
    # Synchronize identifiers across config sections (DO NOT overwrite data.tile dict)
    # Keep legacy alias consistent and optionally store tile id for downstream use.
    # --------------------------------------------------
    if "output" in cfg and "identifiers" in cfg["output"]:
        ids = cfg["output"]["identifiers"]

        # Legacy alias used by some downstream components
        cfg["tile"] = ids.get("tile")

        # Preserve data.tile structure (it must stay a dict holding feature_dir, etc.)
        if "data" in cfg and isinstance(cfg.get("data", {}).get("tile"), dict):
            # Store tile id as an extra field (harmless if unused)
            cfg["data"]["tile"]["tile_id"] = ids.get("tile")
            cfg["data"]["tile"]["year"] = ids.get("year")
            cfg["data"]["tile"]["area"] = ids.get("area")
            cfg["data"]["tile"]["source"] = ids.get("source")

    # --------------------------------------------------
    # RE-BUILD LEGACY OUTPUT IDENTIFIERS AFTER CLI OVERRIDES
    # --------------------------------------------------
    # This ensures that file naming (e.g., S1_18MYS_2024_*) follows
    # the CLI-provided identifiers and not the original YAML values.
    if "output" in cfg and "identifiers" in cfg["output"]:
        cfg["output_legacy"] = {
            "base_dir": cfg["output"].get("base_dir"),
            "type": cfg["output"]["identifiers"].get("type"),
            "year": cfg["output"]["identifiers"].get("year"),
            "area": cfg["output"]["identifiers"].get("area"),
            "tile": cfg["output"]["identifiers"].get("tile"),
            "source": cfg["output"]["identifiers"].get("source"),
        }

    required_ids = ["type", "year", "area", "tile", "source"]
    for k in required_ids:
        if cfg["output"]["identifiers"].get(k) is None:
            raise ValueError(
                f"[infer.py] Missing output identifier '{k}'. "
                "Specify it either in inference.yaml or via CLI."
            )

    # --- Output dirs ---
    # Recompute base_out and intermediate_dir strictly from final cfg["output"]["identifiers"]
    base_out = os.path.join(
        cfg["output"]["base_dir"],
        cfg["output"]["identifiers"]["type"],
        str(cfg["output"]["identifiers"]["year"]),
        cfg["output"]["identifiers"]["area"],
        cfg["output"]["identifiers"]["tile"],
        cfg["output"]["identifiers"]["source"],
    )
    intermediate_dir = os.path.join(base_out, "_intermediate")

    print("\n[DEBUG] FINAL CONFIG USED FOR DL INFERENCE")
    print(f"  polarization_mode : {cfg['data']['polarization_mode']}")
    feature_dir_debug = cfg.get("data", {}).get("tile", {}).get("feature_dir")
    print(f"  feature_dir       : {feature_dir_debug}")
    print(f"  checkpoint        : {cfg['model']['checkpoints'][cfg['data']['polarization_mode']]}")
    print(f"  output_base_dir   : {cfg['output']['base_dir']}")
    print(f"  resolved intermediate_dir : {intermediate_dir}")

    # --- DL inference ---
    dl_outputs = run_dl_inference(cfg, intermediate_dir)

    # --- Decide modes (CLI MUST override YAML) ---
    # If CLI flags are provided, they take absolute priority over YAML.
    if args.run_seasonality:
        cfg["water"]["seasonality"]["enabled"] = True
    if args.run_no_seasonality:
        cfg["water"]["no_seasonality"]["enabled"] = True

    # If user explicitly asks only one mode, disable the other
    if args.run_no_seasonality and not args.run_seasonality:
        cfg["water"]["seasonality"]["enabled"] = False
    if args.run_seasonality and not args.run_no_seasonality:
        cfg["water"]["no_seasonality"]["enabled"] = False

    run_seas = cfg["water"]["seasonality"]["enabled"]
    run_no_seas = cfg["water"]["no_seasonality"]["enabled"]

        # --- Merging ---
    if run_seas:
        run_merging("seasonality", dl_outputs, cfg, base_out)

    if run_no_seas:
        run_merging("no_seasonality", dl_outputs, cfg, base_out)

    # --------------------------------------------------
    # Robust search of all remapping targets under base_out
    # --------------------------------------------------
    remapped_counter = 0
    search_root = base_out

    print(f"[PIPELINE] Searching recursively for posteriors under: {search_root}")

    if not os.path.isdir(search_root):
        raise RuntimeError(f"[PIPELINE ERROR] Output directory not found: {search_root}")

    for root, dirs, files in os.walk(search_root):
        # Skip DL intermediate outputs
        if "_intermediate" in root:
            continue

        # Look for any *_posteriors.tif produced by merging
        tif_candidates = [f for f in files if f.endswith("_posteriors.tif")]

        for tif_name in tif_candidates:
            geotiff_path = os.path.join(root, tif_name)

            # Expected paired JSON has the same prefix
            json_name = tif_name.replace("_posteriors.tif", "_posteriors.json")
            json_path = os.path.join(root, json_name)

            if not os.path.exists(json_path):
                print(f"[WARNING] JSON not found for {geotiff_path}, skipping.")
                continue

            print("[PIPELINE] Remapping target found:")
            print(f"  TIFF: {geotiff_path}")
            print(f"  JSON: {json_path}")

            # 1) Apply UNIGE posterior remapping
            remap_geotiff_and_json(geotiff_path, json_path)

            # 2) OPTIONAL: update JSON classes using classified map if present
            classified_name = tif_name.replace("_posteriors.tif", "_classified.tif")
            classified_path = os.path.join(root, classified_name)

            if os.path.exists(classified_path):
                print(f"[PIPELINE] Updating JSON classes using classified map: {classified_path}")
                update_json_classes_from_classified(json_path, classified_path)
            else:
                print(f"[WARNING] Classified map not found for {geotiff_path}, JSON classes not updated.")

            remapped_counter += 1

    if remapped_counter == 0:
        raise RuntimeError(
            "[PIPELINE ERROR] No posteriors.tif were found anywhere under base_out. "
            "Check merging output structure or filenames."
        )

    print(f"[PIPELINE] Remapping completed. Files processed: {remapped_counter}")

    # --------------------------------------------------
    # CLEANUP INTERMEDIATE FILES
    # --------------------------------------------------
    if os.path.isdir(intermediate_dir):
        print(f"[PIPELINE] Cleaning intermediate directory: {intermediate_dir}")
        shutil.rmtree(intermediate_dir)

    print("\n[PIPELINE] DONE")
    print(f"Base output directory: {base_out}")


if __name__ == "__main__":
    main()