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

    # Tile / input (CLI-driven)
    if args.feature_dir:
        cfg.setdefault("cli", {})
        cfg["cli"]["feature_dir"] = args.feature_dir

    # Polarization override
    if args.polarization:
        cfg["data"]["polarization_mode"] = args.polarization

    # Model checkpoint override (CLI is mandatory)
    if args.checkpoint:
        if "model" not in cfg:
            raise KeyError("Missing 'model' section in config")
        cfg["model"]["checkpoint"] = args.checkpoint

    # Store merge configs directly from CLI
    cfg.setdefault("cli", {})
    if args.seasonality_config:
        cfg["cli"]["seasonality_config"] = args.seasonality_config
    if args.no_seasonality_config:
        cfg["cli"]["no_seasonality_config"] = args.no_seasonality_config

    return cfg


# --------------------------------------------------
# Paths
# --------------------------------------------------
# Deleted build_base_output_dir function as per instructions


def build_intermediate_dir(base_out: str) -> str:
    return os.path.join(base_out, "_intermediate")


# --------------------------------------------------
# DL inference (wrapper)
# --------------------------------------------------
def run_dl_inference(cfg: dict, intermediate_dir: str):
    os.makedirs(intermediate_dir, exist_ok=True)

    # Add intermediate_dir to cfg under cli
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("cli", {})
    cfg["cli"]["intermediate_dir"] = intermediate_dir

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
    merge_cfg = cfg.get("cli", {}).get(f"{mode}_config")
    if merge_cfg is None:
        raise ValueError(f"Missing CLI merge config for {mode}.")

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

    # Removed BACKWARD-COMPATIBILITY ALIASES block as per instructions

    # --- Override with CLI ---
    cfg = override_cfg(cfg, args)

    # --------------------------------------------------
    # Inject CLI identifiers for downstream naming (tile_inference.main)
    # --------------------------------------------------
    cfg.setdefault("cli", {})
    cfg["cli"].update({
        "source": args.source,
        "tile": args.tile,
        "year": args.year,
        "area": args.area,
        "type": args.type,
    })

    # --- Build output dirs strictly from CLI ---
    if not all([args.output_base_dir, args.type, args.year, args.area, args.tile, args.source]):
        raise ValueError("All output identifiers must be provided via CLI.")

    base_out = os.path.join(
        args.output_base_dir,
        args.type,
        str(args.year),
        args.area,
        args.tile,
        args.source,
    )
    intermediate_dir = os.path.join(base_out, "_intermediate")

    print("\n[DEBUG] FINAL CONFIG USED FOR DL INFERENCE")
    print(f"  polarization_mode : {cfg['data']['polarization_mode']}")
    feature_dir_debug = cfg.get("cli", {}).get("feature_dir")
    print(f"  feature_dir       : {feature_dir_debug}")
    print(f"  checkpoint        : {cfg['model']['checkpoint']}")
    print(f"  output_base_dir   : {args.output_base_dir}")
    print(f"  resolved intermediate_dir : {intermediate_dir}")

    # --- DL inference ---
    dl_outputs = run_dl_inference(cfg, intermediate_dir)

    # --- Decide modes (CLI MUST override YAML) ---
    run_seas = args.run_seasonality
    run_no_seas = args.run_no_seasonality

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

            # --------------------------------------------------
            # Rename outputs by appending _DL suffix
            # --------------------------------------------------
            new_geotiff_path = geotiff_path.replace(".tif", "_DL.tif")
            new_json_path = json_path.replace(".json", "_DL.json")

            if not os.path.exists(new_geotiff_path):
                os.rename(geotiff_path, new_geotiff_path)
                print(f"[PIPELINE] Renamed TIFF -> {new_geotiff_path}")
            else:
                print(f"[PIPELINE] _DL TIFF already exists, using existing: {new_geotiff_path}")

            if os.path.exists(json_path) and not os.path.exists(new_json_path):
                os.rename(json_path, new_json_path)
                print(f"[PIPELINE] Renamed JSON -> {new_json_path}")
            elif os.path.exists(new_json_path):
                print(f"[PIPELINE] _DL JSON already exists, using existing: {new_json_path}")

            # --------------------------------------------------
            # Rename classified map by appending _DL suffix
            # --------------------------------------------------
            classified_name_orig = tif_name.replace("_posteriors.tif", "_classified.tif")
            classified_path_orig = os.path.join(root, classified_name_orig)

            if os.path.exists(classified_path_orig):
                new_classified_path = classified_path_orig.replace(".tif", "_DL.tif")
                if not os.path.exists(new_classified_path):
                    os.rename(classified_path_orig, new_classified_path)
                    print(f"[PIPELINE] Renamed classified TIFF -> {new_classified_path}")
                else:
                    print(f"[PIPELINE] _DL classified TIFF already exists, using existing: {new_classified_path}")
            else:
                new_classified_path = None

            # Update paths to use renamed files
            geotiff_path = new_geotiff_path
            json_path = new_json_path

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