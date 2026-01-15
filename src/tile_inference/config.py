# src/tile_inference/config.py
import yaml
from pathlib import Path

def build_output_paths(cfg: dict):
    out = cfg["output"]

    base = Path(out["base_dir"]) / \
           out["type"] / \
           str(out["year"]) / \
           out["area"] / \
           out["tile"] / \
           out["source"]

    base.mkdir(parents=True, exist_ok=True)

    source = out["source"]
    tile = out["tile"]
    year = out["year"]

    filenames = {
        "classified_tif": f"{source}_{tile}_{year}_classified.tif",
        "posteriors_tif": f"{source}_{tile}_{year}_posteriors.tif",
        "posteriors_json": f"{source}_{tile}_{year}_posteriors.json",
    }

    return base, filenames

def load_inference_config(path: str) -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    mode = cfg["polarization_mode"]

    # pols used in this mode, e.g. ["VH","VV"]
    pols = cfg["band_mapping"][mode]

    # convert to band indices (0-based)
    pol_map = cfg["pol_map"]
    band_ids = [pol_map[p] for p in pols]

    # channels sanity check
    n_features = int(cfg["n_features"])
    expected = int(cfg["model"]["expected_channels"][mode])
    actual = n_features * len(band_ids)
    if expected != actual:
        raise ValueError(f"Channel mismatch: expected {expected}, got {actual}")

    # checkpoint selection
    cfg["model"]["checkpoint"] = cfg["model"]["checkpoints"][mode]
    cfg["bands"] = band_ids
    cfg["n_channels"] = actual

    # patching
    ps = int(cfg["patching"]["patch_size"])
    st = int(cfg["patching"]["stride"])
    if ps % 32 != 0:
        raise ValueError("patch_size must be divisible by 32 for SwinUNETR.")
    if st <= 0 or st > ps:
        raise ValueError("stride must be in (0, patch_size].")

    return cfg