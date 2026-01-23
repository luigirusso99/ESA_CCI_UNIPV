# src/tile_inference/config.py
import yaml
from pathlib import Path


# --------------------------------------------------
# Output paths builder (new structured output block)
# --------------------------------------------------
def build_output_paths(cfg: dict):
    out = cfg["output"]
    ids = out["identifiers"]

    base = (
        Path(out["base_dir"])
        / ids["type"]
        / str(ids["year"])
        / ids["area"]
        / ids["tile"]
        / ids["source"]
    )

    base.mkdir(parents=True, exist_ok=True)

    source = ids["source"]
    tile = ids["tile"]
    year = ids["year"]

    filenames = {
        "classified_tif": f"{source}_{tile}_{year}_classified.tif",
        "posteriors_tif": f"{source}_{tile}_{year}_posteriors.tif",
        "posteriors_json": f"{source}_{tile}_{year}_posteriors.json",
    }

    return base, filenames


# --------------------------------------------------
# Config loader (harmonized with new inference.yaml)
# --------------------------------------------------
def load_inference_config(path: str) -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    # --------------------------------------------------
    # DATA / POLARIZATION
    # --------------------------------------------------
    data = cfg["data"]

    mode = data["polarization_mode"]  # VH | VV | VH_VV
    pol_map = data["pol_map"]
    band_mapping = data["band_mapping"]

    if mode not in band_mapping:
        raise KeyError(f"Invalid polarization_mode '{mode}'")

    # Polarizations used in this mode (e.g. ["VH","VV"])
    pols = band_mapping[mode]

    # Convert to band indices (0-based)
    band_ids = [pol_map[p] for p in pols]

    n_features = int(data["n_features"])
    n_channels = n_features * len(band_ids)

    # --------------------------------------------------
    # MODEL
    # --------------------------------------------------
    model = cfg["model"]

    expected = int(model["expected_channels"][mode])
    if expected != n_channels:
        raise ValueError(
            f"Channel mismatch for mode '{mode}': "
            f"expected {expected}, got {n_channels}"
        )

    # Select checkpoint for this polarization
    model["checkpoint"] = model["checkpoints"][mode]

    # --------------------------------------------------
    # PATCHING SANITY CHECKS
    # --------------------------------------------------
    patching = cfg["patching"]
    ps = int(patching["patch_size"])
    st = int(patching["stride"])

    if ps % 32 != 0:
        raise ValueError("patch_size must be divisible by 32 (SwinUNETR constraint).")
    if st <= 0 or st > ps:
        raise ValueError("stride must be in (0, patch_size].")

    # --------------------------------------------------
    # Inject derived + backward-compatible fields
    # --------------------------------------------------
    cfg["polarization_mode"] = mode
    cfg["pol_map"] = pol_map
    cfg["band_mapping"] = band_mapping
    cfg["n_features"] = n_features
    cfg["bands"] = band_ids
    cfg["n_channels"] = n_channels

    cfg["tile"] = data["tile"]
    cfg["normalization"] = cfg["preprocessing"]["normalization"]

    # Legacy flat output view (used by existing code paths)
    cfg["output_legacy"] = {
        "base_dir": cfg["output"]["base_dir"],
        "type": cfg["output"]["identifiers"]["type"],
        "year": cfg["output"]["identifiers"]["year"],
        "area": cfg["output"]["identifiers"]["area"],
        "tile": cfg["output"]["identifiers"]["tile"],
        "source": cfg["output"]["identifiers"]["source"],
    }

    # ALSO expose flat output fields for legacy code (e.g. main.py)
    cfg["output"]["type"] = cfg["output"]["identifiers"]["type"]
    cfg["output"]["year"] = cfg["output"]["identifiers"]["year"]
    cfg["output"]["area"] = cfg["output"]["identifiers"]["area"]
    cfg["output"]["tile"] = cfg["output"]["identifiers"]["tile"]
    cfg["output"]["source"] = cfg["output"]["identifiers"]["source"]

    return cfg