# src/evaluation/palettes.py
import numpy as np

ESA_CCI_PALETTE = {
    0: (0, 0, 0),          # No data
    1: (0, 100, 0),        # Forest
    2: (189, 183, 107),    # Shrubland
    3: (124, 252, 0),      # Grassland
    4: (255, 255, 0),      # Cropland
    5: (0, 128, 128),      # Wetland
    6: (128, 128, 128),    # Lichens & mosses
    7: (210, 180, 140),    # Bareland
    8: (220, 20, 60),      # Built-up
    9: (0, 0, 255),        # Water
    10: (240, 248, 255),   # Permanent ice & snow
}


def apply_palette(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for k, v in ESA_CCI_PALETTE.items():
        rgb[mask == k] = v
    return rgb