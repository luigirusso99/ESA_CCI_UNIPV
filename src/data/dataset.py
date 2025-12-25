# src/data/dataset.py
import numpy as np
import torch
from torch.utils.data import Dataset
from src.data.indexing import build_pairs
from src.data.preprocessing import nan_to_zero, resize_nearest, remap_mask_values
from src.utils.raster_io import read_raster
from src.utils.normalization import norm_s1_values  
from src.data.legend import load_legend, Legend
from src.data.patching import patch_tensors
from typing import Tuple

class S1Dataset(Dataset):
    def __init__(
        self,
        root_s1: str,
        root_gt: str,
        t_len: int,
        legend: Legend,
        out_size: Tuple[int, int] = (512, 512),
        vh_only: bool = True,
        return_y_long: bool = False,
        patch_size: Tuple[int, int] = None,
        stride: int = None,
    ):
        self.pairs = build_pairs(root_s1, root_gt, t_len)
        self.t_len = t_len
        self.legend = legend
        self.out_size = out_size
        self.vh_only = vh_only
        self.return_y_long = return_y_long
        self.patch_size = patch_size
        self.stride = stride

    def __len__(self):
        return len(self.pairs)

    def _read_gt(self, path: str) -> np.ndarray:
        gt, _ = read_raster(path)         # (C,H,W) o (H,W) a seconda della tua read_raster
        if gt.ndim == 3:
            gt = gt[0]                    # se è (1,H,W) prendiamo la banda 0
        gt = resize_nearest(gt, self.out_size)
        gt = nan_to_zero(gt)
        gt = remap_mask_values(gt, self.legend.raw_to_class)
        return gt

    def _read_s1_series(self, paths) -> np.ndarray:
        series = []
        for p in paths:
            s1, _ = read_raster(p)    
            if s1.ndim == 3:
                # utilizing VH pol.
                s1_band = s1[0]
            else:
                s1_band = s1

            s1_band = norm_s1_values(s1_band)
            s1_band = resize_nearest(s1_band, self.out_size)
            s1_band = nan_to_zero(s1_band)
            series.append(s1_band)

        # (T, H, W)
        return np.stack(series, axis=0)

    def __getitem__(self, idx):
        gt_path, s1_paths = self.pairs[idx]

        x = self._read_s1_series(s1_paths)           # (T,H,W)
        y = self._read_gt(gt_path)                   # (H,W)

        x_t = torch.from_numpy(x).to(torch.float32)  # (T,H,W)

        if self.return_y_long:
            y_t = torch.from_numpy(y).to(torch.long)         # (H,W)
        else:
            y_t = torch.from_numpy(y).to(torch.float32).unsqueeze(0)  # (1,H,W)

        if self.patch_size is not None and self.stride is not None:
            # Add batch dimension
            x_t = x_t.unsqueeze(0)  # (1, T, H, W)
            if self.return_y_long:
                y_t = y_t.unsqueeze(0)  # (1, H, W)
            else:
                y_t = y_t.unsqueeze(0)  # (1, 1, H, W)

            # Patch x_t: input shape (B, T, H, W)
            x_patched = patch_tensors(x_t, self.patch_size, self.stride)  # (B*P, T, ph, pw)

            # Patch y_t: input shape (B, C, H, W) or (B, H, W)
            y_patched = patch_tensors(y_t, self.patch_size, self.stride)  # (B*P, C, ph, pw) or (B*P, ph, pw)

            return x_patched, y_patched

        return x_t, y_t

if __name__ == "__main__":
    from src.utils.plotting import plot_samples
    from src.utils.config import load_config

    import os

    # ---- LOAD CONFIGS ----
    dataset_cfg = load_config("configs/dataset.yaml")
    legend = load_legend("configs/legend.yaml")

    # ---- DATASET ----
    base_path = dataset_cfg["dataset"]["base_path"]
    region = dataset_cfg["dataset"]["region"]

    region_root = os.path.join(base_path, region)
    root_s1 = os.path.join(region_root, "s1")
    root_gt = os.path.join(region_root, "ground_reference")

    dataset = S1Dataset(
        root_s1=root_s1,
        root_gt=root_gt,
        t_len=dataset_cfg["temporal"]["t_len"],
        legend=legend,
        out_size=tuple(dataset_cfg["spatial"]["out_size"]),
        vh_only=dataset_cfg["spatial"]["vh_only"],
        return_y_long=dataset_cfg["spatial"]["return_y_long"],
        patch_size=tuple(dataset_cfg["patching"]["patch_size"])
            if dataset_cfg["patching"]["enabled"] else None,
        stride=dataset_cfg["patching"]["stride"]
            if dataset_cfg["patching"]["enabled"] else None,
    )

    print(f"\nScene-level dataset length: {len(dataset)}")

    # ---- SINGLE SAMPLE CHECK ----
    x, y = dataset[0]
    print("\nSingle scene sample:")
    print("  X shape:", x.shape, x.dtype)
    print("  Y shape:", y.shape, y.dtype)

    # ---- VISUAL SANITY CHECK (RANDOM SAMPLE SUBSET) ----
    print("\nPlotting random samples...")
    plot_samples(
        dataset,
        num_samples=dataset_cfg.get("sanity_check", {}).get("num_samples", 10),
        seed=dataset_cfg.get("sanity_check", {}).get("seed", 42),
    )