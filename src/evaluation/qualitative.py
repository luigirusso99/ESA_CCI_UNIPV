# src/evaluation/qualitative.py
import torch
import random
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

from src.data.dataset import S1Dataset
from src.utils.config import load_config
from src.data.legend import load_legend
from src.evaluation.utils import load_best_model
from src.evaluation.palettes import apply_palette


import matplotlib.patches as mpatches
import numpy as np

def run(seed: int = 42):
    cfg_data = load_config("configs/dataset.yaml")
    region = cfg_data["dataset"]["region"]
    out_dir = Path("src/evaluation") /"outputs" / "qualitative" / region
    out_dir.mkdir(parents=True, exist_ok=True)
    legend = load_legend("configs/legend.yaml")

    base_path = cfg_data["dataset"]["base_path"]
    region_root = Path(base_path) / region

    tile_split = Path(
        cfg_data["derived"]["splits_base_dir"]
    ) / region / cfg_data["derived"]["tile_split_file"]

    dataset = S1Dataset(
        root_s1=region_root / "s1",
        root_gt=region_root / "ground_reference",
        t_len=cfg_data["temporal"]["t_len"],
        legend=legend,
        out_size=tuple(cfg_data["spatial"]["out_size"]),
        vh_only=cfg_data["spatial"]["vh_only"],
        return_y_long=True,
        patch_size=None,
        stride=None,
        tile_split_path=tile_split,
        split="val",
        augmentation_cfg={"enabled": False},
    )

    model, device, _ = load_best_model(region)

    random.seed(seed)

    # ---- Build class_id -> name mapping from legend.yaml (robust) ----
    class_id_to_name = {}
    for entry in load_config("configs/legend.yaml")["classes"]:
        class_id_to_name[entry["class_id"]] = entry["name"]

    # For each tile in the validation set, plot GT and Prediction
    with torch.no_grad():
        for idx in range(len(dataset)):
            x, y = dataset[idx]
            # x: (T, H, W)
            x_np = x.numpy()
            sar_mean = x_np.mean(axis=0)  # (H, W)
            x = x.unsqueeze(0).to(device)
            y_np = y.cpu().numpy()
            logits = model(x)
            pred = torch.argmax(logits, dim=1).cpu().numpy()[0]

            gt_rgb = apply_palette(y_np)
            pred_rgb = apply_palette(pred)

            # Normalize SAR mean for visualization
            sar_vis = sar_mean.copy()
            sar_vis = (sar_vis - sar_vis.min()) / (sar_vis.max() - sar_vis.min() + 1e-6)

            # Determine which class_ids are present in GT or Prediction
            gt_classes = set(np.unique(y_np))
            pred_classes = set(np.unique(pred))
            present_class_ids = sorted(gt_classes.union(pred_classes))

            # Build legend class list directly from present class_ids
            legend_class_ids = present_class_ids

            # Build legend handles (ordered by class_id)
            legend_handles = [
                mpatches.Patch(
                    color=np.array(apply_palette(np.array([[cid]]))[0, 0] / 255.0),
                    label=class_id_to_name.get(cid, f"class_{cid}")
                )
                for cid in legend_class_ids
            ]

            fig, axes = plt.subplots(1, 3, figsize=(9, 3))

            # --- SAR mean ---
            axes[0].imshow(sar_vis, cmap="gray")
            axes[0].set_title("SAR")
            axes[0].axis("off")

            # --- Prediction ---
            axes[1].imshow(pred_rgb)
            axes[1].set_title("Prediction")
            axes[1].axis("off")

            # --- MOLCA (GT) ---
            axes[2].imshow(gt_rgb)
            axes[2].set_title("MOLCA (GT)")
            axes[2].axis("off")

            # Shared legend
            fig.legend(
                handles=legend_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.05),
                ncol=min(len(legend_handles), 5),
                frameon=False,
                fontsize="small"
            )

            plt.tight_layout()
            plt.subplots_adjust(bottom=0.25)

            # Save figure instead of showing
            out_path = out_dir / f"val_tile_{idx:03d}.png"
            plt.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)


if __name__ == "__main__":
    run()