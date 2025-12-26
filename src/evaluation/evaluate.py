# src/evaluation/evaluate.py
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils.config import load_config
from src.data.dataset import S1Dataset
from src.data.legend import load_legend
from src.evaluation.utils import load_best_model

from src.training.metrics import (
    accuracy_fn,
    f1_macro_fn,
    miou_fn,
)

from sklearn.metrics import confusion_matrix

@torch.inference_mode()
def run():
    # -----------------------------
    # LOAD CONFIGS (AUTO REGION)
    # -----------------------------
    cfg_data = load_config("configs/dataset.yaml")
    legend_cfg = load_config("configs/legend.yaml")
    region = cfg_data["dataset"]["region"]

    base_path = cfg_data["dataset"]["base_path"]
    region_root = f"{base_path}/{region}"

    tile_split = (
        f"{cfg_data['derived']['splits_base_dir']}/"
        f"{region}/"
        f"{cfg_data['derived']['tile_split_file']}"
    )

    # -----------------------------
    # DATASET (VALIDATION ONLY)
    # -----------------------------
    val_dataset = S1Dataset(
        root_s1=f"{region_root}/s1",
        root_gt=f"{region_root}/ground_reference",
        t_len=cfg_data["temporal"]["t_len"],
        legend=load_legend("configs/legend.yaml"),
        out_size=tuple(cfg_data["spatial"]["out_size"]),
        vh_only=cfg_data["spatial"]["vh_only"],
        return_y_long=True,
        patch_size=None,
        stride=None,
        tile_split_path=tile_split,
        split="val",
        augmentation_cfg={"enabled": False},
    )

    loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=1, shuffle=False
    )

    # -----------------------------
    # MODEL
    # -----------------------------
    model, device, _ = load_best_model(region)
    model.eval()

    # -----------------------------
    # METRICS (TILE-LEVEL)
    # -----------------------------
    ignore_index = 0

    oa_list = []
    f1_list = []
    miou_list = []

    y_true_all = []
    y_pred_all = []

    for x, y in tqdm(loader, desc="Validation inference"):
        x = x.to(device)
        y = y.to(device)

        logits = model(x)

        oa_list.append(
            accuracy_fn(logits, y, ignore_index)
        )
        f1_list.append(
            f1_macro_fn(logits, y, ignore_index)
        )
        miou_list.append(
            miou_fn(logits, y, ignore_index)
        )

        preds = torch.argmax(logits, dim=1)
        mask = (y != ignore_index)
        y_true_all.append(y[mask].cpu().numpy())
        y_pred_all.append(preds[mask].cpu().numpy())

    oa = float(np.mean(oa_list))
    f1 = float(np.mean(f1_list))
    miou = float(np.mean(miou_list))

    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)

    # derive number of classes from legend.yaml
    num_classes = len(legend_cfg["classes"])
    labels = list(range(1, num_classes))  # exclude NoData = 0
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print("\n=== Validation metrics (tile-level) ===")
    print(f"Region: {region}")
    print(f"Overall Accuracy: {oa:.4f}")
    print(f"Macro F1:         {f1:.4f}")
    print(f"Mean IoU:         {miou:.4f}")
    print("\nConfusion Matrix (raw counts):")
    print(cm)

    class_id_to_name = {
        c["class_id"]: c["name"]
        for c in legend_cfg["classes"]
    }

    class_names = [class_id_to_name[c] for c in labels]
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Tile-level)")
    plt.show()

if __name__ == "__main__":
    run()