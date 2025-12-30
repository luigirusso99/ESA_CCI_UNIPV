# src/infer.py

import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import rasterio
import cv2

from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix

from src.utils.config import load_config
from src.data.dataset import S1Dataset
from src.data.legend import load_legend
from src.models.swin_unetr import build_swin_unetr


# --------------------------------------------------
# Device selection
# --------------------------------------------------
def get_device(cfg):
    if cfg["device"]["prefer_cuda"] and torch.cuda.is_available():
        return torch.device("cuda")
    if cfg["device"]["prefer_mps"] and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------
# Dataset
# --------------------------------------------------
def build_dataset(cfg, legend, region):
    base_path = cfg["dataset"]["base_path"]
    region_root = os.path.join(base_path, region)

    return S1Dataset(
        root_s1=os.path.join(region_root, "s1"),
        root_gt=os.path.join(region_root, "ground_reference"),
        t_len=cfg["temporal"]["t_len"],
        legend=legend,
        out_size=tuple(cfg["spatial"]["out_size"]),
        vh_only=cfg["spatial"]["vh_only"],
        return_y_long=False,
        patch_size=None,
        stride=None,
        augmentation_cfg={"enabled": False},
    )


# --------------------------------------------------
# Model
# --------------------------------------------------
def build_model(train_cfg, dataset_cfg, legend, device):
    in_channels = dataset_cfg["temporal"]["t_len"]

    model = build_swin_unetr(
        img_size=tuple(dataset_cfg["spatial"]["out_size"]),
        in_channels=in_channels,
        out_channels=legend.num_classes,
        feature_size=48,
        spatial_dims=2,
        device=device,
    )

    return model


def load_checkpoint(model, train_cfg, region, device):
    ckpt_cfg = train_cfg["checkpoint"]

    ckpt_path = os.path.join(
        ckpt_cfg["base_dir"],
        region,
        ckpt_cfg["best_filename"],
    )

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    return model

# --------------------------------------------------
# Utilities
# --------------------------------------------------
def mask_ignore(gt: np.ndarray, ignore_ids):
    """
    gt: numpy array (H, W)
    ignore_ids: list of class ids to ignore
    """
    mask = np.zeros_like(gt, dtype=bool)
    for cid in ignore_ids:
        mask |= (gt == cid)
    return mask


def compute_metrics(pred: np.ndarray, gt: np.ndarray, ignore_ids):
    # Masking driven ONLY by ground truth and ignore_ids
    ignore_mask = mask_ignore(gt, ignore_ids)
    valid = ~ignore_mask

    if valid.sum() == 0:
        return {"OA": 0.0, "F1_macro": 0.0, "Kappa": 0.0}

    pred_v = pred[valid].flatten()
    gt_v = gt[valid].flatten()

    cm = confusion_matrix(gt_v, pred_v)
    oa = np.trace(cm) / np.sum(cm)

    f1s = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else (2 * tp) / denom)

    pe = np.sum(cm.sum(0) * cm.sum(1)) / (np.sum(cm) ** 2)
    kappa = (oa - pe) / (1 - pe + 1e-8)

    return {
        "OA": float(oa),
        "F1_macro": float(np.mean(f1s)),
        "Kappa": float(kappa),
    }


def save_like_gt(arr, gt_path, out_path, dtype):
    with rasterio.open(gt_path) as src:
        meta = src.meta.copy()

    resized = cv2.resize(
        arr.astype(dtype),
        (meta["width"], meta["height"]),
        interpolation=cv2.INTER_NEAREST,
    )

    meta.update(count=1, dtype=dtype)

    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(resized, 1)


def save_probs_like_gt(probs, gt_path, out_path):
    with rasterio.open(gt_path) as src:
        meta = src.meta.copy()

    C, H, W = probs.shape
    out = np.zeros((C, meta["height"], meta["width"]), dtype=np.float32)

    for c in range(C):
        out[c] = cv2.resize(
            probs[c],
            (meta["width"], meta["height"]),
            interpolation=cv2.INTER_NEAREST,
        )

    meta.update(count=C, dtype="float32")

    with rasterio.open(out_path, "w", **meta) as dst:
        for c in range(C):
            dst.write(out[c], c + 1)


# --------------------------------------------------
# Colormap
# --------------------------------------------------
ESA_CCI_COLORS = {
    0: (0, 0, 0),
    1: (0, 100, 0),
    2: (85, 107, 47),
    3: (124, 252, 0),
    4: (255, 255, 0),
    5: (0, 255, 255),
    6: (154, 205, 50),
    7: (210, 180, 140),
    8: (220, 20, 60),
    9: (0, 0, 255),
    10: (240, 248, 255),
}


def colorize(mask):
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for k, v in ESA_CCI_COLORS.items():
        rgb[mask == k] = v
    return rgb


# --------------------------------------------------
# MAIN
# --------------------------------------------------
def main():

    dataset_cfg = load_config("configs/dataset.yaml")
    train_cfg = load_config("configs/training.yaml")
    legend = load_legend("configs/legend.yaml")

    regions = dataset_cfg["dataset"]["regions"]
    ignore_ids = train_cfg["loss"]["ignore_class_ids"]

    device = get_device(train_cfg)
    print(f"Using device: {device}")

    for region in regions:
        print(f"[INFERENCE] {region}")

        dataset = build_dataset(dataset_cfg, legend, region)
        if len(dataset) == 0:
            print(f"[WARNING] Dataset for region {region} is empty. Skipping.")
            continue

        loader = DataLoader(dataset, batch_size=1, shuffle=False)

        model = build_model(train_cfg, dataset_cfg, legend, device)
        model = load_checkpoint(model, train_cfg, region, device)

        out_dir = os.path.join("src/outputs/inference", region)
        tif_dir = os.path.join(out_dir, "tif")
        plots_dir = os.path.join(out_dir, "plots")

        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(tif_dir, exist_ok=True)
        os.makedirs(plots_dir, exist_ok=True)

        metrics_all = []

        with torch.inference_mode():
            for i, (X, y) in enumerate(loader):
                X = X.to(device)
                y = y.squeeze().long()

                logits = model(X)
                probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
                pred = torch.argmax(logits, dim=1).squeeze().cpu()

                # Metrics: mask all ignored classes from GT
                # Visualization: mask only water GT pixels in prediction
                WATER_ID = 9
                pred_vis = pred.clone()
                pred_vis[y == WATER_ID] = 0

                metrics_all.append(
                    compute_metrics(pred.numpy(), y.numpy(), ignore_ids)
                )

                fig, ax = plt.subplots(1, 3, figsize=(12, 4))
                ax[0].imshow(X.squeeze().mean(0).cpu(), cmap="gray")
                ax[1].imshow(colorize(pred_vis.numpy()))
                ax[2].imshow(colorize(y.numpy()))
                for a in ax:
                    a.axis("off")

                plt.savefig(os.path.join(plots_dir, f"tile_{i:04d}.png"), dpi=200, bbox_inches="tight")
                plt.close()

                base = os.path.splitext(os.path.basename(dataset.gt_paths[i]))[0]

                save_like_gt(pred.numpy(), dataset.gt_paths[i],
                             os.path.join(tif_dir, f"{base}_pred.tif"), "uint8")
                save_like_gt(y.numpy(), dataset.gt_paths[i],
                             os.path.join(tif_dir, f"{base}_gt.tif"), "uint8")
                save_probs_like_gt(probs, dataset.gt_paths[i],
                                   os.path.join(tif_dir, f"{base}_probs.tif"))

        if len(metrics_all) == 0:
            print(f"[WARNING] No metrics computed for region {region}, skipping metrics.json write.")
        else:
            metrics_mean = {
                k: float(np.mean([m[k] for m in metrics_all]))
                for k in metrics_all[0]
            }

            with open(os.path.join(out_dir, "metrics.json"), "w") as f:
                json.dump(metrics_mean, f, indent=2)

        print(f"[DONE] {region}")


if __name__ == "__main__":
    main()