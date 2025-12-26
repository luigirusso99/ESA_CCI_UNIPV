# src/evaluation/utils.py
import torch
import os
from pathlib import Path
from src.models.swin_unetr import SwinUNETR
from src.data.legend import load_legend
from src.utils.config import load_config


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_best_model(region: str):
    cfg_train = load_config("configs/training.yaml")
    cfg_data = load_config("configs/dataset.yaml")
    legend = load_legend("configs/legend.yaml")

    monitor = cfg_train["training"]["monitor"].replace("val_", "")
    ckpt_name = f"best_model_val_{monitor}.pt"

    ckpt_path = Path(
        cfg_train["checkpoint"]["base_dir"]
    ) / region / ckpt_name

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = get_device()

    model = SwinUNETR(
        img_size=tuple(cfg_data["spatial"]["out_size"]),
        in_channels=cfg_data["temporal"]["t_len"],
        out_channels=legend.num_classes,
        feature_size=48,
        spatial_dims=2,
    )

    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.to(device)
    model.eval()

    return model, device, legend