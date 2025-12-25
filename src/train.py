# src/train.py

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
import os

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.utils.config import load_config
from src.data.dataset import S1Dataset
from src.data.ram_builder import build_patch_dataset_in_ram
from src.data.legend import load_legend
from src.training.trainer import train

# --------------------------------------------------
# Device selection (CUDA > MPS > CPU)
# --------------------------------------------------
def get_device(cfg):
    if cfg["device"]["prefer_cuda"] and torch.cuda.is_available():
        return torch.device("cuda")
    if cfg["device"]["prefer_mps"] and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():

    # --------------------------------------------------
    # LOAD CONFIGS
    # --------------------------------------------------
    dataset_cfg = load_config("configs/dataset.yaml")
    train_cfg = load_config("configs/training.yaml")
    legend = load_legend("configs/legend.yaml")

    # --------------------------------------------------
    # Reproducibility
    # --------------------------------------------------
    seed = train_cfg["seed"]
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # --------------------------------------------------
    # Device
    # --------------------------------------------------
    device = get_device(train_cfg)
    print(f"\nUsing device: {device}")

    # --------------------------------------------------
    # DATASET 
    # --------------------------------------------------
    base_path = dataset_cfg["dataset"]["base_path"]
    region = dataset_cfg["dataset"]["region"]

    region_root = os.path.join(base_path, region)
    root_s1 = os.path.join(region_root, "s1")
    root_gt = os.path.join(region_root, "ground_reference")

    scene_dataset = S1Dataset(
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

    X, y = build_patch_dataset_in_ram(scene_dataset)
    print(f"Total patches in RAM: {X.shape[0]}")

    # --------------------------------------------------
    # TRAIN / VAL SPLIT
    # --------------------------------------------------
    test_size = dataset_cfg["split"]["val_fraction"]
    random_state = dataset_cfg["split"]["random_state"]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )

    # --------------------------------------------------
    # DATALOADERS
    # --------------------------------------------------
    batch_size = dataset_cfg["dataloader"]["batch_size"]
    num_workers = dataset_cfg["dataloader"]["num_workers"]

    trainloader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    valloader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    # --------------------------------------------------
    # MODEL
    # --------------------------------------------------
    from monai.networks.nets import SwinUNETR

    model = SwinUNETR(
        img_size = dataset_cfg['patching']['patch_size'][0],
        in_channels=dataset_cfg["temporal"]["t_len"],
        out_channels=legend.num_classes,
        feature_size=48,
        spatial_dims=2,
    ).to(device)

    print("\nModel instantiated.")

    # --------------------------------------------------
    # LOSS
    # --------------------------------------------------
    loss_fn = nn.CrossEntropyLoss(
        ignore_index=train_cfg["loss"]["ignore_index"]
    )

    # --------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------
    optimizer = Adam(
        model.parameters(),
        lr=train_cfg["optimizer"]["learning_rate"],
        weight_decay=train_cfg["optimizer"]["weight_decay"],
    )

    # --------------------------------------------------
    # SCHEDULER (optional)
    # --------------------------------------------------
    scheduler = None
    if train_cfg["scheduler"]["enabled"]:
        scheduler = StepLR(
            optimizer,
            step_size=train_cfg["scheduler"]["step_size"],
            gamma=train_cfg["scheduler"]["gamma"],
        )

    # --------------------------------------------------
    # TRAIN
    # --------------------------------------------------
    results = train(
        model=model,
        trainloader=trainloader,
        valloader=valloader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        scheduler=scheduler,
        device=device,
        cfg_train=train_cfg,
    )

    print("\nTraining completed.")
    return results


if __name__ == "__main__":
    main()