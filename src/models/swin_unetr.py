# src/models/swin_unetr.py

import torch

try:
    from monai.networks.nets import SwinUNETR
except ImportError as e:
    raise ImportError(
        "MONAI is not installed. "
        "Please install it with: pip install monai"
    ) from e


def build_swin_unetr(
    img_size,
    in_channels,
    out_channels,
    feature_size=48,
    spatial_dims=2,
    device=None,
):
    model = SwinUNETR(
        img_size=img_size,
        in_channels=in_channels,
        out_channels=out_channels,
        feature_size=feature_size,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        dropout_path_rate=0.0,
        use_checkpoint=True,
        spatial_dims=spatial_dims,
    )

    if device is not None:
        model = model.to(device)

    return model