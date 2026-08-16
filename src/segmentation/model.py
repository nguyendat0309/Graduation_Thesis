from __future__ import annotations

from typing import Any

import segmentation_models_pytorch as smp
import torch.nn as nn


def build_unetpp_effb0(config: dict[str, Any]) -> nn.Module:
    """Build U-Net++ with an EfficientNet-B0 encoder."""
    model_cfg = config.get("model", config)
    architecture = str(model_cfg.get("architecture", "UnetPlusPlus"))
    encoder = str(model_cfg.get("encoder", "efficientnet-b0"))
    in_channels = int(model_cfg.get("in_channels", 3))
    classes = int(model_cfg.get("classes", 1))
    if architecture != "UnetPlusPlus" or encoder != "efficientnet-b0" or in_channels != 3 or classes != 1:
        raise ValueError("Segmentation model must be U-Net++ with EfficientNet-B0 encoder, 3 input channels, and 1 output channel.")
    return smp.UnetPlusPlus(
        encoder_name=encoder,
        encoder_weights=model_cfg.get("encoder_weights", "imagenet"),
        in_channels=in_channels,
        classes=classes,
    )

