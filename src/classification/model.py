from __future__ import annotations

from typing import Any

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def resolve_timm_model_name(model_name: str) -> str:
    available = set(timm.list_models("convnextv2*"))
    aliases = {
        "convnextv2_tiny.fcmae_ft_in22k_in1k": "convnextv2_tiny",
        "convnextv2_tiny.fcmae": "convnextv2_tiny",
    }
    candidates = []
    if model_name in available:
        return model_name
    if "." in model_name:
        candidates.append(model_name.split(".", 1)[0])
    if model_name in aliases:
        candidates.append(aliases[model_name])
    if model_name == "convnextv2_tiny":
        candidates.extend(["convnextv2_tiny.fcmae_ft_in22k_in1k", "convnextv2_tiny.fcmae", "convnextv2_tiny"])
    for candidate in dict.fromkeys(candidates):
        if candidate in available:
            return candidate
    return model_name


def _get_module(model: nn.Module, module_name: str) -> nn.Module:
    module = model
    for part in module_name.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def _set_module(model: nn.Module, module_name: str, new_module: nn.Module) -> None:
    parts = module_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_module
    else:
        setattr(parent, last, new_module)


def _first_conv_name(model: nn.Module) -> str:
    for module_name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            return module_name
    raise RuntimeError("Could not find a Conv2d stem to adapt.")


def adapt_first_conv_for_four_channels(model: nn.Module, init_mode: str = "mean") -> nn.Module:
    """Adapt a pretrained 3-channel stem to four channels using mean RGB weights."""
    conv_name = _first_conv_name(model)
    old_conv = _get_module(model, conv_name)
    if not isinstance(old_conv, nn.Conv2d):
        raise TypeError(f"Expected Conv2d at {conv_name}, got {type(old_conv)}.")
    if old_conv.in_channels != 3:
        raise ValueError(f"Expected 3 input channels before adaptation, got {old_conv.in_channels}.")
    new_conv = nn.Conv2d(
        in_channels=4,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=old_conv.bias is not None,
        padding_mode=old_conv.padding_mode,
    )
    with torch.no_grad():
        new_conv.weight[:, :3] = old_conv.weight
        if init_mode == "mean":
            new_conv.weight[:, 3:4] = old_conv.weight.mean(dim=1, keepdim=True)
        elif init_mode == "zeros":
            new_conv.weight[:, 3:4] = 0.0
        else:
            raise ValueError(f"Unsupported init_mode={init_mode}.")
        if old_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    _set_module(model, conv_name, new_conv)
    return model


class ProjectionHead(nn.Module):
    """SupCon projection head: Linear, GELU, Dropout, Linear."""

    def __init__(self, feature_dim: int, hidden_dim: int = 512, embedding_dim: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(feature_dim, hidden_dim), nn.GELU()]
        if dropout > 0:
            layers.append(nn.Dropout(p=dropout))
        layers.append(nn.Linear(hidden_dim, embedding_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class ConvNeXtV2Classifier(nn.Module):
    """ConvNeXtV2 classifier with optional SupCon projection head."""

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_classes: int,
        classifier_dropout: float = 0.3,
        with_projection: bool = False,
        projection_hidden_dim: int = 512,
        embedding_dim: int = 128,
        projection_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_dim = int(feature_dim)
        layers: list[nn.Module] = []
        if classifier_dropout > 0:
            layers.append(nn.Dropout(p=classifier_dropout))
        layers.append(nn.Linear(self.feature_dim, int(num_classes)))
        self.classifier = nn.Sequential(*layers)
        self.projection_head = (
            ProjectionHead(self.feature_dim, projection_hidden_dim, embedding_dim, projection_dropout)
            if with_projection
            else None
        )

    def extract_features(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.backbone(inputs)
        if isinstance(features, (tuple, list)):
            features = features[-1]
        if features.ndim == 4:
            features = F.adaptive_avg_pool2d(features, output_size=1).flatten(1)
        elif features.ndim > 2:
            features = torch.flatten(features, start_dim=1)
        return features

    def forward(self, inputs: torch.Tensor, return_embedding: bool = False, return_features: bool = False):
        features = self.extract_features(inputs)
        logits = self.classifier(features)
        if not return_embedding and not return_features:
            return logits
        payload: dict[str, torch.Tensor] = {"logits": logits}
        if return_embedding:
            if self.projection_head is None:
                raise RuntimeError("Projection head is not enabled for this model.")
            payload["embedding"] = F.normalize(self.projection_head(features), p=2, dim=1)
        if return_features:
            payload["features"] = features
        return payload


def build_classifier(config: dict[str, Any], num_classes: int, in_channels: int, with_projection: bool = False) -> nn.Module:
    model_cfg = config.get("model", {})
    model_name = resolve_timm_model_name(str(model_cfg.get("name", "convnextv2_tiny")))
    if "convnextv2_tiny" not in model_name:
        raise ValueError("Classification model must be ConvNeXtV2-Tiny.")
    pretrained = bool(model_cfg.get("pretrained", True))
    drop_path_rate = float(model_cfg.get("drop_path_rate", 0.2))
    if int(in_channels) == 4:
        backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, in_chans=3, drop_path_rate=drop_path_rate)
        backbone = adapt_first_conv_for_four_channels(backbone, init_mode=str(model_cfg.get("four_channel_init", "mean")))
    else:
        backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, in_chans=3, drop_path_rate=drop_path_rate)
    feature_dim = int(getattr(backbone, "num_features", 0))
    if feature_dim <= 0:
        raise RuntimeError("Could not infer ConvNeXtV2 feature dimension from timm backbone.")
    return ConvNeXtV2Classifier(
        backbone=backbone,
        feature_dim=feature_dim,
        num_classes=num_classes,
        classifier_dropout=float(model_cfg.get("classifier_dropout", 0.3)),
        with_projection=with_projection,
        projection_hidden_dim=int(model_cfg.get("projection_hidden_dim", 512)),
        embedding_dim=int(model_cfg.get("embedding_dim", 128)),
        projection_dropout=float(model_cfg.get("projection_dropout", 0.3)),
    )

