from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_target_focal_loss_vector(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    smoothing: float = 0.05,
    alpha: torch.Tensor | list[float] | None = None,
) -> torch.Tensor:
    """Focal loss with label smoothing."""
    targets = targets.long()
    num_classes = logits.shape[1]
    off_value = float(smoothing) / float(num_classes - 1)
    target_probs = torch.full_like(logits, off_value)
    target_probs.scatter_(1, targets.unsqueeze(1), 1.0 - float(smoothing))
    log_probs = F.log_softmax(logits, dim=1)
    probs = log_probs.exp()
    focal_factor = (1.0 - probs).clamp(min=0.0, max=1.0).pow(float(gamma))
    loss = -(target_probs * focal_factor * log_probs)
    if alpha is not None:
        alpha_tensor = alpha if isinstance(alpha, torch.Tensor) else torch.tensor(alpha, dtype=torch.float32)
        alpha_tensor = alpha_tensor.to(logits.device)
        if alpha_tensor.numel() != num_classes:
            raise ValueError(f"alpha must have {num_classes} entries.")
        loss = loss * alpha_tensor.view(1, num_classes)
    return loss.sum(dim=1)


class SoftTargetFocalLoss(nn.Module):
    """Mean focal loss with smoothed class targets."""

    def __init__(self, gamma: float = 2.0, smoothing: float = 0.05, alpha: list[float] | None = None, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be 'mean', 'sum', or 'none'.")
        self.gamma = float(gamma)
        self.smoothing = float(smoothing)
        self.reduction = reduction
        self.register_buffer("alpha", None if alpha is None else torch.tensor(alpha, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = soft_target_focal_loss_vector(logits, targets, self.gamma, self.smoothing, self.alpha)
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class SupConLoss(nn.Module):
    """Supervised contrastive loss for two augmented views."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError(f"SupConLoss expects [batch, views, dim], got {tuple(features.shape)}.")
        device = features.device
        batch_size, view_count, _ = features.shape
        labels = labels.contiguous().view(-1, 1)
        if labels.shape[0] != batch_size:
            raise ValueError("labels length must match SupCon batch size.")
        mask = torch.eq(labels, labels.T).float().to(device)
        contrast_features = torch.cat(torch.unbind(features, dim=1), dim=0)
        logits = torch.matmul(contrast_features, contrast_features.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        mask = mask.repeat(view_count, view_count)
        logits_mask = torch.ones_like(mask)
        logits_mask.scatter_(1, torch.arange(batch_size * view_count, device=device).view(-1, 1), 0)
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
        positive_count = mask.sum(dim=1).clamp_min(1.0)
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / positive_count
        return -mean_log_prob_pos.mean()


def build_classification_loss(config: dict) -> nn.Module:
    loss_cfg = config.get("loss", {})
    loss_name = str(loss_cfg.get("name", "focal"))
    if loss_name not in {"focal", "focal_supcon"}:
        raise ValueError("loss.name must be 'focal' or 'focal_supcon'.")
    return SoftTargetFocalLoss(
        gamma=float(loss_cfg.get("focal_gamma", 2.0)),
        smoothing=float(loss_cfg.get("label_smoothing", 0.05)),
        alpha=loss_cfg.get("focal_alpha"),
        reduction="mean",
    )

