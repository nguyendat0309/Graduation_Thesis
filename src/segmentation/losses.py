from __future__ import annotations

import torch
import torch.nn as nn


class DiceBCELoss(nn.Module):
    """BCEWithLogits plus soft Dice loss."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = float(smooth)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits).view(-1)
        target_flat = targets.view(-1)
        intersection = (probs * target_flat).sum()
        dice = 1.0 - (2.0 * intersection + self.smooth) / (probs.sum() + target_flat.sum() + self.smooth)
        return dice + bce

