from __future__ import annotations

from collections import OrderedDict

import torch


class SegmentationMetricAccumulator:
    """Accumulate binary segmentation counts and compute Dice/IoU metrics."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = float(threshold)
        self.reset()

    def reset(self) -> None:
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        predictions = (torch.sigmoid(logits) > self.threshold).float()
        targets = targets.float()
        self.tp += int(((predictions == 1) & (targets == 1)).sum().item())
        self.fp += int(((predictions == 1) & (targets == 0)).sum().item())
        self.tn += int(((predictions == 0) & (targets == 0)).sum().item())
        self.fn += int(((predictions == 0) & (targets == 1)).sum().item())

    def compute(self) -> OrderedDict[str, float | int]:
        eps = 1e-7
        tp, fp, tn, fn = self.tp, self.fp, self.tn, self.fn
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        return OrderedDict(
            dice=(2 * tp) / (2 * tp + fp + fn + eps),
            iou=tp / (tp + fp + fn + eps),
            precision=precision,
            recall=recall,
            f1=(2 * precision * recall) / (precision + recall + eps),
            pixel_accuracy=(tp + tn) / (tp + fp + tn + fn + eps),
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
        )

