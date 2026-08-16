from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.segmentation.model import build_unetpp_effb0


def load_segmenter(config: dict[str, Any], checkpoint_path: str | Path, device: torch.device | None = None) -> torch.nn.Module:
    """Load a segmentation checkpoint."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_unetpp_effb0(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model

