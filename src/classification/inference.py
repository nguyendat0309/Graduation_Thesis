from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.classification.dataset import PHASE1_CLASS_NAMES, PHASE2_CLASS_NAMES, input_channels
from src.classification.model import build_classifier


def _strip_projection_keys(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in state_dict.items() if "projection_head" not in str(key)}


def load_classifier_checkpoint(config: dict[str, Any], phase: str, checkpoint_path: str | Path, device: torch.device | None = None) -> torch.nn.Module:
    """Load a classifier checkpoint for evaluation or full-pipeline inference."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = PHASE1_CLASS_NAMES if phase == "phase1" else PHASE2_CLASS_NAMES
    model = build_classifier(
        config,
        num_classes=len(class_names),
        in_channels=input_channels(config.get("data", {}).get("input_mode", config.get("input_mode", "original_crop"))),
        with_projection=False,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(_strip_projection_keys(state_dict), strict=False)
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def predict_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    class_names: list[str],
    device: torch.device,
    use_amp: bool = True,
) -> pd.DataFrame:
    """Predict class probabilities for a dataloader."""
    rows: list[dict[str, Any]] = []
    model.eval()
    for batch in tqdm(loader, desc="Predict", leave=False):
        inputs = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(inputs)
            if isinstance(logits, dict):
                logits = logits["logits"]
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
        targets = torch.as_tensor(batch["target"], dtype=torch.long).cpu().numpy()
        for index, pred_id in enumerate(preds):
            row = {
                "sample_id": batch["sample_id"][index],
                "dataset_name": batch["dataset_name"][index],
                "dataset_group": batch["dataset_group"][index],
                "split": batch["split"][index],
                "true_label": int(targets[index]),
                "true_class": class_names[int(targets[index])],
                "pred_label": int(pred_id),
                "pred_class": class_names[int(pred_id)],
                "confidence": float(probs[index, int(pred_id)]),
                "cell_box_path": batch["cell_box_path"][index],
                "mask_path": batch["mask_path"][index],
            }
            for class_index, class_name in enumerate(class_names):
                row[f"prob_{class_name}"] = float(probs[index, class_index])
            rows.append(row)
    return pd.DataFrame(rows)

