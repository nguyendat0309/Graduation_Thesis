from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.classification.transforms import mask_to_tensor, normalize_rgb_to_tensor
from src.common.io import IMAGE_EXTENSIONS


PHASE1_CLASS_NAMES = ["Healthy", "Infected"]
PHASE2_CLASS_NAMES = ["Ring", "Trophozoite", "Schizont", "Gametocyte"]
SUPPORTED_INPUT_MODES = {"original_crop", "rgb_masked", "four_channel"}
LABEL_KEYS = ("class_name", "class", "label", "category", "stage", "name")


def normalize_input_mode(input_mode: str) -> str:
    key = str(input_mode).lower().strip()
    if key not in SUPPORTED_INPUT_MODES:
        raise ValueError(f"Unsupported input_mode='{input_mode}'. Expected one of {sorted(SUPPORTED_INPUT_MODES)}.")
    return key


def input_channels(input_mode: str) -> int:
    return 4 if normalize_input_mode(input_mode) == "four_channel" else 3


def normalize_stage_label(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    compact = re.sub(r"[^a-z0-9]+", "", value.lower().strip())
    if compact in {"healthy", "normal", "uninfected"}:
        return "Healthy"
    if compact.startswith("infected"):
        return "Infected"
    if compact.startswith("ring"):
        return "Ring"
    if compact.startswith("tropho"):
        return "Trophozoite"
    if compact.startswith("schiz"):
        return "Schizont"
    if compact.startswith("gamet"):
        return "Gametocyte"
    return None


def _find_first_label(payload: Any) -> str | None:
    if isinstance(payload, dict):
        for key in LABEL_KEYS:
            if key in payload:
                label = normalize_stage_label(payload[key])
                if label is not None:
                    return label
        for value in payload.values():
            label = _find_first_label(value)
            if label is not None:
                return label
    elif isinstance(payload, list):
        for value in payload:
            label = _find_first_label(value)
            if label is not None:
                return label
    return None


def parse_label_json(path: str | Path) -> str | None:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return None
    return _find_first_label(payload)


def _index_files(directory: Path, extensions: set[str]) -> dict[str, Path]:
    if not directory.exists():
        return {}
    return {path.stem: path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in extensions}


def scan_classification_dataset(
    dataset_root: str | Path,
    phase: str,
    dataset_names: list[str],
    splits: list[str] | None = None,
) -> pd.DataFrame:
    """Scan cell crop, mask, and label folders into a manifest DataFrame."""
    dataset_root = Path(dataset_root)
    splits = splits or ["train", "val", "test"]
    rows: list[dict[str, Any]] = []
    for dataset_name in dataset_names:
        for split in splits:
            split_root = dataset_root / dataset_name / "classification" / split
            if not split_root.exists():
                split_root = dataset_root / dataset_name / split
            cell_boxes = _index_files(split_root / "Cell_box", IMAGE_EXTENSIONS)
            masks = _index_files(split_root / "mask", IMAGE_EXTENSIONS)
            labels = _index_files(split_root / "Cell_label", {".json"})
            for stem, annotation_path in labels.items():
                stage = parse_label_json(annotation_path)
                if stage is None:
                    continue
                if phase == "phase2" and stage not in PHASE2_CLASS_NAMES:
                    continue
                if phase == "phase1":
                    binary_name = "Healthy" if stage == "Healthy" else "Infected"
                    class_name = binary_name
                    class_id = PHASE1_CLASS_NAMES.index(binary_name)
                else:
                    class_name = stage
                    class_id = PHASE2_CLASS_NAMES.index(stage)
                rows.append(
                    {
                        "sample_id": f"{dataset_name}_{split}_{stem}",
                        "dataset_name": dataset_name,
                        "dataset_group": dataset_name.replace("RecoPlasmodium", "Reco"),
                        "split": split,
                        "class_id": class_id,
                        "class_name": class_name,
                        "original_stage": stage,
                        "cell_box_path": str(cell_boxes.get(stem, "")),
                        "mask_path": str(masks.get(stem, "")),
                        "annotation_path": str(annotation_path),
                    }
                )
    return pd.DataFrame(rows)


def load_samples(config: dict[str, Any], phase: str) -> pd.DataFrame:
    data_cfg = config.get("data", {})
    samples = scan_classification_dataset(
        data_cfg["dataset_root"],
        phase=phase,
        dataset_names=list(data_cfg.get("dataset_names", ["RecoPlasmodium", "IML", "BBBC041"])),
        splits=list(data_cfg.get("splits", ["train", "val", "test"])),
    )
    return normalize_manifest(samples, phase)


def normalize_manifest(samples: pd.DataFrame, phase: str) -> pd.DataFrame:
    samples = samples.copy()
    if "dataset_group" not in samples and "dataset_name" in samples:
        samples["dataset_group"] = samples["dataset_name"]
    if "sample_id" not in samples:
        samples["sample_id"] = [f"sample_{index}" for index in range(len(samples))]
    if phase == "phase1":
        if "class_name" not in samples and "original_stage" in samples:
            samples["class_name"] = samples["original_stage"].apply(lambda x: "Healthy" if normalize_stage_label(x) == "Healthy" else "Infected")
        samples["class_name"] = samples["class_name"].apply(lambda x: "Healthy" if normalize_stage_label(x) == "Healthy" else "Infected")
        samples["class_id"] = samples["class_name"].map({"Healthy": 0, "Infected": 1}).astype(int)
    else:
        if "class_name" not in samples and "original_stage" in samples:
            samples["class_name"] = samples["original_stage"].apply(normalize_stage_label)
        samples["class_name"] = samples["class_name"].apply(normalize_stage_label)
        samples = samples.loc[samples["class_name"].isin(PHASE2_CLASS_NAMES)].copy()
        samples["class_id"] = samples["class_name"].map({name: idx for idx, name in enumerate(PHASE2_CLASS_NAMES)}).astype(int)
    return samples.reset_index(drop=True)


def load_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def load_binary_mask(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L"))
    return (mask > 0).astype(np.uint8)


def _sample_path(row: pd.Series, key: str) -> Path:
    value = row.get(key, "")
    if value is None or str(value).strip() == "" or str(value).lower() == "nan":
        raise ValueError(f"Sample '{row.get('sample_id', '<unknown>')}' is missing required path: {key}.")
    return Path(str(value))


def tensor_from_row(row: pd.Series, transform: A.Compose, input_mode: str) -> torch.Tensor:
    mode = normalize_input_mode(input_mode)
    if mode == "original_crop":
        image = load_rgb(_sample_path(row, "cell_box_path"))
        transformed = transform(image=image)
        return normalize_rgb_to_tensor(transformed["image"])
    if mode == "rgb_masked":
        image = load_rgb(_sample_path(row, "cell_box_path"))
        mask = load_binary_mask(_sample_path(row, "mask_path"))
        transformed = transform(image=image, mask=mask)
        masked = transformed["image"].astype(np.float32) * (transformed["mask"] > 0)[..., None]
        return normalize_rgb_to_tensor(np.clip(masked, 0, 255).astype(np.uint8))
    if mode == "four_channel":
        image = load_rgb(_sample_path(row, "cell_box_path"))
        mask = load_binary_mask(_sample_path(row, "mask_path"))
        transformed = transform(image=image, mask=mask)
        image_tensor = normalize_rgb_to_tensor(transformed["image"])
        mask_tensor = mask_to_tensor(transformed["mask"], threshold=True)
        return torch.cat([image_tensor, mask_tensor], dim=0)
    raise ValueError(f"Unsupported input mode: {input_mode}")


class CellClassificationDataset(Dataset):
    """Cell crop dataset for phase 1 or phase 2 classification."""

    def __init__(
        self,
        samples: pd.DataFrame,
        transform: A.Compose,
        input_mode: str,
        return_two_views: bool = False,
    ) -> None:
        self.samples = samples.reset_index(drop=True).copy()
        self.transform = transform
        self.input_mode = normalize_input_mode(input_mode)
        self.return_two_views = bool(return_two_views)
        self.targets = self.samples["class_id"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.samples.iloc[index]
        item: dict[str, Any] = {
            "target": int(row["class_id"]),
            "sample_id": str(row["sample_id"]),
            "dataset_name": str(row.get("dataset_name", row.get("dataset_group", ""))),
            "dataset_group": str(row.get("dataset_group", row.get("dataset_name", ""))),
            "split": str(row.get("split", "")),
            "class_name": str(row["class_name"]),
            "cell_box_path": str(row.get("cell_box_path", "")),
            "mask_path": str(row.get("mask_path", "")),
            "annotation_path": str(row.get("annotation_path", "")),
        }
        if self.return_two_views:
            item["image_view_1"] = tensor_from_row(row, self.transform, self.input_mode)
            item["image_view_2"] = tensor_from_row(row, self.transform, self.input_mode)
        else:
            item["image"] = tensor_from_row(row, self.transform, self.input_mode)
        return item

