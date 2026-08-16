from __future__ import annotations

from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from src.common.io import IMAGE_EXTENSIONS


def gather_pairs(image_dir: str | Path, mask_dir: str | Path) -> tuple[list[tuple[str, Path, Path]], list[str], list[str]]:
    """Return matching image/mask pairs by file stem."""
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir)
    images = {path.stem: path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS}
    masks = {path.stem: path for path in mask_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS}
    common = sorted(set(images) & set(masks))
    pairs = [(stem, images[stem], masks[stem]) for stem in common]
    return pairs, sorted(set(images) - set(masks)), sorted(set(masks) - set(images))


def build_train_transform(size: int) -> A.Compose:
    return A.Compose(
        [
            A.Resize(size, size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.1,
                rotate_limit=15,
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                mask_value=0,
                p=0.4,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.3),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def build_eval_transform(size: int) -> A.Compose:
    return A.Compose(
        [
            A.Resize(size, size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


class CellSegDataset(Dataset):
    """Dataset for paired RBC crop images and binary masks."""

    def __init__(self, pairs: list[tuple[str, Path, Path]], transform: A.Compose | None = None, image_size: int = 256) -> None:
        self.pairs = pairs
        self.transform = transform
        self.image_size = int(image_size)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        stem, image_path, mask_path = self.pairs[index]
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask_gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        if mask_gray is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mask = (mask_gray > 0).astype(np.uint8)
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image_tensor = augmented["image"]
            mask_tensor = augmented["mask"].float().unsqueeze(0)
        else:
            image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
            image_tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0
            mask_tensor = torch.from_numpy(np.ascontiguousarray(mask)).float().unsqueeze(0)
        return image_tensor, mask_tensor, stem


def build_segmentation_datasets(config: dict[str, Any]) -> dict[str, CellSegDataset]:
    """Build train/val/test datasets from config."""
    data_cfg = config["data"]
    model_cfg = config.get("model", {})
    image_size = int(model_cfg.get("input_size", config.get("input_size", 256)))
    train_pairs, _, _ = gather_pairs(data_cfg["train_images"], data_cfg["train_masks"])
    test_pairs, _, _ = gather_pairs(data_cfg["test_images"], data_cfg["test_masks"])
    val_pairs: list[tuple[str, Path, Path]]
    if data_cfg.get("val_images") and data_cfg.get("val_masks"):
        val_pairs, _, _ = gather_pairs(data_cfg["val_images"], data_cfg["val_masks"])
    else:
        train_indices, val_indices = train_test_split(
            range(len(train_pairs)),
            test_size=float(data_cfg.get("val_ratio", 0.1)),
            random_state=int(config.get("seed", 42)),
        )
        val_pairs = [train_pairs[index] for index in val_indices]
        train_pairs = [train_pairs[index] for index in train_indices]
    return {
        "train": CellSegDataset(train_pairs, build_train_transform(image_size), image_size),
        "val": CellSegDataset(val_pairs, build_eval_transform(image_size), image_size),
        "test": CellSegDataset(test_pairs, build_eval_transform(image_size), image_size),
    }

