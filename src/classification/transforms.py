from __future__ import annotations

from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch


IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def _resize_transform(size: int) -> A.Resize:
    try:
        return A.Resize(size, size, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST)
    except TypeError:
        return A.Resize(size, size, interpolation=cv2.INTER_LINEAR)




def build_transforms(config: dict[str, Any]) -> tuple[A.Compose, A.Compose]:
    """Build train/eval transforms for cell crop classification."""
    size = int(config.get("model", {}).get("input_size", config.get("input_size", 224)))
    train_transform = A.Compose([_resize_transform(size)])
    eval_transform = A.Compose([_resize_transform(size)])
    return train_transform, eval_transform


def normalize_rgb_to_tensor(image: np.ndarray, mean: tuple[float, float, float] = IMAGE_MEAN, std: tuple[float, float, float] = IMAGE_STD) -> torch.Tensor:
    """Normalize an RGB image to CHW tensor."""
    image_float = image.astype(np.float32)
    if image_float.size and image_float.max() > 1.5:
        image_float = image_float / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (image_float - mean_arr) / std_arr
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).float()


def mask_to_tensor(mask: np.ndarray, threshold: bool = True) -> torch.Tensor:
    mask_array = np.asarray(mask)
    if mask_array.ndim == 3:
        mask_array = mask_array[..., 0]
    mask_float = mask_array.astype(np.float32)
    if mask_float.size and mask_float.max() > 1.5:
        mask_float = mask_float / 255.0
    if threshold:
        mask_float = (mask_float > 0.5).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(mask_float)).float().unsqueeze(0)

