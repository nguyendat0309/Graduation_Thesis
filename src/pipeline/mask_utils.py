from __future__ import annotations

import cv2
import numpy as np
import torch


IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def normalize_rgb_array(image: np.ndarray, mean: tuple[float, float, float] = IMAGE_MEAN, std: tuple[float, float, float] = IMAGE_STD) -> np.ndarray:
    image_float = image.astype(np.float32)
    if image_float.size and image_float.max() > 1.5:
        image_float = image_float / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    return (image_float - mean_arr) / std_arr


def prepare_segmenter_tensor(rgb_crop: np.ndarray, input_size: int) -> torch.Tensor:
    resized = cv2.resize(rgb_crop.astype(np.uint8), (int(input_size), int(input_size)), interpolation=cv2.INTER_LINEAR)
    normalized = normalize_rgb_array(resized)
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).float().unsqueeze(0)


@torch.inference_mode()
def segment_crop(
    segmenter: torch.nn.Module,
    rgb_crop: np.ndarray,
    config: dict,
    device: torch.device,
) -> np.ndarray:
    crop_height, crop_width = rgb_crop.shape[:2]
    input_size = int(config.get("input_size", config.get("img_size", 256)))
    tensor = prepare_segmenter_tensor(rgb_crop, input_size).to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, enabled=bool(config.get("use_amp", True)) and device.type == "cuda"):
        logits = segmenter(tensor)
    prob_small = torch.sigmoid(logits.float()).cpu().squeeze().numpy().astype(np.float32)
    prob = cv2.resize(prob_small, (crop_width, crop_height), interpolation=cv2.INTER_LINEAR)
    prob = np.clip(prob, 0.0, 1.0)
    return (prob >= float(config.get("threshold", 0.5))).astype(np.float32)

