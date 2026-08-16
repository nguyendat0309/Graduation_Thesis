from __future__ import annotations

import math

import numpy as np


def clip_box_xyxy(box: list[float] | tuple[float, float, float, float] | np.ndarray, width: int, height: int) -> list[float]:
    xmin, ymin, xmax, ymax = [float(value) for value in box]
    xmin = max(0.0, min(float(width), xmin))
    xmax = max(0.0, min(float(width), xmax))
    ymin = max(0.0, min(float(height), ymin))
    ymax = max(0.0, min(float(height), ymax))
    return [xmin, ymin, xmax, ymax]


def box_area_xyxy(box: list[float] | np.ndarray) -> float:
    xmin, ymin, xmax, ymax = [float(value) for value in box]
    return max(0.0, xmax - xmin) * max(0.0, ymax - ymin)


def iou_xyxy(box_a: list[float] | np.ndarray, box_b: list[float] | np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = [float(value) for value in box_a]
    bx1, by1, bx2, by2 = [float(value) for value in box_b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = box_area_xyxy(box_a) + box_area_xyxy(box_b) - inter
    return inter / union if union > 0 else 0.0


def is_valid_box(box: list[float] | np.ndarray, min_size: int = 2) -> bool:
    xmin, ymin, xmax, ymax = [float(value) for value in box]
    return (xmax - xmin) >= min_size and (ymax - ymin) >= min_size


def crop_rgb_from_box(rgb_image: np.ndarray, box: list[float] | np.ndarray) -> tuple[np.ndarray | None, list[int]]:
    height, width = rgb_image.shape[:2]
    xmin, ymin, xmax, ymax = clip_box_xyxy(box, width, height)
    x1, y1 = int(math.floor(xmin)), int(math.floor(ymin))
    x2, y2 = int(math.ceil(xmax)), int(math.ceil(ymax))
    x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
    y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return None, [x1, y1, x2, y2]
    return rgb_image[y1:y2, x1:x2].copy(), [x1, y1, x2, y2]

