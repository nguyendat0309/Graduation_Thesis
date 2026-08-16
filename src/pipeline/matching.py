from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.pipeline.crop_utils import iou_xyxy


BACKGROUND_CLASS = "__background__"


def match_single_image(
    gt_img_df: pd.DataFrame,
    pred_img_df: pd.DataFrame,
    threshold: float,
) -> tuple[set[int], set[int], dict[int, int], dict[tuple[int, int], float]]:
    """Greedy one-to-one matching by descending IoU."""
    pairs: list[tuple[float, int, int]] = []
    iou_lookup: dict[tuple[int, int], float] = {}
    for gt_idx, gt_row in gt_img_df.iterrows():
        gt_box = [gt_row["gt_xmin"], gt_row["gt_ymin"], gt_row["gt_xmax"], gt_row["gt_ymax"]]
        for pred_idx, pred_row in pred_img_df.iterrows():
            pred_box = [pred_row["pred_xmin"], pred_row["pred_ymin"], pred_row["pred_xmax"], pred_row["pred_ymax"]]
            iou = iou_xyxy(gt_box, pred_box)
            if iou >= threshold:
                pairs.append((iou, int(gt_idx), int(pred_idx)))
                iou_lookup[(int(gt_idx), int(pred_idx))] = float(iou)
    pairs.sort(key=lambda item: item[0], reverse=True)
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matched_pairs: dict[int, int] = {}
    for _, gt_idx, pred_idx in pairs:
        if gt_idx in matched_gt or pred_idx in matched_pred:
            continue
        matched_gt.add(gt_idx)
        matched_pred.add(pred_idx)
        matched_pairs[gt_idx] = pred_idx
    return matched_gt, matched_pred, matched_pairs, iou_lookup


def match_predictions_to_ground_truth(
    dataset_name: str,
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    iou_threshold: float,
) -> pd.DataFrame:
    """Build evaluation events. Background is an evaluation-only pseudo-class."""
    image_ids = sorted(
        set(gt_df.get("image_id", pd.Series(dtype=str)).astype(str).tolist())
        | set(pred_df.get("image_id", pd.Series(dtype=str)).astype(str).tolist())
    )
    events: list[dict[str, Any]] = []
    for image_id in image_ids:
        gt_img = gt_df.loc[gt_df["image_id"].astype(str) == image_id].copy() if not gt_df.empty else pd.DataFrame()
        pred_img = pred_df.loc[pred_df["image_id"].astype(str) == image_id].copy() if not pred_df.empty else pd.DataFrame()
        matched_gt, matched_pred, matched_pairs, iou_lookup = match_single_image(gt_img, pred_img, iou_threshold)
        for gt_idx in matched_gt:
            pred_idx = matched_pairs[gt_idx]
            gt_row = gt_img.loc[gt_idx]
            pred_row = pred_img.loc[pred_idx]
            events.append(
                {
                    "dataset": dataset_name,
                    "image_id": image_id,
                    "event_type": "matched",
                    "gt_class": gt_row["gt_class"],
                    "pred_class": pred_row["final_pred"],
                    "final_score": float(pred_row["final_score"]),
                    "iou": float(iou_lookup.get((gt_idx, pred_idx), np.nan)),
                    "y_true": gt_row["gt_class"],
                    "y_pred": pred_row["final_pred"],
                }
            )
        for gt_idx, gt_row in gt_img.iterrows():
            if int(gt_idx) in matched_gt:
                continue
            events.append(
                {
                    "dataset": dataset_name,
                    "image_id": image_id,
                    "event_type": "missed_gt",
                    "gt_class": gt_row["gt_class"],
                    "pred_class": BACKGROUND_CLASS,
                    "final_score": np.nan,
                    "iou": 0.0,
                    "y_true": gt_row["gt_class"],
                    "y_pred": BACKGROUND_CLASS,
                }
            )
        for pred_idx, pred_row in pred_img.iterrows():
            if int(pred_idx) in matched_pred:
                continue
            events.append(
                {
                    "dataset": dataset_name,
                    "image_id": image_id,
                    "event_type": "false_positive_detection",
                    "gt_class": BACKGROUND_CLASS,
                    "pred_class": pred_row["final_pred"],
                    "final_score": float(pred_row["final_score"]),
                    "iou": 0.0,
                    "y_true": BACKGROUND_CLASS,
                    "y_pred": pred_row["final_pred"],
                }
            )
    return pd.DataFrame(events)

