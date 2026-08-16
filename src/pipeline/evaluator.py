from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from src.pipeline.crop_utils import iou_xyxy
from src.pipeline.matching import BACKGROUND_CLASS


FINAL_CLASSES = ["Healthy", "Ring", "Trophozoite", "Schizont", "Gametocyte"]
DISEASE_CLASSES = ["Ring", "Trophozoite", "Schizont", "Gametocyte"]
EVAL_CLASSES_WITH_BACKGROUND = FINAL_CLASSES + [BACKGROUND_CLASS]


def compute_average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    if recalls.size == 0:
        return float("nan")
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for index in range(mpre.size - 1, 0, -1):
        mpre[index - 1] = max(mpre[index - 1], mpre[index])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))


def compute_ap50_by_class(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict[str, float]:
    ap_by_class: dict[str, float] = {}
    for class_name in FINAL_CLASSES:
        gt_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
        npos = 0
        for _, row in gt_df.loc[gt_df["gt_class"] == class_name].iterrows() if not gt_df.empty else []:
            gt_by_image[str(row["image_id"])].append(
                {"box": [row["gt_xmin"], row["gt_ymin"], row["gt_xmax"], row["gt_ymax"]], "matched": False}
            )
            npos += 1
        if npos == 0:
            ap_by_class[class_name] = float("nan")
            continue
        pred_rows = (
            pred_df.loc[pred_df["final_pred"] == class_name].sort_values("final_score", ascending=False).to_dict(orient="records")
            if not pred_df.empty
            else []
        )
        tp = np.zeros(len(pred_rows), dtype=np.float32)
        fp = np.zeros(len(pred_rows), dtype=np.float32)
        for pred_index, pred_row in enumerate(pred_rows):
            candidates = gt_by_image.get(str(pred_row["image_id"]), [])
            pred_box = [pred_row["pred_xmin"], pred_row["pred_ymin"], pred_row["pred_xmax"], pred_row["pred_ymax"]]
            best_iou = 0.0
            best_gt_idx = -1
            for gt_idx, gt_item in enumerate(candidates):
                if gt_item["matched"]:
                    continue
                iou = iou_xyxy(pred_box, gt_item["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            if best_iou >= 0.5 and best_gt_idx >= 0:
                tp[pred_index] = 1.0
                candidates[best_gt_idx]["matched"] = True
            else:
                fp[pred_index] = 1.0
        if not pred_rows:
            ap_by_class[class_name] = 0.0
            continue
        fp_cum = np.cumsum(fp)
        tp_cum = np.cumsum(tp)
        recalls = tp_cum / max(float(npos), 1.0)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        ap_by_class[class_name] = compute_average_precision(recalls, precisions)
    return ap_by_class


def compute_end_to_end_metrics(gt_df: pd.DataFrame, pred_df: pd.DataFrame, eval_df: pd.DataFrame) -> dict[str, Any]:
    """Compute end-to-end metrics from matched and unmatched evaluation events."""
    y_true = eval_df["y_true"].astype(str).tolist() if not eval_df.empty else []
    y_pred = eval_df["y_pred"].astype(str).tolist() if not eval_df.empty else []
    total_events = len(eval_df)
    correct_events = int(sum((t == p) and (t in FINAL_CLASSES) for t, p in zip(y_true, y_pred)))
    precision, recall, f1_values, support = precision_recall_fscore_support(
        y_true, y_pred, labels=FINAL_CLASSES, average=None, zero_division=0
    )
    per_class = {
        class_name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1_values[index]),
            "support_gt": int(support[index]),
        }
        for index, class_name in enumerate(FINAL_CLASSES)
    }
    disease_support = np.asarray([per_class[name]["support_gt"] for name in DISEASE_CLASSES], dtype=np.float64)
    disease_f1 = np.asarray([per_class[name]["f1"] for name in DISEASE_CLASSES], dtype=np.float64)
    wf1_4 = float(np.sum((disease_support / disease_support.sum()) * disease_f1)) if disease_support.sum() > 0 else float("nan")
    ap_by_class = compute_ap50_by_class(gt_df, pred_df)
    valid_all_ap = [ap_by_class[name] for name in FINAL_CLASSES if math.isfinite(float(ap_by_class[name]))]
    valid_disease_ap = [ap_by_class[name] for name in DISEASE_CLASSES if math.isfinite(float(ap_by_class[name]))]
    cm = confusion_matrix(y_true, y_pred, labels=EVAL_CLASSES_WITH_BACKGROUND)
    return {
        "accuracy": correct_events / total_events if total_events else float("nan"),
        "macro_f1": f1_score(y_true, y_pred, labels=FINAL_CLASSES, average="macro", zero_division=0) if total_events else float("nan"),
        "wF1@4": wf1_4,
        "mAP": float(np.mean(valid_all_ap)) if valid_all_ap else float("nan"),
        "mAP@4": float(np.mean(valid_disease_ap)) if valid_disease_ap else float("nan"),
        "ap50_by_class": ap_by_class,
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
        "confusion_labels": EVAL_CLASSES_WITH_BACKGROUND,
        "event_counts": eval_df["event_type"].value_counts().to_dict() if not eval_df.empty else {},
        "background_note": "Background is an evaluation pseudo-class for unmatched predictions or ground truth, not a classifier output.",
    }

