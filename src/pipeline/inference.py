from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm
from ultralytics import YOLO

from src.classification.dataset import PHASE1_CLASS_NAMES, PHASE2_CLASS_NAMES, normalize_input_mode
from src.classification.inference import load_classifier_checkpoint
from src.classification.transforms import normalize_rgb_to_tensor
from src.common.io import ensure_dir, list_images, write_json
from src.common.visualization import save_confusion_matrix
from src.pipeline.crop_utils import clip_box_xyxy, crop_rgb_from_box, is_valid_box
from src.pipeline.evaluator import compute_end_to_end_metrics
from src.pipeline.mask_utils import segment_crop
from src.pipeline.matching import match_predictions_to_ground_truth
from src.segmentation.inference import load_segmenter


FULL_PIPELINE_GT_CLASS_ID_TO_NAME = {0: "Healthy", 1: "Ring", 2: "Trophozoite", 3: "Schizont", 4: "Gametocyte"}


def load_rgb_image(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def load_stage_yolo_labels(label_path: str | Path, image_width: int, image_height: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    label_path = Path(label_path)
    if not label_path.exists():
        return rows
    with label_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            class_id = int(float(parts[0]))
            if class_id not in FULL_PIPELINE_GT_CLASS_ID_TO_NAME:
                continue
            x_center, y_center, box_width, box_height = [float(value) for value in parts[1:]]
            xmin = (x_center - box_width / 2.0) * image_width
            ymin = (y_center - box_height / 2.0) * image_height
            xmax = (x_center + box_width / 2.0) * image_width
            ymax = (y_center + box_height / 2.0) * image_height
            box = clip_box_xyxy([xmin, ymin, xmax, ymax], image_width, image_height)
            if is_valid_box(box, min_size=1):
                rows.append(
                    {
                        "gt_xmin": box[0],
                        "gt_ymin": box[1],
                        "gt_xmax": box[2],
                        "gt_ymax": box[3],
                        "gt_class": FULL_PIPELINE_GT_CLASS_ID_TO_NAME[class_id],
                    }
                )
    return rows


def detect_cells(detector: YOLO, rgb_image: np.ndarray, detector_cfg: dict[str, Any], device: torch.device) -> list[dict[str, Any]]:
    height, width = rgb_image.shape[:2]
    kwargs = {
        "source": Image.fromarray(rgb_image.astype(np.uint8)),
        "conf": float(detector_cfg.get("conf_threshold", detector_cfg.get("conf_thres", 0.3))),
        "iou": float(detector_cfg.get("nms_iou", 0.5)),
        "verbose": False,
        "device": 0 if device.type == "cuda" else "cpu",
    }
    if detector_cfg.get("image_size"):
        kwargs["imgsz"] = int(detector_cfg["image_size"])
    results = detector.predict(**kwargs)
    if not results or results[0].boxes is None:
        return []
    boxes = results[0].boxes.xyxy.detach().cpu().numpy()
    confs = results[0].boxes.conf.detach().cpu().numpy()
    detections: list[dict[str, Any]] = []
    for box, conf in zip(boxes, confs):
        clipped = clip_box_xyxy(box, width, height)
        if is_valid_box(clipped, min_size=int(detector_cfg.get("min_box_size", 2))):
            detections.append(
                {
                    "pred_xmin": clipped[0],
                    "pred_ymin": clipped[1],
                    "pred_xmax": clipped[2],
                    "pred_ymax": clipped[3],
                    "det_conf": float(conf),
                }
            )
    return detections


def resize_binary_mask(mask: np.ndarray, image_size: int) -> np.ndarray:
    resized = cv2.resize(mask.astype(np.float32), (image_size, image_size), interpolation=cv2.INTER_NEAREST)
    resized = (resized > 0.5).astype(np.float32)
    return np.clip(resized, 0.0, 1.0)


def make_classifier_input(rgb_crop: np.ndarray, mask: np.ndarray, input_mode: str, image_size: int) -> torch.Tensor:
    mode = normalize_input_mode(input_mode)
    rgb_resized = cv2.resize(rgb_crop.astype(np.uint8), (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    mask_resized = resize_binary_mask(mask, image_size)
    if mode == "original_crop":
        tensor = normalize_rgb_to_tensor(rgb_resized)
    elif mode == "rgb_masked":
        masked_rgb = rgb_resized.astype(np.float32) * mask_resized[..., None]
        tensor = normalize_rgb_to_tensor(np.clip(masked_rgb, 0, 255).astype(np.uint8))
    elif mode == "four_channel":
        rgb_tensor = normalize_rgb_to_tensor(rgb_resized)
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask_resized)).float().unsqueeze(0)
        tensor = torch.cat([rgb_tensor, mask_tensor], dim=0)
    else:
        raise ValueError(f"Unsupported input mode: {input_mode}")
    return tensor.unsqueeze(0)


@torch.inference_mode()
def predict_classifier(model: torch.nn.Module, tensor: torch.Tensor, class_names: list[str], device: torch.device, use_amp: bool) -> tuple[str, np.ndarray]:
    tensor = tensor.to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
        logits = model(tensor)
        if isinstance(logits, dict):
            logits = logits["logits"]
    probs = torch.softmax(logits.float(), dim=1).cpu().numpy()[0]
    pred_id = int(np.argmax(probs))
    return class_names[pred_id], probs


def _build_gt_frame(images: list[Path], labels_dir: Path | None, dataset_name: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if labels_dir is None:
        return pd.DataFrame(rows)
    for image_path in images:
        with Image.open(image_path) as image:
            width, height = image.size
        label_path = labels_dir / f"{image_path.stem}.txt"
        for row in load_stage_yolo_labels(label_path, width, height):
            rows.append({"dataset": dataset_name, "image_id": image_path.stem, "image_path": str(image_path), **row})
    return pd.DataFrame(rows)


def run_full_pipeline(config: dict[str, Any]) -> dict[str, Any]:
    """Run the complete detector, segmenter, phase 1, and phase 2 pipeline."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_root = ensure_dir(config.get("output_dir", "outputs/full_pipeline"))
    detector = YOLO(str(config["detector"]["weights"]))
    segmenter = load_segmenter(config["segmenter"], config["segmenter"]["weights"], device)
    phase1_model = load_classifier_checkpoint(config["phase1"], "phase1", config["phase1"]["weights"], device)
    phase2_model = load_classifier_checkpoint(config["phase2"], "phase2", config["phase2"]["weights"], device)
    use_amp = bool(config.get("use_amp", True))
    all_results: dict[str, Any] = {}
    combined_predictions: list[pd.DataFrame] = []

    for dataset_cfg in config.get("datasets", []):
        dataset_name = str(dataset_cfg["name"])
        dataset_output = ensure_dir(output_root / dataset_name)
        image_dir = Path(dataset_cfg["images_dir"])
        label_dir = Path(dataset_cfg["labels_dir"]) if dataset_cfg.get("labels_dir") else None
        images = list_images(image_dir, recursive=bool(dataset_cfg.get("recursive", False)))
        gt_df = _build_gt_frame(images, label_dir, dataset_name)
        prediction_rows: list[dict[str, Any]] = []

        for image_path in tqdm(images, desc=f"{dataset_name} full pipeline", leave=False):
            rgb_image = load_rgb_image(image_path)
            detections = detect_cells(detector, rgb_image, config["detector"], device)
            for detection in detections:
                crop, int_box = crop_rgb_from_box(
                    rgb_image,
                    [detection["pred_xmin"], detection["pred_ymin"], detection["pred_xmax"], detection["pred_ymax"]],
                )
                if crop is None or crop.size == 0:
                    continue
                mask = segment_crop(segmenter, crop, config["segmenter"], device)
                p1_tensor = make_classifier_input(
                    crop,
                    mask,
                    config["phase1"]["data"]["input_mode"],
                    int(config["phase1"].get("model", {}).get("input_size", 224)),
                )
                phase1_pred, phase1_probs = predict_classifier(phase1_model, p1_tensor, PHASE1_CLASS_NAMES, device, use_amp)
                phase2_pred = None
                phase2_probs = np.full((4,), np.nan, dtype=np.float32)
                if phase1_pred == "Healthy":
                    final_pred = "Healthy"
                    final_score = float(detection["det_conf"]) * float(phase1_probs[0])
                else:
                    p2_tensor = make_classifier_input(
                        crop,
                        mask,
                        config["phase2"]["data"]["input_mode"],
                        int(config["phase2"].get("model", {}).get("input_size", 224)),
                    )
                    phase2_pred, phase2_probs = predict_classifier(phase2_model, p2_tensor, PHASE2_CLASS_NAMES, device, use_amp)
                    stage_id = int(np.argmax(phase2_probs))
                    final_pred = PHASE2_CLASS_NAMES[stage_id]
                    final_score = float(detection["det_conf"]) * float(phase1_probs[1]) * float(phase2_probs[stage_id])
                prediction_rows.append(
                    {
                        "dataset": dataset_name,
                        "image_id": image_path.stem,
                        "image_path": str(image_path),
                        "pred_xmin": float(int_box[0]),
                        "pred_ymin": float(int_box[1]),
                        "pred_xmax": float(int_box[2]),
                        "pred_ymax": float(int_box[3]),
                        "det_conf": float(detection["det_conf"]),
                        "phase1_pred": phase1_pred,
                        "phase1_prob_healthy": float(phase1_probs[0]),
                        "phase1_prob_infected": float(phase1_probs[1]),
                        "phase2_pred": phase2_pred,
                        "phase2_prob_ring": float(phase2_probs[0]) if np.isfinite(phase2_probs[0]) else np.nan,
                        "phase2_prob_trophozoite": float(phase2_probs[1]) if np.isfinite(phase2_probs[1]) else np.nan,
                        "phase2_prob_schizont": float(phase2_probs[2]) if np.isfinite(phase2_probs[2]) else np.nan,
                        "phase2_prob_gametocyte": float(phase2_probs[3]) if np.isfinite(phase2_probs[3]) else np.nan,
                        "final_pred": final_pred,
                        "final_score": float(final_score),
                    }
                )
        pred_df = pd.DataFrame(prediction_rows)
        pred_df.to_csv(dataset_output / "predictions.csv", index=False)
        combined_predictions.append(pred_df)
        eval_df = match_predictions_to_ground_truth(
            dataset_name,
            gt_df,
            pred_df,
            iou_threshold=float(config.get("evaluation", {}).get("iou_threshold", 0.5)),
        )
        eval_df.to_csv(dataset_output / "evaluation_events.csv", index=False)
        metrics = compute_end_to_end_metrics(gt_df, pred_df, eval_df) if label_dir is not None else {"note": "labels_dir not configured; metrics were not computed."}
        write_json(dataset_output / "metrics.json", metrics)
        if "confusion_matrix" in metrics:
            save_confusion_matrix(
                metrics["confusion_matrix"],
                [label.replace("__background__", "Background") for label in metrics["confusion_labels"]],
                dataset_output / "confusion_matrix.png",
                title=f"{dataset_name} End-to-End Confusion Matrix",
            )
        all_results[dataset_name] = {"num_images": len(images), "num_predictions": len(pred_df), "metrics": metrics}
    if combined_predictions:
        pd.concat(combined_predictions, ignore_index=True).to_csv(output_root / "predictions.csv", index=False)
    write_json(output_root / "metrics.json", all_results)
    write_json(output_root / "summary.json", all_results)
    return all_results


