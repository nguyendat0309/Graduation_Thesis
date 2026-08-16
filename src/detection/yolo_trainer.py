from __future__ import annotations

from pathlib import Path
from typing import Any

from ultralytics import YOLO

from src.common.io import ensure_dir


def train_yolo11n(config: dict[str, Any]) -> Any:
    """Train a single YOLO11n detector on the joint RBC detection dataset."""
    model = YOLO(str(config.get("model", "yolo11n.pt")))
    train_cfg = config.get("training", config)
    output_dir = ensure_dir(train_cfg.get("output_dir", "outputs/detection"))
    return model.train(
        data=str(train_cfg["data_yaml"]),
        epochs=int(train_cfg.get("epochs", 100)),
        imgsz=int(train_cfg.get("image_size", 640)),
        batch=int(train_cfg.get("batch_size", 16)),
        optimizer=str(train_cfg.get("optimizer", "auto")),
        lr0=float(train_cfg.get("learning_rate", 0.002)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0005)),
        project=str(output_dir),
        name=str(train_cfg.get("experiment_name", "joint_yolo11n")),
        exist_ok=bool(train_cfg.get("exist_ok", True)),
    )


def _metric_value(metrics: Any, attr: str) -> float | None:
    value = metrics
    for part in attr.split("."):
        value = getattr(value, part, None)
        if value is None:
            return None
    try:
        return float(value)
    except Exception:
        return None


def evaluate_detector(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluate one trained detector separately on configured test sets."""
    eval_cfg = config.get("evaluation", config)
    checkpoint = Path(eval_cfg["checkpoint"])
    model = YOLO(str(checkpoint))
    rows: list[dict[str, Any]] = []

    for dataset in eval_cfg["test_sets"]:
        dataset_name = str(dataset["name"])
        data_yaml = str(dataset["data_yaml"])
        metrics = model.val(
            data=data_yaml,
            split=str(dataset.get("split", "test")),
            imgsz=int(eval_cfg.get("image_size", 640)),
            batch=int(eval_cfg.get("batch_size", 16)),
            project=str(eval_cfg.get("output_dir", "outputs/detection_eval")),
            name=f"{dataset_name}_test",
            exist_ok=True,
        )
        rows.append(
            {
                "dataset": dataset_name,
                "precision": _metric_value(metrics, "box.mp"),
                "recall": _metric_value(metrics, "box.mr"),
                "map50": _metric_value(metrics, "box.map50"),
                "map50_95": _metric_value(metrics, "box.map"),
            }
        )
    return rows

