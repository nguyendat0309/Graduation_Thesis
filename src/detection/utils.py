from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.common.io import list_images, write_json, write_yaml


def collect_yolo_images(image_dir: str | Path, recursive: bool = True) -> list[Path]:
    """Collect image paths for a YOLO split."""
    return list_images(image_dir, recursive=recursive)


def write_image_list(path: str | Path, images: list[Path]) -> None:
    """Write a YOLO-compatible image list file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for image in images:
            handle.write(f"{image.as_posix()}\n")


def save_detection_metrics(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    """Save detection metrics to CSV or JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".json":
        write_json(output_path, rows)
    else:
        pd.DataFrame(rows).to_csv(output_path, index=False)


def write_yolo_data_yaml(path: str | Path, train: Path, val: Path, test: Path | None = None) -> None:
    """Write a one-class RBC YOLO data YAML."""
    payload: dict[str, Any] = {
        "train": train.as_posix(),
        "val": val.as_posix(),
        "names": {0: "rbc"},
        "nc": 1,
    }
    if test is not None:
        payload["test"] = test.as_posix()
    write_yaml(path, payload)

