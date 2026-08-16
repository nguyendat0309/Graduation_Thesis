from __future__ import annotations

from pathlib import Path
from typing import Any

from src.common.io import ensure_dir, write_json
from src.detection.utils import collect_yolo_images, write_image_list, write_yolo_data_yaml


def _dataset_split_dir(dataset_cfg: dict[str, Any], split: str) -> Path:
    split_cfg = dataset_cfg.get(split, {})
    if "images" in split_cfg:
        return Path(split_cfg["images"])
    root = Path(dataset_cfg["root"])
    return root / split / "images"


def collect_joint_detection_splits(config: dict[str, Any]) -> dict[str, Any]:
    """Collect joint train/val lists and separate per-dataset test lists."""
    datasets = config["datasets"]
    recursive = bool(config.get("recursive", True))
    joint_train: list[Path] = []
    joint_val: list[Path] = []
    tests: dict[str, list[Path]] = {}

    for dataset in datasets:
        name = str(dataset["name"])
        train_images = collect_yolo_images(_dataset_split_dir(dataset, "train"), recursive=recursive)
        val_images = collect_yolo_images(_dataset_split_dir(dataset, "val"), recursive=recursive)
        test_images = collect_yolo_images(_dataset_split_dir(dataset, "test"), recursive=recursive)
        joint_train.extend(train_images)
        joint_val.extend(val_images)
        tests[name] = test_images

    return {"train": joint_train, "val": joint_val, "tests": tests}


def prepare_joint_detection_data(config: dict[str, Any]) -> dict[str, Any]:
    """Create YOLO list files for joint training and separate testing."""
    output_dir = ensure_dir(config.get("joint_dataset_dir", "data/yolo_joint"))
    splits = collect_joint_detection_splits(config)
    train_txt = output_dir / "train.txt"
    val_txt = output_dir / "val.txt"
    write_image_list(train_txt, splits["train"])
    write_image_list(val_txt, splits["val"])

    test_txts: dict[str, str] = {}
    for name, images in splits["tests"].items():
        test_txt = output_dir / f"{name}_test.txt"
        write_image_list(test_txt, images)
        test_txts[name] = test_txt.as_posix()

    joint_yaml = Path(config.get("joint_yaml", output_dir / "joint.yaml"))
    write_yolo_data_yaml(joint_yaml, train_txt, val_txt)

    test_yamls: dict[str, str] = {}
    for name, test_txt in test_txts.items():
        test_yaml = output_dir / f"{name}_test.yaml"
        write_yolo_data_yaml(test_yaml, train_txt, val_txt, Path(test_txt))
        test_yamls[name] = test_yaml.as_posix()

    summary = {
        "joint_yaml": joint_yaml.as_posix(),
        "train_count": len(splits["train"]),
        "val_count": len(splits["val"]),
        "test_counts": {name: len(images) for name, images in splits["tests"].items()},
        "test_yamls": test_yamls,
        "class_names": ["rbc"],
    }
    write_json(output_dir / "joint_detection_summary.json", summary)
    return summary

