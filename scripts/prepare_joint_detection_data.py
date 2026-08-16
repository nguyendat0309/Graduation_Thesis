from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config
from src.detection.data_preparation import prepare_joint_detection_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare joint YOLO11n RBC detection data lists.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()
    summary = prepare_joint_detection_data(load_config(args.config))
    print(summary)


if __name__ == "__main__":
    main()

