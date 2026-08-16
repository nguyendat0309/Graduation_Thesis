from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config
from src.detection.yolo_trainer import train_yolo11n


def main() -> None:
    parser = argparse.ArgumentParser(description="Train joint YOLO11n RBC detector.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train_yolo11n(load_config(args.config))


if __name__ == "__main__":
    main()

