from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config
from src.detection.utils import save_detection_metrics
from src.detection.yolo_trainer import evaluate_detector


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained detector on separate test sets.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    rows = evaluate_detector(config)
    output_path = config.get("evaluation", {}).get("metrics_output", "outputs/detection_eval/detection_metrics.csv")
    save_detection_metrics(rows, output_path)


if __name__ == "__main__":
    main()

