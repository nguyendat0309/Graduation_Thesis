from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config
from src.classification.train_engine import evaluate_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate phase 2 malaria stage classifier.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    evaluate_classifier(load_config(args.config), phase="phase2")


if __name__ == "__main__":
    main()

