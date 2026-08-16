from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config
from src.classification.train_engine import train_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Train phase 1 Healthy vs Infected classifier.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train_classifier(load_config(args.config), phase="phase1")


if __name__ == "__main__":
    main()

