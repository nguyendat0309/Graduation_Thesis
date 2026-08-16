from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config
from src.pipeline.inference import run_full_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end malaria stage recognition pipeline.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run_full_pipeline(load_config(args.config))


if __name__ == "__main__":
    main()

