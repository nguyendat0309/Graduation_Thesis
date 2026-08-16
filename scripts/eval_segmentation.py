from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config
from src.common.io import ensure_dir, write_json
from src.segmentation.dataset import build_segmentation_datasets
from src.segmentation.inference import load_segmenter
from src.segmentation.losses import DiceBCELoss
from src.segmentation.train_engine import validate


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate segmentation checkpoint on the test split.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    evaluation = config.get("evaluation", {})
    output_dir = ensure_dir(evaluation.get("output_dir", "outputs/segmentation_eval"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = build_segmentation_datasets(config)
    loader = DataLoader(datasets["test"], batch_size=int(config.get("training", {}).get("batch_size", 64)), shuffle=False)
    model = load_segmenter(config, evaluation["checkpoint"], device)
    loss, metrics = validate(
        model,
        loader,
        DiceBCELoss(),
        device,
        float(config.get("model", {}).get("threshold", 0.5)),
        bool(config.get("training", {}).get("use_amp", True)),
    )
    metrics["loss"] = loss
    write_json(output_dir / "segmentation_metrics.json", metrics)


if __name__ == "__main__":
    main()

