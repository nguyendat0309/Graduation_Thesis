from __future__ import annotations

import copy
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.common.io import ensure_dir, write_json
from src.common.seed import seed_worker, set_seed
from src.segmentation.dataset import build_segmentation_datasets
from src.segmentation.losses import DiceBCELoss
from src.segmentation.metrics import SegmentationMetricAccumulator
from src.segmentation.model import build_unetpp_effb0


def _amp_context(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, enabled=enabled and device.type == "cuda")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    threshold: float,
    use_amp: bool,
    grad_clip: float,
) -> tuple[float, dict[str, float | int]]:
    model.train()
    metrics = SegmentationMetricAccumulator(threshold)
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    for images, masks, _ in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with _amp_context(device, use_amp):
            logits = model(images)
            loss = criterion(logits, masks)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        running_loss += float(loss.detach().item())
        metrics.update(logits.detach(), masks)
    return running_loss / max(len(loader), 1), dict(metrics.compute())


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float,
    use_amp: bool,
) -> tuple[float, dict[str, float | int]]:
    model.eval()
    metrics = SegmentationMetricAccumulator(threshold)
    running_loss = 0.0
    for images, masks, _ in tqdm(loader, desc="Validate", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with _amp_context(device, use_amp):
            logits = model(images)
            loss = criterion(logits, masks)
        running_loss += float(loss.detach().item())
        metrics.update(logits, masks)
    return running_loss / max(len(loader), 1), dict(metrics.compute())


def train_segmentation(config: dict[str, Any]) -> dict[str, Any]:
    """Train the segmentation model and save the best checkpoint by validation Dice."""
    set_seed(int(config.get("seed", 42)))
    training_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    output_dir = ensure_dir(training_cfg.get("output_dir", "outputs/segmentation/unetpp_effb0"))
    checkpoint_dir = ensure_dir(output_dir / "checkpoints")
    metrics_dir = ensure_dir(output_dir / "metrics")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = build_segmentation_datasets(config)
    generator = torch.Generator()
    generator.manual_seed(int(config.get("seed", 42)))
    loader_kwargs = {
        "num_workers": int(training_cfg.get("num_workers", 2)),
        "pin_memory": bool(training_cfg.get("pin_memory", True)) and torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
    }
    train_loader = DataLoader(
        datasets["train"],
        batch_size=int(training_cfg.get("batch_size", 64)),
        shuffle=True,
        drop_last=True,
        generator=generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        datasets["val"],
        batch_size=int(training_cfg.get("batch_size", 64)),
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    model = build_unetpp_effb0(config).to(device)
    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("lr", 1e-3)),
        weight_decay=float(training_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(training_cfg.get("epochs", 30))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=float(training_cfg.get("min_lr", 1e-6)))
    scaler = torch.amp.GradScaler("cuda", enabled=bool(training_cfg.get("use_amp", True)) and device.type == "cuda")

    threshold = float(model_cfg.get("threshold", config.get("threshold", 0.5)))
    best_dice = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, Any]] = []
    patience = 0
    early_stop_patience = int(training_cfg.get("early_stopping_patience", 10))

    for epoch in range(1, epochs + 1):
        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            threshold,
            bool(training_cfg.get("use_amp", True)),
            float(training_cfg.get("grad_clip", 1.0)),
        )
        val_loss, val_metrics = validate(
            model,
            val_loader,
            criterion,
            device,
            threshold,
            bool(training_cfg.get("use_amp", True)),
        )
        scheduler.step()
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_dice": train_metrics["dice"],
            "val_dice": val_metrics["dice"],
            "train_iou": train_metrics["iou"],
            "val_iou": val_metrics["iou"],
            "train_precision": train_metrics["precision"],
            "val_precision": val_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "val_recall": val_metrics["recall"],
            "train_f1": train_metrics["f1"],
            "val_f1": val_metrics["f1"],
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        is_best = float(val_metrics["dice"]) > best_dice
        if is_best:
            best_dice = float(val_metrics["dice"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_dice": best_dice,
            "best_epoch": best_epoch,
            "history": history,
            "config": config,
        }
        torch.save(state, checkpoint_dir / "last_model.pth")
        if is_best:
            torch.save(state, checkpoint_dir / "best_model.pth")
        if patience >= early_stop_patience:
            break

    model.load_state_dict(best_state)
    pd.DataFrame(history).to_csv(metrics_dir / "train_log.csv", index=False)
    summary = {"best_epoch": best_epoch, "best_val_dice": best_dice}
    write_json(metrics_dir / "training_summary.json", summary)
    return summary

