from __future__ import annotations

import copy
import math
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.classification.dataset import (
    PHASE1_CLASS_NAMES,
    PHASE2_CLASS_NAMES,
    CellClassificationDataset,
    input_channels,
    load_samples,
    normalize_input_mode,
)
from src.classification.inference import predict_loader
from src.classification.losses import SupConLoss, build_classification_loss
from src.classification.metrics import compute_classification_metrics
from src.classification.model import build_classifier
from src.classification.transforms import build_transforms
from src.common.io import ensure_dir, write_json
from src.common.visualization import save_confusion_matrix


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _amp_context(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, enabled=enabled and device.type == "cuda")


def _class_names(phase: str) -> list[str]:
    return PHASE1_CLASS_NAMES if phase == "phase1" else PHASE2_CLASS_NAMES


def _build_datasets(config: dict[str, Any], phase: str) -> tuple[dict[str, CellClassificationDataset], dict[str, pd.DataFrame]]:
    samples = load_samples(config, phase)
    train_transform, eval_transform = build_transforms(config)
    input_mode = normalize_input_mode(config.get("data", {}).get("input_mode", config.get("input_mode", "original_crop")))
    loss_name = str(config.get("loss", {}).get("name", "focal"))
    frames = {
        split: samples.loc[samples["split"].astype(str) == split].reset_index(drop=True)
        for split in ["train", "val", "test"]
    }
    datasets = {
        "train": CellClassificationDataset(frames["train"], train_transform, input_mode, return_two_views=loss_name == "focal_supcon"),
        "val": CellClassificationDataset(frames["val"], eval_transform, input_mode, return_two_views=False),
        "test": CellClassificationDataset(frames["test"], eval_transform, input_mode, return_two_views=False),
    }
    return datasets, frames


def _loader_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    training = config.get("training", {})
    workers = int(training.get("num_workers", 2))
    return {
        "num_workers": workers,
        "pin_memory": bool(training.get("pin_memory", True)) and torch.cuda.is_available(),
        "persistent_workers": bool(training.get("persistent_workers", False)) and workers > 0,
    }


def build_dataloaders(config: dict[str, Any], phase: str) -> tuple[dict[str, DataLoader], dict[str, pd.DataFrame]]:
    datasets, frames = _build_datasets(config, phase)
    training = config.get("training", {})
    batch_size = int(training.get("batch_size", 64))
    train_loader = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        **_loader_kwargs(config),
    )
    eval_batch = int(training.get("eval_batch_size", batch_size))
    dataloaders = {
        "train": train_loader,
        "val": DataLoader(datasets["val"], batch_size=eval_batch, shuffle=False, drop_last=False, **_loader_kwargs(config)),
        "test": DataLoader(datasets["test"], batch_size=eval_batch, shuffle=False, drop_last=False, **_loader_kwargs(config)),
    }
    return dataloaders, frames


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    supcon_criterion: SupConLoss | None,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    use_amp = bool(config.get("training", {}).get("use_amp", True))
    loss_name = str(config.get("loss", {}).get("name", "focal"))
    lambda_supcon = float(config.get("loss", {}).get("lambda_supcon", 0.10))
    running_loss = 0.0
    running_cls = 0.0
    running_supcon = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    num_samples = 0
    for batch in tqdm(loader, desc="Train", leave=False):
        targets = torch.as_tensor(batch["target"], dtype=torch.long, device=device)
        with _amp_context(device, use_amp):
            if loss_name == "focal_supcon":
                inputs_1 = batch["image_view_1"].to(device, non_blocking=True)
                inputs_2 = batch["image_view_2"].to(device, non_blocking=True)
                inputs = torch.cat([inputs_1, inputs_2], dim=0)
                repeated_targets = torch.cat([targets, targets], dim=0)
                outputs = model(inputs, return_embedding=True)
                logits = outputs["logits"]
                embeddings = outputs["embedding"]
                batch_size = targets.shape[0]
                supcon_features = torch.stack([embeddings[:batch_size], embeddings[batch_size:]], dim=1)
                cls_loss = criterion(logits, repeated_targets)
                supcon_loss = supcon_criterion(supcon_features, targets) if supcon_criterion is not None else torch.zeros((), device=device)
                loss = cls_loss + lambda_supcon * supcon_loss
                logits_for_metrics = logits[:batch_size]
            else:
                inputs = batch["image"].to(device, non_blocking=True)
                logits_for_metrics = model(inputs)
                cls_loss = criterion(logits_for_metrics, targets)
                supcon_loss = torch.zeros((), device=device)
                loss = cls_loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        preds = torch.softmax(logits_for_metrics.detach().float(), dim=1).argmax(dim=1)
        batch_n = targets.shape[0]
        running_loss += float(loss.detach().item()) * batch_n
        running_cls += float(cls_loss.detach().item()) * batch_n
        running_supcon += float(supcon_loss.detach().item()) * batch_n
        num_samples += batch_n
        y_true.extend(targets.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())
    metrics = compute_classification_metrics(y_true, y_pred, _class_names(config["phase"]), config["phase"])
    metrics["loss"] = running_loss / max(num_samples, 1)
    metrics["classification_loss"] = running_cls / max(num_samples, 1)
    metrics["supcon_loss"] = running_supcon / max(num_samples, 1)
    return metrics


@torch.no_grad()
def evaluate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    use_amp = bool(config.get("training", {}).get("use_amp", True))
    y_true: list[int] = []
    y_pred: list[int] = []
    running_loss = 0.0
    num_samples = 0
    for batch in tqdm(loader, desc="Evaluate", leave=False):
        inputs = batch["image"].to(device, non_blocking=True)
        targets = torch.as_tensor(batch["target"], dtype=torch.long, device=device)
        with _amp_context(device, use_amp):
            logits = model(inputs)
            loss = criterion(logits, targets)
        preds = torch.softmax(logits.float(), dim=1).argmax(dim=1)
        batch_n = targets.shape[0]
        running_loss += float(loss.detach().item()) * batch_n
        num_samples += batch_n
        y_true.extend(targets.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())
    metrics = compute_classification_metrics(y_true, y_pred, _class_names(config["phase"]), config["phase"])
    metrics["loss"] = running_loss / max(num_samples, 1)
    return metrics


def _build_scheduler(optimizer: torch.optim.Optimizer, config: dict[str, Any]):
    training = config.get("training", {})
    lr = float(training.get("lr", 1e-4))
    min_lr = float(training.get("min_lr", 1e-6))
    epochs = int(training.get("epochs", 35))
    min_lr_factor = min_lr / lr

    def lr_lambda(current_epoch: int) -> float:
        progress = min(1.0, max(0.0, current_epoch / float(max(1, epochs - 1))))
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_factor + (1.0 - min_lr_factor) * cosine_factor

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_classifier(config: dict[str, Any], phase: str) -> dict[str, Any]:
    """Train a phase 1 or phase 2 classifier."""
    config = dict(config)
    config["phase"] = phase
    training = config.get("training", {})
    loss_name = str(config.get("loss", {}).get("name", "focal"))
    output_dir = ensure_dir(training.get("output_dir", f"outputs/{phase}"))
    checkpoint_dir = ensure_dir(output_dir / "checkpoints")
    metrics_dir = ensure_dir(output_dir / "metrics")
    confusion_dir = ensure_dir(output_dir / "confusion_matrices")
    device = _device()

    dataloaders, _ = build_dataloaders(config, phase)
    class_names = _class_names(phase)
    model = build_classifier(
        config,
        num_classes=len(class_names),
        in_channels=input_channels(config.get("data", {}).get("input_mode", "original_crop")),
        with_projection=loss_name == "focal_supcon",
    ).to(device)
    criterion = build_classification_loss(config)
    supcon_criterion = SupConLoss(float(config.get("loss", {}).get("supcon_temperature", 0.07))) if loss_name == "focal_supcon" else None
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("lr", 1e-4)),
        weight_decay=float(training.get("weight_decay", 5e-4)),
    )
    scheduler = _build_scheduler(optimizer, config)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(training.get("use_amp", True)) and device.type == "cuda")

    epochs = int(training.get("epochs", 35))
    patience = int(training.get("early_stopping_patience", 5))
    min_delta = float(training.get("early_stopping_min_delta", 1e-4))
    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        train_metrics = train_epoch(model, dataloaders["train"], criterion, supcon_criterion, optimizer, scaler, config, device)
        val_metrics = evaluate_epoch(model, dataloaders["val"], criterion, config, device)
        scheduler.step()
        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "train_weighted_f1": train_metrics["weighted_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        if loss_name == "focal_supcon":
            record["train_supcon_loss"] = train_metrics["supcon_loss"]
        history.append(record)
        improved = (float(val_metrics["macro_f1"]) - best_macro_f1) > min_delta
        tied_better_loss = abs(float(val_metrics["macro_f1"]) - best_macro_f1) <= min_delta and float(val_metrics["loss"]) < best_val_loss - min_delta
        if improved or tied_better_loss:
            best_macro_f1 = float(val_metrics["macro_f1"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_val_macro_f1": best_macro_f1,
                    "best_val_loss": best_val_loss,
                    "config": config,
                },
                checkpoint_dir / "best_model.pth",
            )
        else:
            epochs_without_improvement += 1
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "config": config}, checkpoint_dir / "last_model.pth")
        if epochs_without_improvement >= patience:
            break

    model.load_state_dict(best_state)
    pd.DataFrame(history).to_csv(metrics_dir / "metrics_per_epoch.csv", index=False)
    test_predictions = predict_loader(model, dataloaders["test"], class_names, device, bool(training.get("use_amp", True)))
    y_true = test_predictions["true_label"].astype(int).tolist()
    y_pred = test_predictions["pred_label"].astype(int).tolist()
    test_metrics = compute_classification_metrics(y_true, y_pred, class_names, phase)
    test_predictions.to_csv(metrics_dir / "test_predictions.csv", index=False)
    write_json(metrics_dir / "test_metrics.json", test_metrics)
    save_confusion_matrix(test_metrics["confusion_matrix"], class_names, confusion_dir / "test_confusion_matrix.png", title=f"{phase} Test Confusion Matrix")
    summary = {"best_epoch": best_epoch, "best_val_macro_f1": best_macro_f1, "best_val_loss": best_val_loss}
    write_json(metrics_dir / "training_summary.json", summary)
    return summary


def evaluate_classifier(config: dict[str, Any], phase: str) -> dict[str, Any]:
    """Evaluate a trained phase classifier on the configured test split."""
    from src.classification.inference import load_classifier_checkpoint

    config = dict(config)
    config["phase"] = phase
    training = config.get("training", {})
    evaluation = config.get("evaluation", {})
    output_dir = ensure_dir(evaluation.get("output_dir", training.get("output_dir", f"outputs/{phase}_eval")))
    metrics_dir = ensure_dir(output_dir / "metrics")
    confusion_dir = ensure_dir(output_dir / "confusion_matrices")
    device = _device()
    samples = load_samples(config, phase)
    _, eval_transform = build_transforms(config)
    input_mode = normalize_input_mode(config.get("data", {}).get("input_mode", config.get("input_mode", "original_crop")))
    test_frame = samples.loc[samples["split"].astype(str) == "test"].reset_index(drop=True)
    test_dataset = CellClassificationDataset(test_frame, eval_transform, input_mode, return_two_views=False)
    eval_batch = int(training.get("eval_batch_size", training.get("batch_size", 64)))
    test_loader = DataLoader(test_dataset, batch_size=eval_batch, shuffle=False, drop_last=False, **_loader_kwargs(config))
    class_names = _class_names(phase)
    model = load_classifier_checkpoint(config, phase, evaluation["checkpoint"], device)
    predictions = predict_loader(model, test_loader, class_names, device, bool(training.get("use_amp", True)))
    y_true = predictions["true_label"].astype(int).tolist()
    y_pred = predictions["pred_label"].astype(int).tolist()
    metrics = compute_classification_metrics(y_true, y_pred, class_names, phase)
    predictions.to_csv(metrics_dir / "test_predictions.csv", index=False)
    write_json(metrics_dir / "test_metrics.json", metrics)
    with (metrics_dir / "classification_report.txt").open("w", encoding="utf-8") as handle:
        handle.write(str(metrics["classification_report"]))
    save_confusion_matrix(metrics["confusion_matrix"], class_names, confusion_dir / "test_confusion_matrix.png", title=f"{phase} Test Confusion Matrix")
    return metrics

