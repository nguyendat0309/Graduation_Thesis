from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any, List

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from ultralytics import YOLO

from src.classification.dataset import PHASE1_CLASS_NAMES, PHASE2_CLASS_NAMES
from src.classification.inference import load_classifier_checkpoint
from src.common.config import load_config
from src.pipeline.crop_utils import crop_rgb_from_box
from src.pipeline.inference import detect_cells, make_classifier_input
from src.pipeline.mask_utils import prepare_segmenter_tensor
from src.segmentation.inference import load_segmenter

app = FastAPI(
    title="Malaria Stage Recognition Web Demo",
    description="Interactive Web Demo for Malaria Parasite Stage Recognition in Red Blood Cells",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model cache
MODELS: dict[str, Any] = {}
CONFIG_PATH = Path("configs/pipeline/demo_config.yaml")


def get_models(target_device: str = "auto") -> dict[str, Any]:
    """Load models into memory on requested device."""
    config = load_config(CONFIG_PATH)
    
    if target_device == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_str = target_device if (target_device == "cpu" or torch.cuda.is_available()) else "cpu"
        
    device = torch.device(device_str)

    # Check if models are already loaded on the requested device
    if MODELS and MODELS.get("device") == device:
        return MODELS

    if not CONFIG_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Configuration file not found: {CONFIG_PATH}. Please check your working directory.",
        )

    # Check if weights exist
    det_weights = Path(config["detector"]["weights"])
    seg_weights = Path(config["segmenter"]["weights"])
    p1_weights = Path(config["phase1"]["weights"])
    p2_weights = Path(config["phase2"]["weights"])

    missing_weights = [
        str(w) for w in [det_weights, seg_weights, p1_weights, p2_weights] if not w.exists()
    ]
    if missing_weights:
        raise HTTPException(
            status_code=400,
            detail=(
                "Missing model weight files:\n"
                + "\n".join(f"- {w}" for w in missing_weights)
                + "\n\nPlease copy your .pt and .pth weight files into the weights/ directory!"
            ),
        )

    print(f"Loading models into memory on device: {device.type.upper()}...")
    detector = YOLO(str(det_weights))
    segmenter = load_segmenter(config["segmenter"], config["segmenter"]["weights"], device)
    phase1_model = load_classifier_checkpoint(config["phase1"], "phase1", config["phase1"]["weights"], device)
    phase2_model = load_classifier_checkpoint(config["phase2"], "phase2", config["phase2"]["weights"], device)

    MODELS["detector"] = detector
    MODELS["segmenter"] = segmenter
    MODELS["phase1"] = phase1_model
    MODELS["phase2"] = phase2_model
    MODELS["config"] = config
    MODELS["device"] = device
    MODELS["use_amp"] = bool(config.get("use_amp", True))
    print(f"All models loaded successfully on {device.type.upper()}!")
    return MODELS


def array_to_base64_png(arr: np.ndarray) -> str:
    """Convert numpy array to base64 PNG string."""
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def create_mask_overlay(rgb_crop: np.ndarray, mask: np.ndarray, stage: str) -> str:
    """Create a transparent color overlay on the cell crop based on prediction class."""
    overlay = rgb_crop.copy().astype(np.float32)
    
    if stage == "Healthy":
        color = np.array([16, 185, 129], dtype=np.float32)  # Emerald Green
    elif stage in ["Ring", "Trophozoite"]:
        color = np.array([245, 158, 11], dtype=np.float32)  # Amber Yellow/Orange
    elif stage in ["Schizont", "Gametocyte"]:
        color = np.array([239, 68, 68], dtype=np.float32)   # Rose Red/Purple
    else:
        color = np.array([59, 130, 246], dtype=np.float32)  # Blue

    mask_bool = mask > 0.5
    overlay[mask_bool] = overlay[mask_bool] * 0.55 + color * 0.45
    return array_to_base64_png(overlay.astype(np.uint8))


def chunked(items: list[Any], batch_size: int) -> list[list[Any]]:
    return [items[start : start + batch_size] for start in range(0, len(items), batch_size)]


@torch.inference_mode()
def segment_crops_batch(
    segmenter: torch.nn.Module,
    crops: list[np.ndarray],
    config: dict[str, Any],
    device: torch.device,
) -> list[np.ndarray]:
    """Segment all detected crops in batches to avoid one model call per RBC."""
    if not crops:
        return []

    input_size = int(config.get("input_size", config.get("img_size", 256)))
    threshold = float(config.get("threshold", 0.5))
    batch_size = int(config.get("batch_size", 32))
    masks: list[np.ndarray] = []

    for crop_batch in chunked(crops, batch_size):
        tensor = torch.cat(
            [prepare_segmenter_tensor(crop, input_size) for crop in crop_batch],
            dim=0,
        ).to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=bool(config.get("use_amp", True)) and device.type == "cuda"):
            logits = segmenter(tensor)

        probs_small = torch.sigmoid(logits.float()).cpu().numpy()
        for prob_small, crop in zip(probs_small, crop_batch):
            crop_height, crop_width = crop.shape[:2]
            prob = np.squeeze(prob_small).astype(np.float32)
            prob = cv2.resize(prob, (crop_width, crop_height), interpolation=cv2.INTER_LINEAR)
            prob = np.clip(prob, 0.0, 1.0)
            masks.append((prob >= threshold).astype(np.float32))

    return masks


@torch.inference_mode()
def predict_classifier_batch(
    model: torch.nn.Module,
    tensors: list[torch.Tensor],
    class_names: list[str],
    device: torch.device,
    use_amp: bool,
    batch_size: int = 128,
) -> tuple[list[str], np.ndarray]:
    """Predict classifier probabilities in batches."""
    if not tensors:
        return [], np.empty((0, len(class_names)), dtype=np.float32)

    all_probs: list[np.ndarray] = []
    for tensor_batch in chunked(tensors, batch_size):
        inputs = torch.cat(tensor_batch, dim=0).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(inputs)
            if isinstance(logits, dict):
                logits = logits["logits"]
        all_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)
    pred_ids = np.argmax(probs, axis=1)
    return [class_names[int(pred_id)] for pred_id in pred_ids], probs


@app.get("/api/system-info")
async def get_system_info():
    """Return available hardware compute devices (CPU/GPU)."""
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "Not Available"
    return {
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "cpu_name": "Host CPU",
        "current_device": MODELS.get("device", torch.device("cuda" if cuda_available else "cpu")).type,
    }


def process_single_image(rgb_image: np.ndarray, filename: str, models: dict[str, Any]) -> dict[str, Any]:
    """Run standard full pipeline inference on a single RGB image."""
    height, width = rgb_image.shape[:2]
    detector = models["detector"]
    segmenter = models["segmenter"]
    phase1_model = models["phase1"]
    phase2_model = models["phase2"]
    config = models["config"]
    device = models["device"]
    use_amp = models["use_amp"]

    detections = detect_cells(detector, rgb_image, config["detector"], device)

    stats = {
        "total_cells": 0,
        "healthy": 0,
        "infected": 0,
        "ring": 0,
        "trophozoite": 0,
        "schizont": 0,
        "gametocyte": 0,
    }

    if not detections:
        return {
            "filename": filename,
            "image_width": width,
            "image_height": height,
            "stats": stats,
            "cells": [],
            "image_base64": array_to_base64_png(rgb_image),
        }

    valid_detections: list[dict[str, Any]] = []
    crops: list[np.ndarray] = []
    boxes: list[list[int]] = []

    for det in detections:
        crop, int_box = crop_rgb_from_box(
            rgb_image,
            [det["pred_xmin"], det["pred_ymin"], det["pred_xmax"], det["pred_ymax"]],
        )
        if crop is None or crop.size == 0:
            continue
        valid_detections.append(det)
        crops.append(crop)
        boxes.append([int(int_box[0]), int(int_box[1]), int(int_box[2]), int(int_box[3])])

    if not crops:
        return {
            "filename": filename,
            "image_width": width,
            "image_height": height,
            "stats": stats,
            "cells": [],
            "image_base64": array_to_base64_png(rgb_image),
        }

    masks = segment_crops_batch(segmenter, crops, config["segmenter"], device)

    p1_input_size = int(config["phase1"].get("model", {}).get("input_size", 224))
    p1_tensors = [
        make_classifier_input(crop, mask, config["phase1"]["data"]["input_mode"], p1_input_size)
        for crop, mask in zip(crops, masks)
    ]
    phase1_preds, phase1_probs_batch = predict_classifier_batch(
        phase1_model,
        p1_tensors,
        PHASE1_CLASS_NAMES,
        device,
        use_amp,
        int(config["phase1"].get("batch_size", 128)),
    )

    phase2_preds: list[str | None] = [None] * len(crops)
    phase2_probs_batch = np.zeros((len(crops), len(PHASE2_CLASS_NAMES)), dtype=np.float32)
    infected_indices = [idx for idx, pred in enumerate(phase1_preds) if pred != "Healthy"]

    if infected_indices:
        p2_input_size = int(config["phase2"].get("model", {}).get("input_size", 224))
        p2_tensors = [
            make_classifier_input(crops[idx], masks[idx], config["phase2"]["data"]["input_mode"], p2_input_size)
            for idx in infected_indices
        ]
        infected_preds, infected_probs = predict_classifier_batch(
            phase2_model,
            p2_tensors,
            PHASE2_CLASS_NAMES,
            device,
            use_amp,
            int(config["phase2"].get("batch_size", 128)),
        )
        for out_idx, cell_idx in enumerate(infected_indices):
            phase2_preds[cell_idx] = infected_preds[out_idx]
            phase2_probs_batch[cell_idx] = infected_probs[out_idx]

    cells_data: list[dict[str, Any]] = []
    for idx, (det, crop, mask, int_box) in enumerate(zip(valid_detections, crops, masks, boxes)):
        phase1_pred = phase1_preds[idx]
        phase1_probs = phase1_probs_batch[idx]

        if phase1_pred == "Healthy":
            final_pred = "Healthy"
            final_score = float(det["det_conf"]) * float(phase1_probs[0])
            stats["healthy"] += 1
            phase2_pred = None
            phase2_probs_list = [0.0, 0.0, 0.0, 0.0]
        else:
            stats["infected"] += 1
            phase2_pred = phase2_preds[idx]
            phase2_probs = phase2_probs_batch[idx]
            stage_id = int(np.argmax(phase2_probs))
            final_pred = PHASE2_CLASS_NAMES[stage_id]
            final_score = float(det["det_conf"]) * float(phase1_probs[1]) * float(phase2_probs[stage_id])
            phase2_probs_list = [float(p) for p in phase2_probs]

            if final_pred == "Ring":
                stats["ring"] += 1
            elif final_pred == "Trophozoite":
                stats["trophozoite"] += 1
            elif final_pred == "Schizont":
                stats["schizont"] += 1
            elif final_pred == "Gametocyte":
                stats["gametocyte"] += 1

        crop_b64 = array_to_base64_png(crop)
        mask_uint8 = (np.clip(mask, 0, 1) * 255).astype(np.uint8)
        mask_b64 = array_to_base64_png(np.stack([mask_uint8] * 3, axis=-1))
        overlay_b64 = create_mask_overlay(crop, mask, final_pred)

        cells_data.append({
            "id": len(cells_data),
            "bbox": int_box,
            "det_conf": round(float(det["det_conf"]), 4),
            "phase1_pred": phase1_pred,
            "phase1_prob_healthy": round(float(phase1_probs[0]), 4),
            "phase1_prob_infected": round(float(phase1_probs[1]), 4),
            "phase2_pred": phase2_pred,
            "phase2_probs": [round(p, 4) for p in phase2_probs_list],
            "final_pred": final_pred,
            "final_score": round(float(final_score), 4),
            "crop_base64": crop_b64,
            "mask_base64": mask_b64,
            "overlay_base64": overlay_b64,
        })

    stats["total_cells"] = len(cells_data)
    return {
        "filename": filename,
        "image_width": width,
        "image_height": height,
        "stats": stats,
        "cells": cells_data,
        "image_base64": array_to_base64_png(rgb_image),
    }

@app.post("/api/predict")
async def predict_images(
    files: List[UploadFile] = File(...),
    device_choice: str = Form("auto"),
):
    """Run standard inference on one or multiple uploaded images."""
    t0 = time.time()
    models = get_models(target_device=device_choice)
    results = []

    for file in files:
        try:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert("RGB")
            rgb_image = np.asarray(image)
            res = process_single_image(rgb_image, file.filename or "image.jpg", models)
            results.append(res)
        except Exception as e:
            print(f"Error processing {file.filename}: {e}")
            continue

    if not results:
        raise HTTPException(status_code=400, detail="Could not process any valid images.")

    elapsed = round(time.time() - t0, 2)
    return JSONResponse({
        "status": "success",
        "device": models["device"].type.upper(),
        "elapsed_seconds": elapsed,
        "results": results,
    })


@app.get("/api/sample-images")
async def list_sample_images():
    """List available sample images in sample_images/ directory."""
    sample_dir = Path("sample_images")
    if not sample_dir.exists():
        return {"samples": []}
    
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    samples = [f.name for f in sample_dir.iterdir() if f.is_file() and f.suffix.lower() in valid_exts]
    return {"samples": sorted(samples)}


@app.get("/api/sample-images/{filename}")
async def get_sample_image(filename: str):
    """Serve a sample image file."""
    file_path = Path("sample_images") / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Sample image not found")
    return FileResponse(file_path)


# Serve static files for frontend UI
static_dir = Path(__file__).parent / "static"
os.makedirs(static_dir, exist_ok=True)
app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
