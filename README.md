# Malaria Parasite Stage Recognition in Red Blood Cells

This repository implements a modular detect-segment-classify pipeline for malaria parasite stage recognition in red blood cells. The system localizes RBCs in full microscopic blood smear images, generates target-cell masks, and performs two-phase classification. This project is for research purposes only and is not intended for clinical diagnosis.

## Pipeline

![Pipeline overview](assets/pipeline_overview.png)

1. YOLO11n RBC detection
2. U-Net++ mask generation with an EfficientNet-B0 encoder
3. Phase 1 classification: Healthy vs Infected
4. Phase 2 classification: Ring / Trophozoite / Schizont / Gametocyte
5. End-to-end evaluation from full microscopic blood smear images

The detector is one joint-trained YOLO11n model trained on RecoPlasmodium, IML, and BBBC041. It is evaluated separately on each dataset test set.

## Repository Structure

```text
malaria-stage-recognition/
|-- configs/        # YAML experiment configs
|-- scripts/        # Training, evaluation, and pipeline entry points
|-- src/            # Detection, segmentation, classification, and pipeline code
|-- assets/         # README figures only
|-- data/           # Local datasets, ignored by git except data/README.md
|-- README.md
|-- requirements.txt
`-- .gitignore
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset Layout

Datasets and checkpoints are not included. See `data/README.md` for the expected dataset layout. YAML configs under `configs/` contain dataset, checkpoint, and output paths.

## Configuration

Experiments are controlled by YAML files under `configs/`.

Phase 1 and Phase 2 classification configs are separated by input representation and loss setting:

- `original_crop`
- `rgb_masked`
- `four_channel`
- `focal`
- `focal_supcon`

Detection config uses a joint training split for RecoPlasmodium, IML, and BBBC041. Detection evaluation config keeps separate test-set entries for each dataset.

## Training

Prepare joint detection data:

```bash
python scripts/prepare_joint_detection_data.py --config configs/detection/joint_yolo11n.yaml
```

Train detection:

```bash
python scripts/train_detection.py --config configs/detection/joint_yolo11n.yaml
```

Train segmentation:

```bash
python scripts/train_segmentation.py --config configs/segmentation/unetpp_effb0.yaml
```

Train Phase 1:

```bash
python scripts/train_phase1.py --config configs/phase1/four_channel_focal_supcon.yaml
```

Train Phase 2:

```bash
python scripts/train_phase2.py --config configs/phase2/rgb_masked_focal_supcon.yaml
```

## Evaluation

Evaluate detection:

```bash
python scripts/eval_detection.py --config configs/detection/eval_detection.yaml
```

Evaluate segmentation:

```bash
python scripts/eval_segmentation.py --config configs/segmentation/unetpp_effb0.yaml
```

Evaluate Phase 1:

```bash
python scripts/eval_phase1.py --config configs/phase1/four_channel_focal_supcon.yaml
```

Evaluate Phase 2:

```bash
python scripts/eval_phase2.py --config configs/phase2/rgb_masked_focal_supcon.yaml
```

Run the full pipeline:

```bash
python scripts/run_full_pipeline.py --config configs/pipeline/full_pipeline.yaml
```

## Web Demo

The web demo code is in `web_demo/` and uses `configs/pipeline/demo_config.yaml`. Model weights are intentionally not tracked in git. Place local weights at these paths before running the demo:

- `weights/detection/Reco_Detect.pt`
- `weights/segmentation/Unet++.pth`
- `weights/phase1/p1-fosup-cropmask.pth`
- `weights/phase2/p2_fosup_rgbmask.pth`

Run the demo from the repository root:

```bash
uvicorn web_demo.app:app --reload
```

Then open `http://127.0.0.1:8000`.

## Input Representations

- `original_crop`: RGB crop of the detected cell.
- `rgb_masked`: RGB crop multiplied by the binary cell mask.
- `four_channel`: RGB crop concatenated with the binary mask as a fourth channel.

## Loss Settings

- `focal`: smoothed focal loss for classification.
- `focal_supcon`: focal loss plus supervised contrastive loss during training.

For `focal_supcon`, the projection head is used only during training. Evaluation and full-pipeline inference use classification logits only.

## Results and Visualizations

### Phase 1 Classification

The Phase 1 classifier separates detected red blood cells into two groups: `Healthy` and `Infected`. The selected setting uses the Four-Channel Crop input with Focal Loss and SupCon.

![Phase 1 confusion matrix](assets/phase1_confusion_reco.png)

### Phase 2 Parasite Stage Classification

The Phase 2 classifier is applied only to infected cells. It distinguishes four parasite developmental stages: `Ring`, `Trophozoite`, `Schizont`, and `Gametocyte`. The selected setting uses the RGB Masked Crop input with Focal Loss and SupCon.

![Phase 2 confusion matrix](assets/phase2_confusion_reco.png)

### End-to-End Pipeline Evaluation

The end-to-end evaluation combines detection, mask generation, Phase 1 classification, and Phase 2 classification. The confusion matrix below summarizes the final prediction behavior of the complete pipeline on the RecoPlasmodium test set.

![End-to-end confusion matrix](assets/end_to_end_confusion_reco.png)

### RBC Detection Example

The following example shows the RBC detection stage on a full microscopic blood smear image. The detector localizes candidate red blood cells before they are cropped and passed to later stages.

![Sample detection](assets/sample_detection.png)

### Cell Mask Generation Example

The mask generation model estimates the target-cell region from each cropped RBC image. The predicted binary mask is then used to suppress irrelevant background regions.

![Sample mask generation](assets/sample_mask_generation.png)

### Input Representations

The classification stage compares three input representations: Original Crop, RGB Masked Crop, and Four-Channel Crop. These representations are used to study the effect of mask-guided input construction.

![Input representations](assets/input_representations.png)

### Full Pipeline Prediction Example

The final example illustrates the output of the full pipeline, where detected cells are assigned final labels after passing through the detection, segmentation, and two-phase classification stages.

![Sample pipeline prediction](assets/sample_pipeline_prediction.png)

## Medical Disclaimer

This project is for research purposes only and is not intended for clinical diagnosis.
