# Perception for Smart Bike Lights

## Overview

This project implements a vision-based perception pipeline for adaptive bicycle headlights. A convolutional neural network (CNN) classifies the current scene into beam states (`off`, `dim`, `high`) using BDD100K images and derived hazard cues. At deployment time, the model runs on a Raspberry Pi and drives GPIO pins to switch headlight modes while consuming a live ESP32-CAM video stream. The end goal is a safety-oriented, real-time lighting system that adapts to ambient illumination and traffic proximity without rider intervention. Prior experiments used the ACDC dataset; the current pipeline is trained on BDD100K, which provides broader scene diversity and stronger generalization.

### Comparison with state-of-the-art 

| Models | Core Network Output | Control Integration | Papers / Links |
|--------|---------------------|---------------------|----------------|
| **Ours** | 3 logits (off / low / high) | Direct mapping from image input to discrete beam state | — |
| NVIDIA AutoHighBeamNet | Segmentation masks with post-processing | Per-frame inference combined with temporal post-processing and an OEM policy layer | https://developer.nvidia.com/blog/dnn-based-perception-for-automatic-high-beam-control/ |
| NVIDIA LightSourceNet | 2D DNN output | Network inference followed by post-processing to produce binary automatic high-beam decisions | https://docs.nvidia.com/drive/driveworks-3.5/lightsourcenet_mainsection.html |
| PVDN (R-CNN + YOLO) | Bounding boxes and segmentation masks | Threshold-based control with hysteresis and safety margins | https://arxiv.org/pdf/2012.15376v2 |
| Bosch Intelligent Headlight Control | Matrix-based segment mask | Video input processed into object distance estimation, classification, segmentation, and final beam state | https://www.bosch-mobility.com/en/solutions/assistance-systems/intelligent-headlight-control/ |


## Current capabilities

- Beam state classification (Residual CNN v3.1): predicts `off`, `dim`, `high` directly from the scene.
- Training + evaluation pipeline: curves, confusion matrices, and annotated test samples are produced for each run.
- Model checkpoints: exported to `models/` for downstream deployment.

## Current Model (v3.1 Residual CNN)

- Architecture: `LightingResidualCNNGN` (base_width=48, blocks=2-2-2-2).
- Blocks: GroupNorm + SE + DropPath (stochastic depth).
- Output classes: `off`, `dim`, `high`.
- Training: class‑weighted cross‑entropy + label smoothing, EMA, warmup+cosine, AMP.

## Beam Class Mapping (Training Labels)

- `off` -> day
- `dim` -> night with car/bus/person/rider/truck
- `high` -> night with no car/bus/person/rider/truck

Hazard definition (from BDD100K boxes): min area fraction `0.004` and center‑x in `[0.20, 0.80]`.

## Key Contributions

- A lightweight, deployment‑ready beam classifier that runs in real time on edge devices.
- A dataset of **1979 real-world images (Day=743, Night=1219)** using the ESP32-CAM (dataset can be found in the submitted .zip file).
- A reproducible BDD100K‑based labeling pipeline that derives beam states from time‑of‑day + hazard cues.
- An end‑to‑end workflow that connects dataset preparation, training, testing, and live GPIO control.

## Reproducibility

- Dataset: BDD100K 100K images with per‑image JSON labels (train/val/test).
- Seed: `42` for data loading and model training (`model_train_single_v3-1_residual.py`).
- Hardware reference: NVIDIA A100 GPU, ~4 hours for full training including augmentation.
- Checkpoint and artifacts: saved in `models/` and `output/<run>/` with timestamped folders.
- Dependencies: pinned in `requirements.txt` (Python 3.11.9 used during training).

## Limitations And Scope

- Beam labels are **derived** from BDD attributes and hazard boxes, not manually curated beam annotations.
- Hazard definition is spatial and class‑based; it does not capture distance, intent, or occlusions.
- Live inference assumes a stable MJPEG stream and fixed GPIO wiring on Raspberry Pi.

## How To Run (Main Scripts)

### Environment Setup

1. Create a Python environment (recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

Compute note: training is compute intensive and performs many file operations. On an NVIDIA A100 GPU, a full run (including augmentation) takes roughly **4 hours**. Local CPU-only training is not recommended; use a GPU cluster or a GPU-enabled Colab runtime.

### Dataset Download (BDD100K)

1. Download **100K images** and **labels** from the official BDD100K download page: `https://bdd-data.berkeley.edu/download.html` (registration required). Dataset documentation is available at `https://www.bdd100k.com`.
2. Arrange the dataset in a standard BDD100K structure (images + per-sample JSON labels). The scripts expect per-image JSON label files, not the single mega JSON file.

Expected structure (example):
```
/path/to/bdd100k/
  images/100k/
    train/
    val/
    test/
  labels/100k/
    train/
    val/
    test/
```

Update these paths inside the scripts before running:
- `model_train_single_v3-1_residual.py` -> `IMAGE_BASE_DIR`, `LABEL_BASE_DIR`
- `model_test_v3-1.py` -> `IMAGE_BASE_DIR`, `LABEL_BASE_DIR`
- `utils/bdd_label_stats.py` -> `LABELS_ROOT_DIR`, `OUTPUT_DIR`

### Training (v3.1 Residual CNN)

Local run:
```bash
python3 model_train_single_v3-1_residual.py
```

FAU HPC Cluster (SLURM):
1. Edit the paths inside `slurm/trainv31.model` (e.g., `HPCVAULT`, output path, venv path).
2. Submit the job:
   ```bash
   sbatch slurm/trainv31.model
   ```

### Testing (Full Test Split)

Local run:
```bash
python3 model_test_v3-1.py \
  --model_path models/lighting_v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348.pth \
  --out_dir output/infer_v3_1
```

FAU HPC Cluster (SLURM):
1. Edit paths inside `slurm/inference.model`.
2. Submit the job:
   ```bash
   sbatch slurm/inference.model
   ```

### Live Inference (ESP32 + Raspberry Pi)

Purpose: Run the trained model on a live MJPEG stream and drive GPIO pins for headlight control.

Run with GPIO (Raspberry Pi):
```bash
python3 live_inference.py \
  --model_path models/lighting_v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348.pth \
  --stream_url http://<esp32-ip>:81/stream
```

Run without GPIO (any machine):
```bash
python3 live_inference.py \
  --model_path models/lighting_v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348.pth \
  --stream_url http://<mjpeg-stream-url> \
  --no_gpio
```

Notes:
- `--no_gpio` disables GPIO control and allows local testing.
- `--low_to_high_delay` can enforce a hold time before switching from low to high beam.
- The web UI is served on `http://<host>:8000/` with `/video` (MJPEG) and `/status` (JSON).

### Deployment (Raspberry Pi 5)

There is no special deployment workflow beyond the existing setup instructions. On a Pi 5, just clone the repo, install dependencies, and run live inference as described above.

Minimal sequence:
```bash
git clone <repo>
cd perception-for-smart-bike-lights
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 live_inference.py --model_path models/<checkpoint>.pth --stream_url http://<esp32-ip>:81/stream
```

Use `--no_gpio` if you want to validate the pipeline without hardware attached.

### Human Labeling UI (Ground-Truth Clips)

Purpose: Record short video clips while a human annotates beam state (`off`, `low`, `high`) for ablation and evaluation.

Run:
```bash
python3 human_labeler.py
```

Outputs:
- Videos saved to `ablation/videos/`
- Log entries saved to `ablation/record_log.csv`
Notes:
- If the stream IP changes, update `CAMERA_URL` in `human_labeler.py` (default `http://10.42.0.38:81/stream`).
- The UI is served on `http://<host>:7000/`.

### Ablation Live UI (Inference GUI)

Purpose: Run a live, GUI‑based inference view for ablation comparisons (single model at a time).

Run:
```bash
python3 ablation/lit_live_gui.py
```

Notes:
- Requires the ablation weights listed in `ablation/README.md`.
- GPIO control is integrated for Raspberry Pi setups; on non‑Pi systems it runs in GUI‑only mode.
- Tkinter is a system dependency (not a pip package). Install before running:
  - Ubuntu: `sudo apt-get install -y python3-tk`
  - macOS: `brew install python-tk` (Homebrew Python) or use the official Python installer which bundles Tk.
  - Windows: Tkinter ships with the official Python installer; re-run the installer and enable Tcl/Tk if missing.

## Legacy / Archived Scripts

Older training and inference code is preserved for reference and reproducibility:

Old inference scripts (deprecated):
- `old_inference_archive/runtime_controller.py`
- `old_inference_archive/inference_test.py`
- `old_inference_archive/live_classifier_withyolo.py`
- `old_inference_archive/live_classifier_withoutyolo.py`
- `old_inference_archive/live_classifier_testing.py`
- `old_inference_archive/live_multi_inference.py`

Old training scripts (deprecated):
- `old_trainingscript_archive/model_train_cnn.py`
- `old_trainingscript_archive/model_train_combined_pro.py`
- `old_trainingscript_archive/model_train_single_v3_residual.py`
- `old_trainingscript_archive/model_train_single_v3-2_residual.py`
- `old_trainingscript_archive/model_train_resnet.py`
- `old_trainingscript_archive/model_train_relevance.py`
- `old_trainingscript_archive/model_train_single_head.py`
- `old_trainingscript_archive/static_classifier.py`
- `old_trainingscript_archive/YOLO/yolo-model.py`
- `old_trainingscript_archive/YOLO/yolov8n.pt`

## Script Notes (Quick Differences)

Additional utilities and legacy scripts that are not part of the current training/eval loop:

- `utils/read_switch.py`: detects Raspberry Pi hardware and reads a physical toggle switch via `lgpio`; provides a fallback state on non‑Pi systems.
- `utils/laptop_camera_stream.py`: exposes a laptop webcam as an MJPEG stream (`/stream`) to emulate an ESP32‑CAM feed.
- `utils/twilight_autolabler.py`: heuristic brightness/sky-color filter that moves likely dawn/dusk images into a `twilight` folder.

Legacy inference scripts (pre‑v3.1 pipeline):

- `old_inference_archive/inference_test.py`: offline evaluation for the **multi‑head CNN** (`lighting_cnn_multi.pth`), writes annotated samples into `inference results/`.
- `old_inference_archive/live_multi_inference.py`: live camera inference using the **multi‑head CNN** with GPIO output and a lightweight MJPEG/status server.
- `old_inference_archive/live_classifier_withyolo.py`: live inference with illumination classifier + YOLO face/car detectors for hazard gating.
- `old_inference_archive/live_classifier_withoutyolo.py`: live inference without YOLO; uses a relevance CNN for hazard gating instead.
- `old_inference_archive/live_classifier_testing.py`: testing UI with streaming, logging, GPIO stubs, and YOLO/illumination integration.
- `old_inference_archive/runtime_controller.py`: ResNet‑based live controller with streaming UI and GPIO outputs (earlier generation).

Legacy training scripts (pre‑v3.1 pipeline):

- `old_trainingscript_archive/model_train_cnn.py`: simple CNN to classify day/twilight/night (`lighting_cnn_classifier.pth`).
- `old_trainingscript_archive/model_train_resnet.py`: ResNet18 day/twilight/night classifier (`lighting_classifier_smooth.pth`).
- `old_trainingscript_archive/model_train_combined_pro.py`: multi‑head CNN for environment + hazard labels (`lighting_cnn_multi.pth`).
- `old_trainingscript_archive/model_train_relevance.py`: TinyCNN for relevant vs. irrelevant hazard cues (`light_relevance_cnn.pth`).
- `old_trainingscript_archive/model_train_single_head.py`: single‑head beam classifier with weighted sampling (`lighting_cnn_mono_fixed.pth`).
- `old_trainingscript_archive/model_train_single_v3_residual.py`: v3 residual CNN baseline without drop‑path/warmup.
- `old_trainingscript_archive/model_train_single_v3-2_residual.py`: v3.2 residual CNN with same‑class mixup.
- `old_trainingscript_archive/YOLO/yolo-model.py`: quick YOLOv8n webcam test harness.

## Model And Hardware (v3.1 Residual CNN)

### Model Training Logic (`model_train_single_v3-1_residual.py`)

The training script builds a three-class beam classifier from BDD100K images and JSON labels:
- **Label derivation:** `off` if `timeofday == daytime`; `dim` if night and a hazard is present; `high` if night and no hazard is present.
- **Hazard definition:** any `{car, truck, rider, person, bus}` box with area fraction ≥ `0.004` and center-x in `[0.20, 0.80]`.
- **Architecture:** `LightingResidualCNNGN` with GroupNorm, SE blocks, and DropPath. Base width `48`, blocks `(2,2,2,2)`.
- **Optimization:** AdamW with warmup+cosine schedule, label smoothing, class-weighted CE, EMA, AMP, early stopping.
- **Class balancing:** oversamples the `high` class with index repetition (`HIGH_REPEAT_K = 3`).
- **Outputs:** checkpoints saved under `models/` and run artifacts saved under directories such as `output/v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348/`.

### Model Testing Logic (`model_test_v3-1.py`)

Purpose: Evaluate a trained checkpoint on the full test split and generate a report pack.

Key outputs in the specified output directory:
- `classification_report.txt`
- `metrics.json`
- `per_sample_predictions.csv`
- `confusion_matrix.png`
- `per_class_f1.png`, `per_class_precision.png`, `per_class_recall.png`
- `confidence_hist.png`, `reliability_diagram.png`
- `viz_random_10/` with annotated sample images

### Live Inference Logic (`live_inference.py`)

Purpose: Run the CNN on a live MJPEG stream and apply GPIO updates for headlight control.

Behavior:
- Loads checkpoint metadata (base width, blocks, DropPath, SE settings).
- Runs inference at a fixed interval (`--infer_interval`).
- Optionally enforces a **low-to-high delay** before allowing a beam upgrade.
- Exposes a FastAPI UI and status JSON endpoint.

### Hardware Wiring (ESP32 + Raspberry Pi GPIO)

GPIO pins used by default:
- `GPIO24` controls **off/on** (active-low).
- `GPIO25` controls **low/high** (active-high).

Circuit diagram:

![Circuit diagram](circuit_diagram.png)

Arduino/ESP32 code:
- `arduino/esp32_arduino_flash.cpp` configures the ESP32-CAM, starts a Wi-Fi AP, and exposes an MJPEG stream at `http://<esp32-ip>:81/stream`.

## Latest Run (v3.1 Residual CNN, 2026-01-21)

Training report snapshot from `output/v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348/training_report.csv`:

| Field | Value |
| --- | --- |
| Run dir | `output/v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348` |
| Model checkpoint | `models/lighting_v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348.pth` |
| Timestamp (UTC) | `2026-01-21T22:06:45.892540+00:00` |
| Version | `v3_1_residual_cnn_krep_cew_droppath_warmup` |
| Model arch | `LightingResidualCNN_GN_SE_DropPath_EMA` |
| Base width / blocks | `48 / [2, 2, 2, 2]` |
| Dropout / DropPath | `0.25 / 0.10` |
| Warmup epochs | `5` |
| AMP | `True` |
| LR / weight decay | `0.0003 / 0.003` |
| Label smoothing / EMA decay | `0.05 / 0.995` |
| High repeat k | `3` |
| Train size (base/effective) | `64828 / 76006` |
| Val / Test size | `9187 / 18482` |
| Class distribution (off/dim/high) | `36800 / 22439 / 5589` |
| Best val loss (CE) | `0.2810` |
| Test loss (CE) | `0.2852` |
| Test accuracy | `93.99%` |

Qualitative visuals (curves, confusion matrices, and annotated samples) are shown in the **Qualitative Results** section below.

## Ablation Suite (Quantitative Benchmarks)

The `ablation/` folder contains scripts for comparative evaluation across multiple pipelines:
- `ablation/lit_bench.py` GUI for visual pipeline comparison and overlays.
- `ablation/lit_live_gui.py` live inference GUI with GPIO control for one pipeline at a time.
- `ablation/run_ablation.py` automated ablation grid with plots and summary outputs.
- `ablation/lit_label_gui.py` manual labeling GUI for ground-truth intervals.
- `ablation/pi_gpio_server.py` lightweight HTTP GPIO bridge for remote control.
- `ablation/README.md` full usage notes and pipeline definitions.

Required weights for ablation (place next to the scripts in `ablation/`):
- `ablation/lighting_cnn_multi.pth`
- `ablation/lighting_cnn_classifier.pth`
- `ablation/lighting_classifier_smooth.pth`
- `ablation/light_relevance_cnn.pth`
- `ablation/car-front-back.pt`

Outputs:
- `ablation/ablation_artifacts/README.md`
- `ablation/ablation_artifacts/` (plots, CSVs, best settings)
- Optional trims in `ablation/ablation_trim.json`
- Ground-truth interval labels in `ablation/labels.json`

## Data Collection And Utilities

### `button_data/`

Contains annotation logs and image references from ESP32-based data collection:
- `button_data/button_log.csv` stores timestamps, image paths, and human-selected light states.

### `collection/video_snippet_collector.py`

Captures short pre/post-trigger frame sequences from a webcam, simulating a hardware switch:
- Buffers a few seconds before the trigger.
- Saves a timestamped frame sequence to `collection/snippets/`.
- Useful for targeted event sampling and lightweight dataset expansion.

### `utils/bdd_label_stats.py`

Scans BDD100K JSON labels and aggregates distributions:
- Per-image report: `bddlabel_stats_output/bdd_labels_per_image.csv`
- Aggregate report: `bddlabel_stats_output/bdd_labels_aggregation.csv`

These reports highlight class and attribute imbalances, guiding augmentation targets (e.g., boosting rare night or hazard conditions).

## Augmentation Pipelines

### `augmentations/cv_augmentation.py`

Classical augmentation for day/twilight/night balancing:
- Color transfer, gamma shifts, luminance constraints, and noise.
- Writes augmented samples under each class directory in an `augmented/` folder.

### `augmentations/flux_augmentation.py`

Diffusion-based augmentation for visual domain shifts:
- Uses `diffusers` and the **FLUX.1** image-to-image pipeline (also supports FLUX.2).
- Generates twilight and night variants from day scenes.
- Requires a Hugging Face token via `HUGGINGFACE_HUB_TOKEN` or `HF_TOKEN`.
- The same script can be adapted to Stable Diffusion by swapping the pipeline/model id.

These augmentations help rebalance underrepresented lighting conditions and improve generalization.

## Artifacts And Outputs

### Model Checkpoints (current examples)
- `models/lighting_v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348.pth`
- `models/lighting_v3_2_residual_cnn_krep_cew_mixup_20260121_183348.pth`
- `models/lighting_v3_residual_cnn_krep_cew_20260121_180558.pth`

### Archived And Auxiliary Model Weights
- `models/model_archive/lighting_v3_residual_20260121_104123.pth`
- `models/model_archive/lighting_cnn_multi.pth`
- `models/model_archive/lighting_cnn_classifier.pth`
- `models/model_archive/lighting_classifier_smooth.pth`
- `models/model_archive/light_relevance_cnn.pth`
- `models/model_archive/lighting_cnn_mono.pth`
- `models/model_archive/lighting_cnn_mono_fixed.pth`
- `models/model_archive/lighting_cnn_single_gn_ema_distance_v2.pth`
- `models/model_archive/car-front-back.pt`
- `models/model_archive/yolov8n-face.pt`

### Checkpoint Notes (How They Differ)

- `lighting_v3_1_residual_cnn_krep_cew_droppath_warmup_*.pth`: current single‑head residual CNN with DropPath, warmup+cosine schedule, EMA, AMP.
- `lighting_v3_2_residual_cnn_krep_cew_mixup_*.pth`: v3.2 residual CNN using **same‑class mixup** for robustness.
- `lighting_v3_residual_cnn_krep_cew_*.pth`: v3 residual CNN baseline (no DropPath/warmup).
- `lighting_v3_residual_20260121_104123.pth`: earlier v3 residual checkpoint before the v3.1 tweaks.
- `lighting_cnn_multi.pth`: multi‑head CNN that predicts environment + hazard separately (legacy pipeline).
- `lighting_cnn_classifier.pth`: compact CNN for day/twilight/night classification (illumination only).
- `lighting_classifier_smooth.pth`: ResNet18 illumination classifier (smoother, heavier than the compact CNN).
- `light_relevance_cnn.pth`: TinyCNN for relevant/irrelevant hazard cues.
- `lighting_cnn_mono.pth` / `lighting_cnn_mono_fixed.pth`: single‑head beam classifiers (fixed version uses stronger balancing/augmentation).
- `lighting_cnn_single_gn_ema_distance_v2.pth`: single‑head GN+EMA variant used in distance‑oriented experiments.
- `car-front-back.pt` / `yolov8n-face.pt`: YOLO weights for car/face detection in legacy inference.

### Training And Evaluation Outputs (current examples)
- `output/v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348/`
- `output/v3_2_residual_cnn_krep_cew_mixup_20260121_183348/`
- `output/v3_residual_cnn_krep_cew_20260121_180558/`
- `output/v3_residual_20260121_104123/`
- `output/infer_v3_1/`
- `output/lighting_single_v2_distance/`
- `output/21_01_25_op_archive/`
- `output/old_op_archive/`

### Label Statistics Outputs
- `bddlabel_stats_output/bdd_labels_per_image.csv`
- `bddlabel_stats_output/bdd_labels_aggregation.csv`

## Qualitative Results (Examples)

### Training And Confusion Matrices

| Training Curves (v3.1) | Validation Confusion Matrix (v3.1) |
| --- | --- |
| ![Training curves](output/v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348/training_curves.png) | ![Val confusion](output/v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348/confusion_matrix.png) |

| Test Confusion Matrix (v3.1) | Test Report Folder |
| --- | --- |
| ![Test confusion](output/infer_v3_1/confusion_matrix.png) | See `output/infer_v3_1/` for metrics, per‑sample CSV, and annotated images. |

### Sample Predictions (v3.1)

| Sample 00 | Sample 01 |
| --- | --- |
| ![sample_00](ablation/esp32_inference_samples/3.1/2-low.png) | ![sample_01](ablation/esp32_inference_samples/3.1/3-high.png) |

| Sample 02 | Sample 03 |
| --- | --- |
| ![sample_02](ablation/esp32_inference_samples/3.1/5-low.png) | ![sample_03](ablation/esp32_inference_samples/3.1/4-high.png) |

All samples are from our own collected data available in the submitted zip file.

## References

- BDD100K dataset: [link-1](https://bdd-data.berkeley.edu/download.html) and [link-2](https://www.bdd100k.com)
- [ACDC dataset by ETH Zurich](https://acdc.vision.ee.ethz.ch) (previous training baseline)
- Note on datasets: earlier iterations were supplemented by the ACDC Dataset and the following model was trained on our own collected data supplemented by ACDC [light_relevance_cnn.pth](models/model_archive/light_relevance_cnn.pth); the current system uses the BDD100K dataset and yields stronger results and is compressed into a single model.
