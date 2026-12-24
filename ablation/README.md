# LiT Benchmark Suite (single-file)

This folder contains several runnable scripts:

- `lit_bench.py` (GUI-only benchmark viewer with pipeline overlays)
- `lit_live_gui.py` (live inference GUI + GPIO, single model at a time)
- `run_ablation.py` (automated ablation study + plots + summary)
- `lit_label_gui.py` (manual ground-truth labeling GUI)
- `pi_gpio_server.py` (tiny HTTP GPIO server for remote control)

It supports:

- **GUI**: pick a video and overlay live predictions from selected pipelines.
- **Batch processing**: run a pipeline on a folder of sequences, save annotated videos + logs.
- **Evaluation**: aggregate logs and compute tables/figures (FP/FN by time, latency vs human labels, flicker).

## 0) Required files

Place these weight files next to `lit_bench.py`:

- `lighting_cnn_multi.pth` (final multi-head CNN; env + hazard)
- `lighting_cnn_classifier.pth` (CNN-48 env classifier)
- `lighting_classifier_smooth.pth` (ResNet env classifier)
- `light_relevance_cnn.pth` (TinyCNN relevance/hazard score)
- `car-front-back.pt` (YOLO)

## 1) Install

Create a venv and install:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_lit_bench.txt
```

Notes:
- If Tkinter is missing on Linux: `sudo apt-get install python3-tk`
- If `ultralytics` is hard to install on the Pi, skip YOLO pipelines.

## 2) Human labels format (interval labels)

Create a single JSON file (e.g. `labels.json`) that maps each video filename to **beam state intervals**.

Example:

```json
{
  "seq_001.mp4": [
    {"start": 0.0, "end": 5.2, "state": "high"},
    {"start": 5.2, "end": 12.7, "state": "low"},
    {"start": 12.7, "end": 30.0, "state": "high"}
  ],
  "seq_002.mp4": [
    {"start": 0.0, "end": 30.0, "state": "low"}
  ]
}
```

Allowed states: `off`, `low`, `high`.

Latency is computed **vs. human transitions**:
- HIGH→LOW (dimming) latency
- LOW→HIGH (recovery) latency

## 3) Pipelines (benchmark list)

### `final_multi`
Uses `lighting_cnn_multi.pth` directly:
- predicts env ∈ {off,low,high}
- predicts hazard ∈ {no_hazard,hazard}
- decision rule matches `inference_test.py`:
  - off→off
  - low→low
  - high→(hazard? low : high)

### `split_cnn+relevance`
Uses:
- env from `lighting_cnn_classifier.pth` (or `lighting_classifier_smooth.pth`)
- hazard score from `light_relevance_cnn.pth`
- decision rule:
  - day/off → off
  - dawn/dusk → low
  - night/high candidate → high only if hazard score < threshold

### `split_cnn+yolo_car`
Uses:
- env from lighting classifier
- hazard score from YOLO `car-front-back.pt`

Other available pipelines:
- `split_resnet+relevance` (ResNet TOD + relevance)
- `always_dim` (always LOW)
- `never_dim` (always HIGH)

## 4) Temporal smoothing configurations

You can benchmark any pipeline with simple temporal smoothing:

- `none` (no smoothing)
- `hold` (keep LOW for a short time after hazard)

## 5) GUI

### `lit_bench.py` (GUI-only)

Launches the benchmark GUI and allows opening any video (no CLI args required):

```bash
python lit_bench.py
```

The GUI shows:
- video frame
- current predicted beam state for each pipeline
- drag-to-crop inference area (use "Clear Crop" to reset)
- per-model best settings (if `ablation_artifacts/best_settings.json` exists)

### `lit_live_gui.py` (live + GPIO)

Runs a single model at a time with GPIO output. Select the model from a dropdown.

```bash
python lit_live_gui.py
```

### `run_ablation.py` (ablation study)

Runs the full ablation and writes plots + summary:

```bash
python run_ablation.py
```

Outputs: `ablation_artifacts/summary.md`, plots, metrics CSV/JSON, and best settings.

Ablation inputs are read from: `examples/ground truth videos/` (video files + `*_labels.csv`).

### `lit_label_gui.py` (manual GT)

Label a video by toggling LOW/HIGH/OFF states and export CSV:

```bash
python lit_label_gui.py
```

### `pi_gpio_server.py` (remote GPIO)

Run on the Pi to accept beam commands over HTTP:

```bash
python pi_gpio_server.py
```


## 6) Batch/Eval (legacy in lit_bench)

`lit_bench.py` was originally CLI-based for batch/eval. It is now GUI-only by default.
If batch/eval is needed, use `run_ablation.py` for automated analysis or re-enable the CLI
in `lit_bench.py`.

## 8) Troubleshooting video encoding

Default output is `AVI + MJPG` for maximum compatibility.

If MP4 is required:

```bash
python lit_bench.py batch ... --codec mp4v
```

(If the OpenCV build lacks certain codecs, MP4 playback may fail on some systems.)

## 9) Possible future additions

The following were removed to keep the evaluation simpler and easier to explain:
- Hits-in-window smoothing (hits threshold, min hits, window size)
- EMA hazard smoothing (EMA alpha)
- Dark-road brightness heuristic (dark luma threshold)

If needed later, these can be reintroduced as optional advanced settings.
