import csv
import logging
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Optional, Tuple

import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None
from flask import Flask, Response, jsonify, request

try:
    from PIL import Image
    import torchvision.transforms as transforms
    from torchvision import models
except Exception:
    Image = None
    transforms = None
    models = None


# Default camera source URL (update to match your device IP).
DEFAULT_SOURCE = "http://10.42.0.38:81/stream"
# Output directory for captured frames/logs.
DEFAULT_OUT_DIR = "button_data"

# Model checkpoints (update paths if needed).
ILLUMINATION_MODEL_PATH = "models/lighting_cnn_classifier.pth"
FACE_MODEL_PATH = "yolov8n-face.pt"
CAR_MODEL_PATH = "car-front-back.pt"

DEVICE = "cpu"

INFERENCE_INTERVAL_S = 0.5
SAVE_INTERVAL_S = 5.0
SAVE_ANNOTATED = False


MIN_HITS = 3
TIME_WINDOW_S = 3.0
DIM_HOLD_S = 5.0


USE_ILLUMINATION_GATING = True


GPIO_BEAM_PIN = 17
GPIO_POWER_PIN = 27
GPIO_BEAM_ACTIVE_HIGH = True
GPIO_POWER_ACTIVE_HIGH = True
GPIO_BEAM_LOGIC_INVERT = False
GPIO_POWER_LOGIC_INVERT = True
FORCE_POWER_ON: Optional[bool] = None
FORCE_BEAM_HIGH: Optional[bool] = None
ENABLE_GPIO = True
GPIO_MIN_SWITCH_INTERVAL_S = 0.5


FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000


RECORD_RAW = False
RECORD_ANNOTATED = False


PREVIEW_FPS = 10.0
PREVIEW_MAX_WIDTH = 640


RECORD_TARGET_FPS = 30.0
RECORD_MAX_CATCHUP_FRAMES = 5


CONFIG_LOCK = threading.Lock()
CONFIG: Dict[str, float] = {
    "base_rel_threshold": 0.45,
    "brightness_threshold": 1.0,
}


# Thread-safe read of dynamic thresholds.
def get_config() -> Dict[str, float]:
    with CONFIG_LOCK:
        return dict(CONFIG)


# Thread-safe update of dynamic thresholds.
def set_config(
    base_rel_threshold: Optional[float] = None,
    brightness_threshold: Optional[float] = None,
) -> Dict[str, float]:
    with CONFIG_LOCK:
        if base_rel_threshold is not None:
            CONFIG["base_rel_threshold"] = float(np.clip(base_rel_threshold, 0.0, 1.0))
        if brightness_threshold is not None:
            CONFIG["brightness_threshold"] = float(
                np.clip(brightness_threshold, 0.0, 1.0)
            )
        return dict(CONFIG)


# Compute normalized mean brightness from a BGR frame.
def compute_brightness(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean() / 255.0)


# Raise threshold in brighter scenes to reduce false triggers.
def compute_effective_threshold(
    base_thr: float, brightness_thr: float, brightness: float
) -> float:
    eps = 1e-6
    b = float(np.clip(brightness, 0.0, 1.0))
    bt = float(np.clip(brightness_thr, 0.0, 1.0))
    base = float(np.clip(base_thr, 0.0, 1.0))

    if b <= bt:
        return base

    ramp = (b - bt) / max(eps, (1.0 - bt))
    eff = base + ramp * (1.0 - base)
    return float(np.clip(eff, 0.0, 1.0))


LATEST_FRAME_BYTES: Optional[bytes] = None
LATEST_FRAME_LOCK = threading.Lock()

LATEST_METRICS: Dict[str, Any] = {}
LATEST_METRICS_LOCK = threading.Lock()

LOG_BUFFER: Deque[str] = deque(maxlen=500)
LOG_LOCK = threading.Lock()


# Keep recent log lines in memory for the web UI.
class MemoryLogHandler(logging.Handler):
    def emit(self, record):
        msg = self.format(record)
        with LOG_LOCK:
            LOG_BUFFER.append(msg)


logger = logging.getLogger("lit")
logger.setLevel(logging.INFO)
formatter = logging.Formatter(
    fmt="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"
)

console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)

memory_handler = MemoryLogHandler()
memory_handler.setFormatter(formatter)

logger.handlers = []
logger.addHandler(console_handler)
logger.addHandler(memory_handler)


try:
    from gpiozero import DigitalOutputDevice as _GPIODigitalOutputDevice

    GPIOZERO_AVAILABLE = True
except Exception:
    GPIOZERO_AVAILABLE = False
    _GPIODigitalOutputDevice = None


class _MockDigitalOutputDevice:
    def __init__(self, pin: int, active_high: bool = True):
        self.pin = int(pin)
        self.active_high = bool(active_high)
        self.state = False

    def on(self):
        self.state = True
        logger.info("Mock GPIO %d %s", self.pin, "HIGH" if self.active_high else "LOW")

    def off(self):
        self.state = False
        logger.info("Mock GPIO %d %s", self.pin, "LOW" if self.active_high else "HIGH")


class LightingCNN(nn.Module):
    def __init__(
        self, num_classes: int = 3, width: int = 48, dropout_rate: float = 0.0
    ):
        super().__init__()

        def block(in_ch, out_ch, stride):
            return nn.Sequential(
                nn.Conv2d(
                    in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
                ),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
                ),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(3, width, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            block(width, width * 2, stride=2),
            block(width * 2, width * 4, stride=2),
            block(width * 4, width * 4, stride=2),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(width * 4, num_classes),
        )

    # Forward pass to logits.
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 1),
        )

    # Forward pass to a single relevance score.
    def forward(self, x):
        return torch.sigmoid(self.net(x)).squeeze()


class RealTimeLightingClassifier:
    def __init__(self, model_path: str, device: str = "cpu"):
        if transforms is None or Image is None:
            raise RuntimeError(
                "torchvision + PIL are required for the illumination model"
            )
        self.device = torch.device(device)
        self.class_names = {0: "day", 1: "twilight", 2: "night"}
        self.model = self._load_model(model_path)
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    # Load the illumination classifier checkpoint.
    def _load_model(self, model_path: str) -> nn.Module:
        ckpt = torch.load(model_path, map_location=self.device)
        if not isinstance(ckpt, dict) or "model_state" not in ckpt:
            raise ValueError(
                "[Illum] Expected LightingCNN checkpoint with 'model_state'."
            )
        if ckpt.get("arch") not in (None, "LightingCNN"):
            raise ValueError(
                f"[Illum] Unexpected arch in checkpoint: {ckpt.get('arch')}"
            )

        width = int(ckpt.get("width", 48))
        num_classes = int(ckpt.get("num_classes", 3))
        model = LightingCNN(num_classes=num_classes, width=width, dropout_rate=0.0).to(
            self.device
        )
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        return model

    # Run a single inference on a BGR frame.
    def predict_frame(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        import torch.nn.functional as F

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        x = self.transform(pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out = self.model(x)
            probs = F.softmax(out, dim=1)
            conf, pred = torch.max(probs, 1)

        cid = int(pred.item())
        return {
            "class_id": cid,
            "class_name": self.class_names[cid],
            "confidence": float(conf.item()),
            "probabilities": probs[0].cpu().numpy(),
        }


class FaceDetector:
    def __init__(self, model_path: str, device: str = "cpu"):
        if YOLO is None:
            raise RuntimeError("ultralytics is required for FaceDetector")
        self.model = YOLO(model_path).to(device)

    # Detect faces with YOLO and return filtered boxes.
    def detect_faces(self, frame_bgr: np.ndarray) -> list:
        results = self.model(frame_bgr, verbose=False)[0]
        faces = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            width = max(1, x2 - x1)
            height = max(1, y2 - y1)
            aspect_ratio = height / float(width)
            if 0.9 <= aspect_ratio <= 1.5:
                faces.append(((x1, y1, x2, y2), conf))
        return faces


class CarDetector:
    def __init__(self, model_path: str, device: str = "cpu"):
        if YOLO is None:
            raise RuntimeError("ultralytics is required for CarDetector")
        self.model = YOLO(model_path).to(device)

    # Detect cars with YOLO and return boxes/labels.
    def detect_cars(self, frame_bgr: np.ndarray) -> list:
        results = self.model(frame_bgr, verbose=False)[0]
        cars = []
        names = self.model.names
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = (
                names[cls]
                if isinstance(names, (list, tuple))
                else names.get(cls, str(cls))
            )
            cars.append(((x1, y1, x2, y2), label, conf))
        return cars


@dataclass
class TemporalDecision:
    should_dim: bool
    hits: int
    triggered: bool
    hold_remaining_s: float


class TemporalSmoother:
    def __init__(self, min_hits: int, time_window_s: float, dim_hold_time_s: float):
        self.min_hits = int(min_hits)
        self.time_window_s = float(time_window_s)
        self.dim_hold_time_s = float(dim_hold_time_s)
        self.buf: Deque[Tuple[float, float, float]] = deque()
        self.dim_until: float = 0.0

    # Drop outdated scores outside the time window.
    def _prune(self, now_s: float) -> None:
        cutoff = now_s - self.time_window_s
        while self.buf and self.buf[0][0] < cutoff:
            self.buf.popleft()

    # Evaluate current decision without adding a new sample.
    def evaluate(self, now_s: float) -> TemporalDecision:
        now_s = float(now_s)
        self._prune(now_s)
        hits = sum(1 for (_t, s, thr) in self.buf if s >= thr)
        triggered = hits >= self.min_hits
        hold_remaining = max(0.0, self.dim_until - now_s)
        should_dim = triggered or (hold_remaining > 0.0)
        return TemporalDecision(
            bool(should_dim), int(hits), bool(triggered), float(hold_remaining)
        )

    # Add a new score and compute the updated decision.
    def update(self, score: float, thr_used: float, now_s: float) -> TemporalDecision:
        now_s = float(now_s)
        self.buf.append((now_s, float(score), float(thr_used)))
        self._prune(now_s)

        hits = sum(1 for (_t, s, thr) in self.buf if s >= thr)
        triggered = hits >= self.min_hits

        if triggered:
            self.dim_until = max(self.dim_until, now_s + self.dim_hold_time_s)

        hold_remaining = max(0.0, self.dim_until - now_s)
        should_dim = triggered or (hold_remaining > 0.0)
        return TemporalDecision(
            bool(should_dim), int(hits), bool(triggered), float(hold_remaining)
        )


class RPi5LEDController:
    def __init__(
        self,
        beam_pin: int = 17,
        power_pin: int = 27,
        enable_gpio: bool = True,
        beam_active_high: bool = True,
        power_active_high: bool = True,
        beam_logic_invert: bool = False,
        power_logic_invert: bool = False,
    ):
        self.beam_pin = int(beam_pin)
        self.power_pin = int(power_pin)
        self.beam_active_high = bool(beam_active_high)
        self.power_active_high = bool(power_active_high)
        self.beam_logic_invert = bool(beam_logic_invert)
        self.power_logic_invert = bool(power_logic_invert)
        self.enable_gpio = bool(enable_gpio and GPIOZERO_AVAILABLE)
        if self.enable_gpio and _GPIODigitalOutputDevice is not None:
            self.beam = _GPIODigitalOutputDevice(
                self.beam_pin, active_high=self.beam_active_high, initial_value=False
            )
            self.power = _GPIODigitalOutputDevice(
                self.power_pin, active_high=self.power_active_high, initial_value=False
            )
        else:
            self.beam = _MockDigitalOutputDevice(
                self.beam_pin, active_high=self.beam_active_high
            )
            self.power = _MockDigitalOutputDevice(
                self.power_pin, active_high=self.power_active_high
            )

    # Apply GPIO outputs for power/beam relays.
    def set_outputs(self, power_on: bool, beam_high: bool) -> None:
        if self.power_logic_invert:
            power_on = not power_on
        if self.beam_logic_invert:
            beam_high = not beam_high

        if FORCE_POWER_ON is not None:
            power_on = bool(FORCE_POWER_ON)
        if FORCE_BEAM_HIGH is not None:
            beam_high = bool(FORCE_BEAM_HIGH)
        if power_on:
            self.power.on()
        else:
            self.power.off()
        if beam_high:
            self.beam.on()
        else:
            self.beam.off()
        power_high = power_on if self.power_active_high else not power_on
        beam_high_level = beam_high if self.beam_active_high else not beam_high
        logger.info(
            "GPIO pin %d=%s, pin %d=%s",
            self.power_pin,
            "3.3V" if power_high else "0V",
            self.beam_pin,
            "3.3V" if beam_high_level else "0V",
        )

    # Reset GPIO pins on shutdown.
    def cleanup(self) -> None:
        try:
            self.power.off()
            self.beam.off()
        except Exception:
            pass


class LightController:
    def __init__(
        self,
        beam_pin: int = 17,
        power_pin: int = 27,
        enable_gpio: bool = True,
        beam_active_high: bool = True,
        power_active_high: bool = True,
        beam_logic_invert: bool = False,
        power_logic_invert: bool = False,
    ):
        self.state = "OFF"
        self.led = RPi5LEDController(
            beam_pin=beam_pin,
            power_pin=power_pin,
            enable_gpio=enable_gpio,
            beam_active_high=beam_active_high,
            power_active_high=power_active_high,
            beam_logic_invert=beam_logic_invert,
            power_logic_invert=power_logic_invert,
        )
        self._last_change_s = 0.0

    # Decide beam state based on illumination + relevance.
    def update(self, illumination_class: Optional[str], should_dim: bool) -> None:
        old = self.state
        if illumination_class == "day":
            self.state = "OFF"
        elif illumination_class == "twilight":
            self.state = "DIM"
        else:
            self.state = "DIM" if should_dim else "HIGH"
        if self.state != old:
            now = time.time()

            if (
                self.state != "DIM"
                and (now - self._last_change_s) < GPIO_MIN_SWITCH_INTERVAL_S
            ):
                self.state = old
                return
            if self.state == "OFF":
                power_on, beam_high = False, False
            elif self.state == "DIM":
                power_on, beam_high = True, False
            else:
                power_on, beam_high = True, True
            self.led.set_outputs(power_on=power_on, beam_high=beam_high)
            self._last_change_s = now

    # Force a safe beam state on error.
    def force_safe(self, safe_state: str = "DIM") -> None:
        self.state = safe_state
        if self.state == "OFF":
            power_on, beam_high = False, False
        elif self.state == "DIM":
            power_on, beam_high = True, False
        else:
            power_on, beam_high = True, True
        self.led.set_outputs(power_on=power_on, beam_high=beam_high)

    # Turn everything off on shutdown.
    def cleanup(self) -> None:
        self.led.set_outputs(power_on=False, beam_high=False)
        self.led.cleanup()


# Open a camera/stream source with a small buffer.
def _make_cap(src: Any) -> cv2.VideoCapture:
    if isinstance(src, str):
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(int(src))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


# Retry opening a camera/stream source with a timeout.
def _open_with_retry(
    src: Any, timeout_sec: float = 180.0, retry_interval: float = 5.0
) -> Tuple[Optional[cv2.VideoCapture], Any]:
    start = time.time()
    attempt = 0
    while (time.time() - start) < timeout_sec:
        attempt += 1
        logger.info("[Video] Attempt %d to open: %s", attempt, str(src))
        cap = _make_cap(src)
        if cap.isOpened():
            logger.info("[Video] Opened: %s", str(src))
            return cap, src
        cap.release()
        logger.warning(
            "[Video] Failed to open %s. Retrying in %.1fs...", str(src), retry_interval
        )
        time.sleep(retry_interval)
    logger.error("[Video] Could not open %s after %.1fs.", str(src), timeout_sec)
    return None, None


class VideoRecorder:
    def __init__(self, path: str, fps: float, frame_size: Tuple[int, int]):
        self.path = path
        self.fps = float(fps)
        self.frame_size = frame_size
        self._start_time: Optional[float] = None
        self._frames_written = 0
        os.makedirs(os.path.dirname(path), exist_ok=True)

        fourcc_mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(path, fourcc_mjpg, self.fps, self.frame_size)
        if not writer.isOpened():

            fourcc_xvid = cv2.VideoWriter_fourcc(*"XVID")
            writer = cv2.VideoWriter(path, fourcc_xvid, self.fps, self.frame_size)
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter at {path}")
        self.writer = writer
        logger.info("[Record] %s (fps=%.2f size=%s)", path, self.fps, self.frame_size)

    # Write a single frame to the video file.
    def write(self, frame_bgr: np.ndarray) -> None:
        self.writer.write(frame_bgr)

    # Write frames at target FPS, catching up if needed.
    def write_realtime(self, frame_bgr: np.ndarray, now_s: float) -> None:
        if self._start_time is None:
            self._start_time = float(now_s)
            self._frames_written = 0

        elapsed = max(0.0, float(now_s) - float(self._start_time))
        target_count = int(elapsed * self.fps)
        needed = target_count - self._frames_written
        if needed <= 0:
            return

        needed = min(needed, int(RECORD_MAX_CATCHUP_FRAMES))
        for _ in range(needed):
            self.writer.write(frame_bgr)
            self._frames_written += 1

    # Close the underlying VideoWriter.
    def close(self) -> None:
        try:
            self.writer.release()
        except Exception:
            pass


def _auto_record_path(out_dir: str, suffix: str) -> str:
    ts = time.strftime("%Y%m%d_%H%M%S")
    rec_dir = os.path.join(out_dir, "recordings")
    os.makedirs(rec_dir, exist_ok=True)
    return os.path.join(rec_dir, f"run_{ts}{suffix}.avi")


# Draw a compact HUD with latest metrics.
def draw_hud(frame: np.ndarray, metrics: Dict[str, Any]) -> np.ndarray:
    lines = []

    illum = metrics.get("illumination_class")
    illum_conf = metrics.get("illumination_confidence")
    if illum:
        lines.append(
            f"Illum: {illum} ({illum_conf:.0%})"
            if illum_conf is not None
            else f"Illum: {illum}"
        )

    b = metrics.get("brightness")
    if b is not None:
        lines.append(f"Brightness: {b:.2f}")

    score = metrics.get("relevance_score")
    eff_thr = metrics.get("effective_threshold")
    if score is not None and eff_thr is not None:
        lines.append(f"Rel: {score:.2f} (thr {eff_thr:.2f})")
    elif score is not None:
        lines.append(f"Rel: {score:.2f}")

    hits = metrics.get("hits_in_window")
    hold = metrics.get("hold_remaining_s")
    if hits is not None:
        lines.append(f"Hits: {hits}")
    if hold is not None:
        lines.append(f"Hold: {hold:.1f}s")

    if not lines:
        return frame

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thick = 1
    pad = 8
    line_h = 18

    w = 0
    for ln in lines:
        (tw, _), _ = cv2.getTextSize(ln, font, scale, thick)
        w = max(w, tw)
    panel_w = w + 2 * pad
    panel_h = pad + len(lines) * line_h + pad

    x0, y0 = 10, 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    y = y0 + pad + 14
    for ln in lines:
        cv2.putText(
            frame, ln, (x0 + pad, y), font, scale, (255, 255, 255), thick, cv2.LINE_AA
        )
        y += line_h

    return frame


# Create CSV header if file does not yet exist.
def ensure_csv_header(csv_path: str, header: Tuple[str, ...]) -> None:
    if os.path.isfile(csv_path):
        return
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(list(header))


# Append a single row to the CSV log.
def append_csv_row(csv_path: str, row: Tuple[Any, ...]) -> None:
    with open(csv_path, "a", newline="") as f:
        csv.writer(f).writerow(list(row))


# Main loop: capture frames, run inference, update GPIO, log results.
def run_live_capture() -> None:
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS", "timeout;15000000|stimeout;15000000"
    )

    out_dir = DEFAULT_OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    os.environ["LIT_OUT_DIR"] = out_dir

    csv_path = os.path.join(out_dir, "button_log.csv")
    ensure_csv_header(
        csv_path,
        header=(
            "timestamp_ms",
            "image_filename",
            "illumination_class",
            "illumination_conf",
            "brightness",
            "base_rel_threshold",
            "brightness_threshold",
            "effective_threshold",
            "relevance_score",
            "hit",
            "hits_in_window",
            "triggered",
            "hold_remaining_s",
            "should_dim",
            "light_state",
        ),
    )

    illum_model: Optional[RealTimeLightingClassifier] = None
    if os.path.isfile(ILLUMINATION_MODEL_PATH):
        try:
            illum_model = RealTimeLightingClassifier(
                ILLUMINATION_MODEL_PATH, device=DEVICE
            )
            logger.info("[Illum] Enabled: %s", ILLUMINATION_MODEL_PATH)
        except Exception as e:
            logger.error(
                "[Illum] Failed to load (%s). Disabling. Error: %s",
                ILLUMINATION_MODEL_PATH,
                e,
            )
            illum_model = None
    else:
        logger.warning(
            "[Illum] Path not found (%s). Gating disabled.", ILLUMINATION_MODEL_PATH
        )

    face_detector: Optional[FaceDetector] = None
    car_detector: Optional[CarDetector] = None
    if YOLO is None:
        logger.error("[YOLO] ultralytics not available. Dimming disabled.")
    else:
        if os.path.isfile(FACE_MODEL_PATH):
            try:
                face_detector = FaceDetector(FACE_MODEL_PATH, device=DEVICE)
                logger.info("[YOLO] Face enabled: %s", FACE_MODEL_PATH)
            except Exception as e:
                logger.error(
                    "[YOLO] Face load failed (%s). Disabling. Error: %s",
                    FACE_MODEL_PATH,
                    e,
                )
                face_detector = None
        else:
            logger.warning("[YOLO] Face model not found (%s).", FACE_MODEL_PATH)

        if os.path.isfile(CAR_MODEL_PATH):
            try:
                car_detector = CarDetector(CAR_MODEL_PATH, device=DEVICE)
                logger.info("[YOLO] Car enabled: %s", CAR_MODEL_PATH)
            except Exception as e:
                logger.error(
                    "[YOLO] Car load failed (%s). Disabling. Error: %s",
                    CAR_MODEL_PATH,
                    e,
                )
                car_detector = None
        else:
            logger.warning("[YOLO] Car model not found (%s).", CAR_MODEL_PATH)
    smoother = TemporalSmoother(
        min_hits=MIN_HITS, time_window_s=TIME_WINDOW_S, dim_hold_time_s=DIM_HOLD_S
    )
    smoother_lock = threading.Lock()

    light = LightController(
        beam_pin=GPIO_BEAM_PIN,
        power_pin=GPIO_POWER_PIN,
        enable_gpio=ENABLE_GPIO,
        beam_active_high=GPIO_BEAM_ACTIVE_HIGH,
        power_active_high=GPIO_POWER_ACTIVE_HIGH,
        beam_logic_invert=GPIO_BEAM_LOGIC_INVERT,
        power_logic_invert=GPIO_POWER_LOGIC_INVERT,
    )

    cap, _ = _open_with_retry(DEFAULT_SOURCE, timeout_sec=180, retry_interval=5)
    if cap is None:
        logger.error("[Video] Could not open source. Exiting.")
        return

    raw_rec: Optional[VideoRecorder] = None
    ann_rec: Optional[VideoRecorder] = None
    frame_size: Optional[Tuple[int, int]] = None

    if RECORD_RAW:
        raw_path = _auto_record_path(out_dir, suffix="")
        raw_rec = None
    else:
        raw_path = ""

    if RECORD_ANNOTATED:
        ann_path = _auto_record_path(out_dir, suffix="_ann")
        ann_rec = None
    else:
        ann_path = ""

    inference_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=1)
    stop_event = threading.Event()
    shared_lock = threading.Lock()

    shared: Dict[str, Any] = {
        "illum": None,
        "brightness": None,
        "base_thr": None,
        "bright_thr": None,
        "eff_thr": None,
        "rel_score": None,
        "temporal": None,
        "light_state": light.state,
        "last_infer_wall_s": 0.0,
    }

    def inference_worker() -> None:
        while not stop_event.is_set():
            try:
                frame = inference_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            now = time.time()
            try:

                cfg = get_config()
                base_thr = float(cfg["base_rel_threshold"])
                bright_thr = float(cfg["brightness_threshold"])

                brightness = compute_brightness(frame)
                eff_thr = compute_effective_threshold(base_thr, bright_thr, brightness)

                illum_pred = (
                    illum_model.predict_frame(frame)
                    if illum_model is not None
                    else None
                )
                faces = (
                    face_detector.detect_faces(frame)
                    if face_detector is not None
                    else []
                )
                cars = (
                    car_detector.detect_cars(frame) if car_detector is not None else []
                )
                face_conf = max((conf for (_box, conf) in faces), default=0.0)
                car_front_conf = max(
                    (conf for (_box, label, conf) in cars if "front" in label),
                    default=0.0,
                )
                rel_score = float(max(face_conf, car_front_conf))

                with smoother_lock:
                    temporal = smoother.update(
                        score=rel_score, thr_used=eff_thr, now_s=now
                    )

                illum_class = illum_pred["class_name"] if illum_pred else None
                illum_class_for_decision = (
                    illum_class if USE_ILLUMINATION_GATING else None
                )
                light.update(
                    illumination_class=illum_class_for_decision,
                    should_dim=temporal.should_dim,
                )

                with shared_lock:
                    shared["illum"] = illum_pred
                    shared["brightness"] = brightness
                    shared["base_thr"] = base_thr
                    shared["bright_thr"] = bright_thr
                    shared["eff_thr"] = eff_thr
                    shared["rel_score"] = float(rel_score)
                    shared["temporal"] = temporal
                    shared["light_state"] = light.state
                    shared["last_infer_wall_s"] = now

                with LATEST_METRICS_LOCK:
                    LATEST_METRICS.update(
                        {
                            "ts": now,
                            "illumination_class": (
                                illum_pred["class_name"] if illum_pred else None
                            ),
                            "illumination_confidence": (
                                illum_pred["confidence"] if illum_pred else None
                            ),
                            "brightness": float(brightness),
                            "base_rel_threshold": float(base_thr),
                            "brightness_threshold": float(bright_thr),
                            "effective_threshold": float(eff_thr),
                            "relevance_score": float(rel_score),
                            "hits_in_window": temporal.hits,
                            "triggered": temporal.triggered,
                            "hold_remaining_s": temporal.hold_remaining_s,
                            "should_dim": temporal.should_dim,
                            "light_state": light.state,
                        }
                    )

            except Exception as e:
                logger.error("[Inference] Error: %s", e)
                try:
                    light.force_safe("DIM")
                except Exception:
                    pass
            finally:
                inference_queue.task_done()

    worker = threading.Thread(target=inference_worker, daemon=True)
    worker.start()

    last_infer_request = 0.0
    last_save_time = 0.0
    consecutive_fail = 0
    last_ok_time = time.time()
    last_preview_time = 0.0
    preview_interval = 1.0 / max(1.0, float(PREVIEW_FPS))

    logger.info("[Main] Live capture started. Saving to: %s", out_dir)
    logger.info("[Main] Flask UI -> http://%s:%d", FLASK_HOST, FLASK_PORT)
    logger.info(
        "[Main] Presentation UI -> http://%s:%d/control", FLASK_HOST, FLASK_PORT
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                consecutive_fail += 1
                if consecutive_fail >= 10 or (time.time() - last_ok_time) > 1.0:
                    logger.warning("[Video] Read stall -> reconnecting...")
                    cap.release()
                    cap, _ = _open_with_retry(
                        DEFAULT_SOURCE, timeout_sec=180, retry_interval=5
                    )
                    if cap is None:
                        logger.error("[Video] Reconnect failed. Exiting.")
                        break
                    consecutive_fail = 0
                    last_ok_time = time.time()
                time.sleep(0.05)
                continue

            consecutive_fail = 0
            last_ok_time = time.time()

            if frame_size is None:
                h, w = frame.shape[:2]
                frame_size = (w, h)
                if RECORD_RAW:
                    raw_rec = VideoRecorder(
                        raw_path, fps=RECORD_TARGET_FPS, frame_size=frame_size
                    )
                if RECORD_ANNOTATED:
                    ann_rec = VideoRecorder(
                        ann_path, fps=RECORD_TARGET_FPS, frame_size=frame_size
                    )

            now = time.time()

            if (now - last_infer_request) >= INFERENCE_INTERVAL_S:
                try:
                    inference_queue.put_nowait(frame.copy())
                    last_infer_request = now
                except queue.Full:
                    pass

            with shared_lock:
                illum_pred = shared["illum"]
                brightness = shared["brightness"]
                eff_thr = shared["eff_thr"]
                rel_score = shared["rel_score"]
                temporal = shared["temporal"]
                light_state = shared["light_state"]
                base_thr = shared["base_thr"]
                bright_thr = shared["bright_thr"]

            with smoother_lock:
                temporal_live = smoother.evaluate(now)

            metrics = {
                "illumination_class": illum_pred["class_name"] if illum_pred else None,
                "illumination_confidence": (
                    illum_pred["confidence"] if illum_pred else None
                ),
                "brightness": brightness,
                "effective_threshold": eff_thr,
                "relevance_score": rel_score,
                "hits_in_window": temporal_live.hits if temporal_live else None,
                "hold_remaining_s": (
                    temporal_live.hold_remaining_s if temporal_live else None
                ),
                "light_state": light_state,
            }

            need_preview = (now - last_preview_time) >= preview_interval
            need_annotated = (
                need_preview
                or (ann_rec is not None)
                or (SAVE_ANNOTATED and (now - last_save_time) >= SAVE_INTERVAL_S)
            )
            annotated = None
            if need_annotated:
                annotated = draw_hud(frame.copy(), metrics)

            if RECORD_RAW:
                if raw_rec is not None:
                    raw_rec.write_realtime(frame, now_s=now)
            if RECORD_ANNOTATED:
                if annotated is None:
                    annotated = draw_hud(frame.copy(), metrics)
                if ann_rec is not None:
                    ann_rec.write_realtime(annotated, now_s=now)

            if SAVE_INTERVAL_S > 0 and (now - last_save_time) >= SAVE_INTERVAL_S:
                ts_ms = int(now * 1000)
                img_name = f"frame_{ts_ms}.jpg"
                img_path = os.path.join(out_dir, img_name)

                if SAVE_ANNOTATED:
                    if annotated is None:
                        annotated = draw_hud(frame.copy(), metrics)
                    img_to_save = annotated
                else:
                    img_to_save = frame
                try:
                    cv2.imwrite(img_path, img_to_save)
                except Exception as e:
                    logger.error("[Save] Failed to write %s: %s", img_path, e)

                hit = 0
                if (rel_score is not None) and (eff_thr is not None):
                    hit = int(float(rel_score) >= float(eff_thr))

                append_csv_row(
                    csv_path,
                    row=(
                        ts_ms,
                        img_name,
                        illum_pred["class_name"] if illum_pred else "",
                        f"{illum_pred['confidence']:.6f}" if illum_pred else "",
                        f"{float(brightness):.6f}" if brightness is not None else "",
                        f"{float(base_thr):.6f}" if base_thr is not None else "",
                        f"{float(bright_thr):.6f}" if bright_thr is not None else "",
                        f"{float(eff_thr):.6f}" if eff_thr is not None else "",
                        f"{float(rel_score):.6f}" if rel_score is not None else "",
                        hit,
                        temporal.hits if temporal else "",
                        int(temporal.triggered) if temporal else "",
                        (
                            f"{temporal_live.hold_remaining_s:.3f}"
                            if temporal_live
                            else ""
                        ),
                        int(temporal_live.should_dim) if temporal_live else "",
                        light_state,
                    ),
                )

                last_save_time = now

            if need_preview:
                if annotated is None:
                    annotated = draw_hud(frame.copy(), metrics)
                preview_frame = annotated
                if PREVIEW_MAX_WIDTH and preview_frame.shape[1] > PREVIEW_MAX_WIDTH:
                    scale = PREVIEW_MAX_WIDTH / float(preview_frame.shape[1])
                    new_h = int(preview_frame.shape[0] * scale)
                    preview_frame = cv2.resize(
                        preview_frame,
                        (PREVIEW_MAX_WIDTH, new_h),
                        interpolation=cv2.INTER_AREA,
                    )
                ok2, buf = cv2.imencode(
                    ".jpg", preview_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
                )
                if ok2:
                    global LATEST_FRAME_BYTES
                    with LATEST_FRAME_LOCK:
                        LATEST_FRAME_BYTES = buf.tobytes()
                    last_preview_time = now

    finally:
        stop_event.set()
        try:
            worker.join(timeout=1.0)
        except Exception:
            pass

        try:
            if raw_rec is not None:
                raw_rec.close()
            if ann_rec is not None:
                ann_rec.close()
        except Exception:
            pass

        try:
            cap.release()
        except Exception:
            pass

        try:
            light.cleanup()
        except Exception:
            pass


app = Flask(__name__)


# Yield the latest frame from memory as MJPEG.
def mjpeg_generator():
    while True:
        with LATEST_FRAME_LOCK:
            fb = LATEST_FRAME_BYTES
        if fb is None:
            time.sleep(0.1)
            continue
        yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + fb + b"\r\n")


# MJPEG streaming endpoint.
@app.route("/video")
def video():
    return Response(
        mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


# Single latest-frame endpoint.
@app.route("/frame")
def frame():
    with LATEST_FRAME_LOCK:
        fb = LATEST_FRAME_BYTES
    if fb is None:
        return "No frame yet", 503
    return Response(fb, mimetype="image/jpeg")


# Expose recent log lines to the UI.
@app.route("/logs")
def logs():
    with LOG_LOCK:
        return jsonify({"lines": list(LOG_BUFFER)})


# Latest metrics endpoint.
@app.route("/metrics")
def metrics():
    with LATEST_METRICS_LOCK:
        return jsonify(dict(LATEST_METRICS))


# Simple status endpoint for saved image count + metrics.
@app.route("/status")
def status():
    out_dir = os.environ.get("LIT_OUT_DIR", DEFAULT_OUT_DIR)
    try:
        count = sum(1 for n in os.listdir(out_dir) if n.lower().endswith(".jpg"))
    except FileNotFoundError:
        count = 0
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

    with LATEST_METRICS_LOCK:
        m = dict(LATEST_METRICS)

    return jsonify({"ok": True, "image_count": count, "metrics": m})


# Get/update runtime thresholds.
@app.route("/config", methods=["GET", "POST"])
def config():
    if request.method == "GET":
        return jsonify(get_config())

    data = request.get_json(silent=True) or {}
    base_thr = data.get("base_rel_threshold", None)
    bright_thr = data.get("brightness_threshold", None)

    try:
        base_thr_f = float(base_thr) if base_thr is not None else None
    except Exception:
        base_thr_f = None

    try:
        bright_thr_f = float(bright_thr) if bright_thr is not None else None
    except Exception:
        bright_thr_f = None

    new_cfg = set_config(
        base_rel_threshold=base_thr_f, brightness_threshold=bright_thr_f
    )
    return jsonify(new_cfg)


# Web UI for metrics/logs/preview.
@app.route("/")
def index():

    return """
<!doctype html>
<html>
  <head>
    <meta charset="utf-8"/>
    <meta name="viewport" content="width=device-width, initial-scale=1"/>
    <title>LiT – Smart Bike Light</title>
    <style>
      body{font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial;margin:16px;background:#0b1020;color:#e9eefc}
      .muted{color:#a9b4d6}
      code{color:#26e6ff}
      .row{display:flex;gap:12px;flex-wrap:wrap}
      .card{border:1px solid rgba(255,255,255,.12);border-radius:12px;padding:12px;background:rgba(255,255,255,.04);min-width:260px;flex:1}
      img{max-width:100%;border-radius:12px;border:1px solid rgba(255,255,255,.12)}
      .k{display:grid;grid-template-columns:180px 1fr;gap:6px 10px;font-size:14px}
      .logs{height:240px;overflow:auto;white-space:pre-wrap;font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;font-size:12px;background:rgba(0,0,0,.35);padding:10px;border-radius:12px;border:1px solid rgba(255,255,255,.12)}
      a{color:#a78bfa;text-decoration:none}
      a:hover{text-decoration:underline}
    </style>
  </head>
  <body>
    <h1 style="margin:0 0 8px 0;">LiT – Smart Bike Light</h1>
    <div class="muted" style="margin-bottom:12px;">
      UI: <code>/</code> &nbsp;|&nbsp;
      Frame: <code>/frame</code> &nbsp;|&nbsp;
      MJPEG: <code>/video</code> &nbsp;|&nbsp;
      Metrics: <code>/metrics</code> &nbsp;|&nbsp;
      <a href="/control">Presentation UI</a>
    </div>

    <div class="row">
      <div class="card">
        <div class="muted">Images saved</div>
        <div style="font-size:44px;font-weight:800" id="count">—</div>
        <div class="muted" id="updated">—</div>
      </div>

      <div class="card">
        <div class="muted" style="margin-bottom:8px;">Current metrics</div>
        <div class="k">
          <div class="muted">Light state</div><div id="light_state">—</div>
          <div class="muted">Illumination</div><div id="illum">—</div>
          <div class="muted">Brightness</div><div id="bri">—</div>
          <div class="muted">Rel score</div><div id="rel">—</div>
          <div class="muted">Effective thr</div><div id="thr">—</div>
          <div class="muted">Hits</div><div id="hits">—</div>
          <div class="muted">Hold</div><div id="hold">—</div>
        </div>
      </div>
    </div>

    <div class="row" style="margin-top:12px;">
      <div class="card">
        <div class="muted" style="margin-bottom:8px;">Last frame (Pi buffer)</div>
        <img id="img" src="/frame" alt="frame"/>
      </div>
      <div class="card">
        <div class="muted" style="margin-bottom:8px;">Logs (last 500 lines)</div>
        <div class="logs" id="logs">Loading…</div>
      </div>
    </div>

    <script>
      async function refresh(){
        try{
          const r = await fetch('/status', {cache:'no-store'});
          const j = await r.json();
          if(!j.ok) throw new Error(j.error||'status error');

          document.getElementById('count').textContent = j.image_count;
          const t = new Date();
          document.getElementById('updated').textContent = 'Updated ' + t.toLocaleTimeString();

          const m = j.metrics || {};
          document.getElementById('light_state').textContent = m.light_state ?? '—';
          document.getElementById('illum').textContent = m.illumination_class ? (m.illumination_class + ' ' + Math.round((m.illumination_confidence||0)*100) + '%') : '—';
          document.getElementById('bri').textContent = (m.brightness!=null) ? m.brightness.toFixed(3) : '—';
          document.getElementById('rel').textContent = (m.relevance_score!=null) ? m.relevance_score.toFixed(3) : '—';
          document.getElementById('thr').textContent = (m.effective_threshold!=null) ? m.effective_threshold.toFixed(3) : '—';
          document.getElementById('hits').textContent = (m.hits_in_window!=null) ? m.hits_in_window : '—';
          document.getElementById('hold').textContent = (m.hold_remaining_s!=null) ? (m.hold_remaining_s.toFixed(1) + 's') : '—';

          document.getElementById('img').src = '/frame?ts=' + Date.now();

          const lr = await fetch('/logs', {cache:'no-store'});
          const lj = await lr.json();
          document.getElementById('logs').textContent = (lj.lines || []).join('\\n');
          const el = document.getElementById('logs');
          el.scrollTop = el.scrollHeight;
        }catch(e){
          document.getElementById('updated').textContent = 'Error: ' + e;
        }
      }
      refresh();
      setInterval(refresh, 2000);
    </script>
  </body>
</html>
"""


# Presentation-mode UI for live control.
@app.route("/control")
def control():

    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
  <title>LiT – Live Control</title>
  <style>
    :root{
      --bg1:#070b16;
      --bg2:#0b1020;
      --card: rgba(255,255,255,.06);
      --border: rgba(255,255,255,.12);
      --text:#e9eefc;
      --muted:#a9b4d6;
      --cyan:#26e6ff;
      --purple:#a78bfa;
      --amber:#fbbf24;
      --red:#fb7185;
      --green:#34d399;
    }
    *{box-sizing:border-box}
    body{
      margin:0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial;
      color: var(--text);
      background:
        radial-gradient(1200px 700px at 20% -10%, rgba(38,230,255,.18), transparent 60%),
        radial-gradient(1000px 600px at 110% 10%, rgba(167,139,250,.16), transparent 55%),
        linear-gradient(180deg, var(--bg1), var(--bg2));
      min-height:100vh;
      padding: 18px 16px 22px;
    }
    .wrap{max-width: 1180px; margin:0 auto;}
    .top{
      display:flex; align-items:flex-end; justify-content:space-between; gap:14px;
      margin-bottom: 14px;
    }
    h1{margin:0; font-size: 20px; letter-spacing:.2px;}
    .sub{color:var(--muted); font-size:13px;}
    .pill{
      border: 1px solid var(--border);
      background: rgba(255,255,255,.05);
      border-radius: 999px;
      padding: 8px 12px;
      font-size: 12px;
      color: var(--muted);
      white-space:nowrap;
    }

    .grid{
      display:grid;
      grid-template-columns: 320px 1fr 320px;
      gap: 12px;
      align-items: stretch;
    }
    @media (max-width: 980px){
      .grid{grid-template-columns: 1fr; }
    }
    .card{
      border: 1px solid var(--border);
      background: var(--card);
      border-radius: 18px;
      padding: 14px;
      box-shadow: 0 14px 34px rgba(0,0,0,.35);
      overflow:hidden;
    }
    .card h2{
      margin:0 0 10px 0;
      font-size: 14px;
      letter-spacing:.2px;
      color: var(--text);
      display:flex; align-items:center; gap:8px;
    }
    .dot{width:10px;height:10px;border-radius:999px;display:inline-block;box-shadow:0 0 0 4px rgba(255,255,255,.06);}
    .dot.cyan{background:var(--cyan)}
    .dot.purple{background:var(--purple)}
    .dot.amber{background:var(--amber)}

    .sliderRow{margin: 12px 0 16px;}
    .labelRow{
      display:flex; align-items:baseline; justify-content:space-between;
      gap:10px; margin-bottom:8px;
    }
    .label{color:var(--muted); font-size:12px;}
    .value{font-size: 13px; font-weight:700;}
    input[type=range]{width:100%;}
    .help{color:var(--muted); font-size:12px; line-height:1.4}

    .videoWrap{
      display:flex;
      flex-direction:column;
      gap: 10px;
      height: 100%;
    }
    .videoBox{
      border:1px solid rgba(255,255,255,.12);
      border-radius: 18px;
      overflow:hidden;
      background: rgba(0,0,0,.35);
      position:relative;
      flex: 1;
      min-height: 360px;
    }
    .videoBox img{
      width:100%;
      height:100%;
      object-fit: cover;
      display:block;
    }
    .hudBar{
      display:flex; flex-wrap:wrap; gap:10px;
      justify-content:space-between;
      border:1px solid rgba(255,255,255,.10);
      background: rgba(0,0,0,.20);
      border-radius: 16px;
      padding: 10px 12px;
    }
    .kv{
      display:flex; flex-direction:column; gap:2px;
      min-width: 120px;
    }
    .k{color:var(--muted); font-size:11px;}
    .v{font-weight:800; font-size:14px;}

    /* Headlight visual */
    .lightStage{
      display:flex;
      align-items:center;
      justify-content:center;
      padding: 10px 0 2px;
    }
    .lamp{
      width: 210px;
      height: 130px;
      border-radius: 26px;
      border: 1px solid rgba(255,255,255,.14);
      background: rgba(255,255,255,.04);
      position: relative;
      box-shadow: inset 0 0 0 1px rgba(255,255,255,.06);
      overflow:hidden;
    }
    .lamp::before{
      content:"";
      position:absolute;
      inset: 14px 14px 44px 14px;
      border-radius: 18px;
      background: rgba(0,0,0,.25);
      border: 1px solid rgba(255,255,255,.10);
    }
    .beam{
      position:absolute;
      left: 70px;
      top: 36px;
      width: 430px;
      height: 60px;
      transform: skewX(-18deg);
      border-radius: 14px;
      filter: blur(1px);
      opacity: 0.0;
      pointer-events:none;
    }
    .core{
      position:absolute;
      left: 24px;
      top: 32px;
      width: 70px;
      height: 70px;
      border-radius: 18px;
      background: rgba(255,255,255,.06);
      border: 1px solid rgba(255,255,255,.12);
      box-shadow: 0 8px 18px rgba(0,0,0,.35);
    }
    .filament{
      position:absolute;
      left: 40px;
      top: 52px;
      width: 40px;
      height: 30px;
      border-radius: 12px;
      opacity: .35;
      background: rgba(255,255,255,.18);
      filter: blur(1px);
    }

    .stateText{
      margin-top: 10px;
      text-align:center;
      font-weight:900;
      letter-spacing: .6px;
    }
    .stateText small{
      display:block;
      color: var(--muted);
      font-weight:600;
      letter-spacing: .2px;
      margin-top:4px;
    }

    /* OFF / DIM / HIGH classes */
    .is-off .beam{opacity: 0.0;}
    .is-off .core{background: rgba(255,255,255,.03);}
    .is-off .filament{opacity:.15;}
    .is-off .stateText{color: rgba(233,238,252,.70);}

    .is-dim .beam{
      opacity: .65;
      background: linear-gradient(90deg, rgba(251,191,36,.55), rgba(251,191,36,.18), transparent);
      box-shadow: 0 0 24px rgba(251,191,36,.20);
    }
    .is-dim .core{
      background: rgba(251,191,36,.10);
      box-shadow: 0 0 28px rgba(251,191,36,.18);
    }
    .is-dim .filament{opacity:.40; background: rgba(251,191,36,.25);}
    .is-dim .stateText{color: var(--amber);}

    .is-high .beam{
      opacity: .90;
      background: linear-gradient(90deg, rgba(38,230,255,.62), rgba(38,230,255,.22), transparent);
      box-shadow: 0 0 40px rgba(38,230,255,.22);
    }
    .is-high .core{
      background: rgba(38,230,255,.12);
      box-shadow: 0 0 44px rgba(38,230,255,.22);
    }
    .is-high .filament{opacity:.55; background: rgba(38,230,255,.30);}
    .is-high .stateText{color: var(--cyan);}

    .footer{
      margin-top: 12px;
      color: var(--muted);
      font-size: 12px;
      display:flex;
      justify-content:space-between;
      gap: 12px;
      flex-wrap:wrap;
    }
    a{color:var(--purple); text-decoration:none;}
    a:hover{text-decoration:underline;}
  </style>
</head>

<body>
  <div class="wrap">
    <div class="top">
      <div>
        <h1>LiT – Live Control</h1>
        <div class="sub">Adaptive threshold (Option B) • Tune while riding • Great for demos</div>
      </div>
      <div class="pill" id="pill">Connecting…</div>
    </div>

    <div class="grid">
      <!-- Left: sliders -->
      <div class="card">
        <h2><span class="dot purple"></span> Threshold Controls</h2>

        <div class="sliderRow">
          <div class="labelRow">
            <div class="label">Base relevance threshold</div>
            <div class="value" id="baseVal">—</div>
          </div>
          <input id="baseSlider" type="range" min="0" max="1" step="0.01" value="0.45"/>
          <div class="help">
            Lower = dim more easily at night (higher recall).<br/>
            Higher = dim only with stronger evidence.
          </div>
        </div>

        <div class="sliderRow">
          <div class="labelRow">
            <div class="label">Brightness threshold</div>
            <div class="value" id="brightVal">—</div>
          </div>
          <input id="brightSlider" type="range" min="0" max="1" step="0.01" value="0.55"/>
          <div class="help">
            Above this brightness, the effective relevance threshold ramps upward (harder to trigger DIM).
          </div>
        </div>

        <div class="help" style="margin-top:6px;">
          Effective threshold ≈ <b>base</b> (dark) → ramps toward <b>1.0</b> (very bright).<br/>
          This reduces false positives in daylight/glare while staying sensitive at night.
        </div>
      </div>

      <!-- Middle: live video -->
      <div class="card">
        <h2><span class="dot cyan"></span> Live Camera</h2>

        <div class="videoWrap">
          <div class="videoBox">
            <img id="stream" src="/video" alt="mjpeg stream"/>
          </div>

          <div class="hudBar">
            <div class="kv"><div class="k">Light</div><div class="v" id="mLight">—</div></div>
            <div class="kv"><div class="k">Illum</div><div class="v" id="mIllum">—</div></div>
            <div class="kv"><div class="k">Brightness</div><div class="v" id="mBri">—</div></div>
            <div class="kv"><div class="k">Rel</div><div class="v" id="mRel">—</div></div>
            <div class="kv"><div class="k">Eff thr</div><div class="v" id="mThr">—</div></div>
            <div class="kv"><div class="k">Hits</div><div class="v" id="mHits">—</div></div>
            <div class="kv"><div class="k">Hold</div><div class="v" id="mHold">—</div></div>
          </div>
        </div>
      </div>

      <!-- Right: headlight visual -->
      <div class="card">
        <h2><span class="dot amber"></span> Headlight State</h2>

        <div class="lightStage">
          <div id="lampWrap" class="is-off">
            <div class="lamp">
              <div class="beam"></div>
              <div class="core"></div>
              <div class="filament"></div>
            </div>
            <div class="stateText" id="stateText">
              OFF
              <small id="stateHint">Day gating</small>
            </div>
          </div>
        </div>

        <div class="help" style="margin-top:10px;">
          This visual mirrors the real GPIO output:
          <br/>• <b>OFF</b>: illumination day
          <br/>• <b>HIGH</b>: night + not triggered
          <br/>• <b>DIM</b>: twilight or night + temporal trigger/hold
        </div>

        <div class="footer" style="margin-top:14px;">
          <div>Back to <a href="/">Status UI</a></div>
          <div>Endpoints: <a href="/metrics">/metrics</a> • <a href="/config">/config</a></div>
        </div>
      </div>
    </div>

    <div class="footer">
      <div>Tip: open this page on your phone while riding and tune thresholds live.</div>
      <div id="time">—</div>
    </div>
  </div>

<script>
  const baseSlider = document.getElementById('baseSlider');
  const brightSlider = document.getElementById('brightSlider');
  const baseVal = document.getElementById('baseVal');
  const brightVal = document.getElementById('brightVal');
  const pill = document.getElementById('pill');

  const lampWrap = document.getElementById('lampWrap');
  const stateText = document.getElementById('stateText');
  const stateHint = document.getElementById('stateHint');

  const mLight = document.getElementById('mLight');
  const mIllum = document.getElementById('mIllum');
  const mBri = document.getElementById('mBri');
  const mRel = document.getElementById('mRel');
  const mThr = document.getElementById('mThr');
  const mHits = document.getElementById('mHits');
  const mHold = document.getElementById('mHold');

  function fmt(x, d=2){
    if (x == null || Number.isNaN(x)) return '—';
    return Number(x).toFixed(d);
  }

  async function loadConfig(){
    const r = await fetch('/config', {cache:'no-store'});
    const j = await r.json();
    baseSlider.value = j.base_rel_threshold ?? 0.45;
    brightSlider.value = j.brightness_threshold ?? 0.55;
    baseVal.textContent = fmt(baseSlider.value, 2);
    brightVal.textContent = fmt(brightSlider.value, 2);
  }

  let pending = null;
  function schedulePush(){
    // debounce: avoid spamming POST while sliding
    if (pending) clearTimeout(pending);
    pending = setTimeout(pushConfig, 120);
  }

  async function pushConfig(){
    pending = null;
    const payload = {
      base_rel_threshold: Number(baseSlider.value),
      brightness_threshold: Number(brightSlider.value),
    };
    baseVal.textContent = fmt(payload.base_rel_threshold, 2);
    brightVal.textContent = fmt(payload.brightness_threshold, 2);

    try{
      await fetch('/config', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify(payload)
      });
    }catch(e){}
  }

  function setLamp(state){
    lampWrap.classList.remove('is-off','is-dim','is-high');
    let hint = '';
    if(state === 'OFF'){
      lampWrap.classList.add('is-off');
      hint = 'Day gating';
    }else if(state === 'DIM'){
      lampWrap.classList.add('is-dim');
      hint = 'Twilight or oncoming detected';
    }else{
      lampWrap.classList.add('is-high');
      hint = 'Night, clear road';
    }
    stateText.firstChild.nodeValue = state;
    stateHint.textContent = hint;
  }

  async function refresh(){
    try{
      const r = await fetch('/metrics', {cache:'no-store'});
      const m = await r.json();

      const now = new Date();
      pill.textContent = 'Live • ' + now.toLocaleTimeString();
      document.getElementById('time').textContent = 'Updated ' + now.toLocaleTimeString();

      const light = m.light_state ?? '—';
      mLight.textContent = light;
      setLamp(light === 'HIGH' ? 'HIGH' : (light === 'DIM' ? 'DIM' : 'OFF'));

      mIllum.textContent = m.illumination_class ? (m.illumination_class + ' ' + Math.round((m.illumination_confidence||0)*100) + '%') : '—';
      mBri.textContent = (m.brightness!=null) ? fmt(m.brightness, 3) : '—';
      mRel.textContent = (m.relevance_score!=null) ? fmt(m.relevance_score, 3) : '—';
      mThr.textContent = (m.effective_threshold!=null) ? fmt(m.effective_threshold, 3) : '—';
      mHits.textContent = (m.hits_in_window!=null) ? m.hits_in_window : '—';
      mHold.textContent = (m.hold_remaining_s!=null) ? fmt(m.hold_remaining_s, 1) + 's' : '—';
    }catch(e){
      pill.textContent = 'Disconnected';
    }
  }

  baseSlider.addEventListener('input', schedulePush);
  brightSlider.addEventListener('input', schedulePush);

  // init
  loadConfig().then(refresh);
  setInterval(refresh, 250);
</script>
</body>
</html>
"""


# CLI entry point to start capture + Flask UI.
def main():
    parser = argparse.ArgumentParser(description="LiT Smart Bike Light runtime")
    parser.add_argument(
        "--record-raw", action="store_true", help="Record raw stream to AVI"
    )
    parser.add_argument(
        "--record-annotated", action="store_true", help="Record annotated stream to AVI"
    )
    parser.add_argument(
        "--power-active-low", action="store_true", help="Power relay is active-low"
    )
    parser.add_argument(
        "--power-active-high", action="store_true", help="Power relay is active-high"
    )
    parser.add_argument(
        "--beam-active-low", action="store_true", help="Beam select is active-low"
    )
    parser.add_argument(
        "--beam-active-high", action="store_true", help="Beam select is active-high"
    )
    parser.add_argument(
        "--no-illumination-gating",
        action="store_true",
        help="Ignore illumination gating (always allow beam)",
    )
    parser.add_argument(
        "--force-power-on",
        action="store_true",
        help="Force power relay ON (override model)",
    )
    parser.add_argument(
        "--force-power-off",
        action="store_true",
        help="Force power relay OFF (override model)",
    )
    parser.add_argument(
        "--force-beam-high",
        action="store_true",
        help="Force beam HIGH (override model)",
    )
    parser.add_argument(
        "--force-beam-low", action="store_true", help="Force beam LOW (override model)"
    )
    args = parser.parse_args()

    global RECORD_RAW, RECORD_ANNOTATED, GPIO_POWER_ACTIVE_HIGH, GPIO_BEAM_ACTIVE_HIGH, USE_ILLUMINATION_GATING
    global FORCE_POWER_ON, FORCE_BEAM_HIGH
    RECORD_RAW = bool(args.record_raw)
    RECORD_ANNOTATED = bool(args.record_annotated)
    if args.power_active_low:
        GPIO_POWER_ACTIVE_HIGH = False
    if args.power_active_high:
        GPIO_POWER_ACTIVE_HIGH = True
    if args.beam_active_low:
        GPIO_BEAM_ACTIVE_HIGH = False
    if args.beam_active_high:
        GPIO_BEAM_ACTIVE_HIGH = True
    if args.no_illumination_gating:
        USE_ILLUMINATION_GATING = False
    if args.force_power_on:
        FORCE_POWER_ON = True
    if args.force_power_off:
        FORCE_POWER_ON = False
    if args.force_beam_high:
        FORCE_BEAM_HIGH = True
    if args.force_beam_low:
        FORCE_BEAM_HIGH = False

    if RECORD_RAW or RECORD_ANNOTATED:
        logger.info(
            "[Record] Enabled: raw=%s annotated=%s", RECORD_RAW, RECORD_ANNOTATED
        )
    logger.info(
        "[GPIO] power_active_high=%s beam_active_high=%s",
        GPIO_POWER_ACTIVE_HIGH,
        GPIO_BEAM_ACTIVE_HIGH,
    )
    logger.info("[Illum] gating=%s", "ON" if USE_ILLUMINATION_GATING else "OFF")
    if FORCE_POWER_ON is not None or FORCE_BEAM_HIGH is not None:
        logger.info("[GPIO] force power=%s beam=%s", FORCE_POWER_ON, FORCE_BEAM_HIGH)

    capture_thread = threading.Thread(target=run_live_capture, daemon=False)
    capture_thread.start()

    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()
